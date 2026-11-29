import copy
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from emg.compare import predict_labels
from emg.experiment import load_model
from emg.model import Architecture
from emg.utils.artifacts import atomic_path, read_json, write_json


class ServingWindow(nn.Module):
    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))

    def forward(self, samples):
        x = ((samples - self.mean) / self.std).transpose(1, 2).contiguous()
        return self.net(x)


def export_selected(run, tuning_dir, *, decision="argmax", variant=None):
    tuning_dir = Path(tuning_dir)
    selected = read_json(tuning_dir / "selection.json")
    variant = selected["variant"] if variant is None else variant
    if not variant.isidentifier() or decision not in ("argmax", "rest_limit"):
        raise ValueError("Выберите сохранённый вариант и правило argmax или rest_limit.")
    net, spec = load_model(run, tuning_dir / "models" / variant)
    if Architecture(spec["architecture"]) is Architecture.CAT:
        raise ValueError("Экспорт ONNX рассчитан на нейросетевые варианты.")
    threshold = spec["rest_margin"] if decision == "rest_limit" else None
    if threshold is None and decision == "rest_limit":
        raise ValueError("На валидации отсутствует порог покоя.")
    info = run.data.info
    serving = ServingWindow(copy.deepcopy(net).cpu().eval(), run.data.mean, run.data.std).eval()
    subject = read_json(tuning_dir / "tuning.json")["subject"]
    split = "personal_val" if subject is not None and run.data.target == subject else "val"
    rows = run.data.index[run.data.index.split.eq(split)]
    if subject is not None:
        rows = rows[rows.subject.eq(subject)]
    probes = []
    for row in rows.drop_duplicates("label").itertuples():
        array = np.load(run.data.root / row.file, mmap_mode="r")
        probes.append(torch.from_numpy(np.array(array[row.start:row.start + info["window"]],
                                                dtype=np.float32, copy=True))[None])
    if not probes:
        raise ValueError("Для проверки экспорта нужны окна валидации.")
    metadata = {"schema": 1, "version": f"{run.path.name}/{tuning_dir.name}/{variant}/{decision}",
                    "architecture": spec["architecture"], "variant": variant, "precision": spec["precision"],
                    "clip_ratio": spec.get("clip_ratio"), "database": info["database"], "window": info["window"],
                    "channels": info["channels"], "class_ids": info["classes"], "rest_class_id": 0,
                    "target_subject": spec["target_subject"], "sample_rate_hz": info["fs"], "filter": info["filter"],
                    "channel_indices": list(range(info["channels"])), "normalization": "embedded_train",
                    "decision": decision, "rest_margin": threshold}
    target = tuning_dir / f"{variant}_{decision}.onnx"
    errors = []
    with atomic_path(target) as draft:
        fastpath = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            with torch.no_grad():
                torch.onnx.export(serving, (probes[0],), str(draft), input_names=["samples"],
                                  output_names=["logits"], opset_version=17, dynamo=False)
            graph = onnx.load(draft)
            onnx.helper.set_model_props(graph, {"emg": json.dumps(metadata, allow_nan=False)})
            onnx.checker.check_model(graph)
            onnx.save(graph, draft)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(draft.read_bytes(), options, providers=["CPUExecutionProvider"])
            with torch.inference_mode():
                for window in probes:
                    expected = serving(window).numpy()
                    actual = session.run(["logits"], {"samples": window.numpy()})[0]
                    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                        raise ValueError("Неконечные логиты при проверке ONNX.")
                    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-4)
                    np.testing.assert_array_equal(predict_labels(actual, threshold), predict_labels(expected, threshold))
                    errors.append(float(np.max(np.abs(expected - actual))))
        finally:
            torch.backends.mha.set_fastpath_enabled(fastpath)
    write_json(target.with_suffix(".parity.json"), {"windows": len(probes), "max_abs_logit_error": max(errors)})
    return target
