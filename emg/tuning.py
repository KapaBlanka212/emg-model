import copy
from datetime import UTC, datetime
from enum import StrEnum

import pandas as pd
import torch
from torch import nn

from emg.compare import REPORT_METRICS, rest_threshold, score_rows
from emg.experiment import save_network
from emg.metrics import subject_scores
from emg.model import Architecture
from emg.train import Balance, class_weights, infer, seed_all
from emg.utils.artifacts import write_json
from emg.utils.dataset import PERSONAL, SplitProtocol


class Adaptation(StrEnum):
    FROZEN = "frozen"
    HEAD = "head"
    FULL = "encoder_and_head"


def adapt(model, dataset, run, mode, epochs, lr):
    seed_all(run.config["seed"])
    adapted = copy.deepcopy(model)
    params = dict(adapted.named_parameters())
    head_names = {name for name in params if name.startswith("head.")}
    if not head_names:
        raise ValueError("Модель должна иметь классификационную голову head.")
    for name, param in params.items():
        param.requires_grad_(mode is Adaptation.FULL or name in head_names)
    adapted.train(mode is Adaptation.FULL)
    weights = torch.as_tensor(class_weights(dataset.labels, run.n_classes, Balance.SQRT), device=run.device)
    optimizer = torch.optim.AdamW([p for p in params.values() if p.requires_grad], lr=lr)
    loader = run.loader(dataset, shuffle=True, workers=0)
    for _ in range(epochs):
        for signals, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(adapted(signals.to(run.device)), labels.to(run.device),
                                               weight=weights)
            loss.backward()
            optimizer.step()
    changed = {name for name, param in model.named_parameters() if not torch.equal(param, params[name])}
    head_changed, encoder_changed = bool(changed & head_names), bool(changed - head_names)
    if not head_changed or encoder_changed != (mode is Adaptation.FULL):
        raise RuntimeError("Изменения параметров не совпали с режимом персонализации.")
    return adapted.eval(), {"head_changed": head_changed, "encoder_changed": encoder_changed,
                                "changed_tensors": len(changed)}


def _datasets(run, subject, calibration_rep, test_rep):
    data = run.data
    if subject is None:
        return None, data.dataset("val"), data.dataset("test")
    if data.protocol in (SplitProtocol.SUBJECTS, SplitProtocol.HELD_OUT_SUBJECT):
        if subject != data.target:
            raise ValueError("Укажите целевого участника текущего прогона.")
        return tuple(data.dataset(split, subject=subject) for split in PERSONAL)
    holdout = set(data.index.loc[data.index.split.eq("test"), "repetition"])
    if calibration_rep == test_rep or not {calibration_rep, test_rep} <= holdout:
        raise ValueError("Калибровка и тест требуют двух различных повторов из глобального test.")
    return (data.dataset("test", subject=subject, repetition=calibration_rep),
            data.dataset("val", subject=subject), data.dataset("test", subject=subject, repetition=test_rep))


def tune_run(run, name, *, subject=None, calibration_rep=2, test_rep=5, epochs=6, lr=0.0001,
             adaptation=None):
    if min(epochs, lr) <= 0:
        raise ValueError("Нужны положительные epochs и lr.")
    base, spec = run.load_model(name)
    if Architecture(spec["architecture"]) is Architecture.CAT:
        raise ValueError("Персонализация требует нейросетевую модель.")
    calibration, val, test = _datasets(run, subject, calibration_rep, test_rep)
    val_loader, test_loader = run.loader(val), run.loader(test)

    scope = f"s{subject}" if subject is not None else "global"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    root = run.path / "tuning" / f"{name}_{scope}_{stamp}"
    root.mkdir(parents=True)
    settings = {"base": name, "subject": subject, "epochs": epochs, "lr": lr}
    if subject is not None and subject == run.data.target:
        personal_rows = run.data.index[run.data.index.split.isin(PERSONAL)]
        settings["repetitions"] = {
            split: sorted(map(int, personal_rows.loc[personal_rows.split.eq(split), "repetition"].unique()))
            for split in PERSONAL
        }
    else:
        settings.update(calibration_rep=calibration_rep, test_rep=test_rep)
    write_json(root / "tuning.json", settings)
    limit = run.config["rest_fa_limit"]
    models = {Adaptation.FROZEN: base}
    changes = {Adaptation.FROZEN: {"head_changed": False, "encoder_changed": False, "changed_tensors": 0}}
    if calibration is not None:
        for mode in (Adaptation.HEAD, Adaptation.FULL):
            models[mode], changes[mode] = adapt(base, calibration, run, mode, epochs, lr)
    val_scores = {mode: infer(net, val_loader, run.device) for mode, net in models.items()}
    val_f1 = {mode: subject_scores(val, scores.argmax(1), run.n_classes).macro_f1.mean()
              for mode, scores in val_scores.items()}
    picked = Adaptation(adaptation) if adaptation is not None else max(val_f1, key=val_f1.get)
    if picked not in models:
        raise ValueError("Этот режим персонализации требует калибровочной выборки.")
    write_json(root / "selection.json", {"adaptation": picked.value, "variant": picked.value,
                                         "val_subject_macro_f1": {k.value: float(v) for k, v in val_f1.items()}})
    reports, class_reports = [], []
    for mode, net in models.items():
        variant, scores, details = mode.value, val_scores[mode], changes[mode]
        variant_spec = {**spec, **details, "target_subject": subject if details["head_changed"] else None,
                        "variant": variant, "base": name, "precision": "fp32",
                        "rest_margin": rest_threshold(val, scores, limit)}
        save_network(root / "models" / variant, net, variant_spec)
        rows, per_class = score_rows(variant, test, infer(net, test_loader, run.device), val, scores, run.n_classes, limit)
        reports.append(rows.assign(**details))
        class_reports.append(per_class)
    by_subject = pd.concat(reports, ignore_index=True)
    table = by_subject.groupby(["variant", "decision"])[REPORT_METRICS].mean()
    frozen = table.xs("frozen").macro_f1
    table["delta_vs_fp32"] = table.macro_f1 - table.index.get_level_values("decision").map(frozen)
    by_subject.to_csv(root / "tuning_by_subject.csv", index=False)
    pd.concat(class_reports, ignore_index=True).to_csv(root / "tuning_by_class.csv", index=False)
    table.to_csv(root / "tuning_comparison.csv")
    return root, table
