import copy
from contextlib import contextmanager
from math import gcd

import pandas as pd
import torch
from torch import nn

from emg.model import TEMGNET_OPTIONS, Architecture, build_model
from emg.train import Balance, fit, seed_all


@contextmanager
def unfused_attention():
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        yield
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)


def prune_model(model, architecture, sample, fraction):
    import torch_pruning as tp

    model = copy.deepcopy(model).cpu().eval()
    model.requires_grad_(True)
    if Architecture(architecture) is Architecture.CNN:
        targets = [(block.layers[0], tp.prune_conv_out_channels) for block in model.temporal]
    else:
        targets = [(layer.linear1, tp.prune_linear_out_channels)
                   for layer in model.modules() if isinstance(layer, nn.TransformerEncoderLayer)]
    with unfused_attention(), torch.enable_grad():
        graph = tp.DependencyGraph().build_dependency(model, example_inputs=sample)
        for layer, prune in targets:
            weight = layer.weight.detach().flatten(1)
            count = min(len(weight) - 1, max(1, int(len(weight) * fraction)))
            indices = weight.norm(dim=1).argsort()[:count].tolist()
            group = graph.get_pruning_group(layer, prune, idxs=indices)
            if not graph.check_pruning_group(group):
                raise RuntimeError("Torch-Pruning отклонил группу слоёв.")
            group.prune()
        return model, graph.pruning_history()


def restore_structure(model, sample, groups):
    import torch_pruning as tp

    model.eval()
    with unfused_attention(), torch.enable_grad():
        graph = tp.DependencyGraph().build_dependency(model, example_inputs=sample)
        graph.load_pruning_history(groups)


def _distill(student, teacher, train, val, run, options):
    import modelopt.torch.distill as mtd

    teacher = copy.deepcopy(teacher).to(run.device).eval()
    distilled = mtd.convert(student, mode=[("kd_loss", {
        "teacher_model": teacher, "criterion": mtd.LogitsDistillationLoss(temperature=2.0, reduction="batchmean"),
    })])
    history = fit(distilled, train, val, run.n_classes, distillation_weight=0.5, **options)
    return mtd.export(distilled).eval(), history


def train_compressed(run, name, teacher, spec, variant, epochs, fraction):
    train = run.data.dataset("personal_train")
    val = run.data.dataset("personal_val")
    options = {"balance": Balance.SQRT, "epochs": epochs, "lr": 0.0001, "patience": epochs, "device": run.device}
    sample = train[0][0].unsqueeze(0)
    seed_all(run.config["seed"])
    train_loader, val_loader = run.loader(train, shuffle=True), run.loader(val)
    if variant == "pruned":
        pruned, groups = prune_model(teacher, spec["architecture"], sample, fraction)
        history = fit(pruned, train_loader, val_loader, run.n_classes, **options)
        return pruned.eval(), history, {"width": spec["width"], "pruning_groups": groups}

    if variant != "distilled":
        raise ValueError(f"Неизвестный вариант сжатия: {variant}")
    width = spec["width"]
    architecture = Architecture(spec["architecture"])
    student_width = max(1, width // 2) if architecture is Architecture.CNN else max(4, width // 8 * 4)
    if student_width >= width:
        raise ValueError("Для дистилляции нужен более узкий student.")
    architecture_options = {}
    if architecture is Architecture.TEMG:
        architecture_options = {
            "heads": gcd(TEMGNET_OPTIONS["heads"], student_width),
            "ff_dim": TEMGNET_OPTIONS["ff_dim"] * student_width // width,
        }
    student = build_model(architecture, run.data.info, student_width, options=architecture_options).to(run.device)
    base, _ = run.load_model(name)
    source_train = run.loader(run.data.dataset("train"), shuffle=True)
    source_val = run.loader(run.data.dataset("val"))
    student, source_history = _distill(student, base, source_train, source_val, run, options)
    student, personal_history = _distill(student, teacher, train_loader, val_loader, run, options)
    history = pd.concat([source_history.assign(stage="source"), personal_history.assign(stage="personal")],
                        ignore_index=True)
    return student, history, {"width": student_width, "architecture_options": architecture_options}
