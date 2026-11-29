from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from emg.model import Architecture, build_model
from emg.model.armd import MovingForecastHead
from emg.model.catboost import fit_catboost, predict_scores
from emg.train import Balance, class_weights, fit, infer, seed_all, training_loader
from emg.utils.artifacts import atomic_path, read_json, write_json
from emg.utils.dataset import INDEX_COLUMNS, DatasetBundle, load_snapshot, make_loader


@dataclass
class Run:
    path: Path
    data: DatasetBundle
    config: dict
    device: torch.device

    @property
    def n_classes(self):
        return len(self.data.info["classes"])

    @property
    def models(self):
        return [spec["name"] for spec in self.config["models"]]

    def loader(self, dataset, *, shuffle=False, workers=None):
        return make_loader(
            dataset, self.config["batch_size"], shuffle=shuffle, seed=self.config["seed"],
            workers=self.config["workers"] if workers is None else workers,
            pin_memory=self.device.type == "cuda"
        )

    def load_model(self, name):
        return load_model(self, self.path / "models" / name)


def create_run(data, directory, config, device=None):
    configs = config["models"]
    names = [item["name"] for item in configs]
    if not names or len(names) != len(set(names)) or any(not name.isidentifier() for name in names):
        raise ValueError("Нужны уникальные идентификаторы моделей.")
    for spec in configs:
        arch, balance = Architecture(spec["architecture"]), Balance(spec.get("balance", "sqrt_ce"))
        if arch is Architecture.CAT and balance is Balance.SAMPLER:
            raise ValueError("Для CatBoost доступны natural и sqrt_ce.")
        weight = float(spec.get("armd_weight", 0.0))
        if not np.isfinite(weight) or weight < 0 or weight and (
            arch is not Architecture.TEMG or data.info["window"] % 20
            or data.info["window"] // 2 < data.info["channels"]
        ):
            raise ValueError("ARMD требует TEMGNet4 и окна, кратного 20.")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(directory) / f"{data.info['database']}_{data.protocol.value}_{stamp}"
    data.save(path)
    options = {"seed": 42, "epochs": 50, "patience": 10, "lr": 0.001,
               "batch_size": 128, "workers": 2, "rest_fa_limit": 0.05, **config}
    write_json(path / "run.json", options)
    return Run(path, data, options, torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")))


def open_run(path, *, prepared=None, device=None):
    path = Path(path)
    return Run(path, load_snapshot(path, prepared), read_json(path / "run.json"),
               torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")))


def save_network(path, network, spec):
    path = Path(path)
    with atomic_path(path / "weights.pt") as draft:
        torch.save({name: tensor.detach().cpu() for name, tensor in network.state_dict().items()}, draft)
    write_json(path / "model.json", spec)


def load_model(run, path):
    path = Path(path)
    spec = read_json(path / "model.json")
    if Architecture(spec["architecture"]) is Architecture.CAT:
        from catboost import CatBoostClassifier

        return CatBoostClassifier().load_model(str(path / "model.cbm")), spec
    net = build_model(spec["architecture"], run.data.info, spec["width"], options=spec.get("architecture_options"))
    if "pruning_groups" in spec:
        from emg.model.compression import restore_structure

        info = run.data.info
        restore_structure(net, torch.zeros(1, info["channels"], info["window"]), spec["pruning_groups"])
    net.load_state_dict(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
    return net.to(run.device).eval(), spec


def score_model(model, spec, loader, run):
    if Architecture(spec["architecture"]) is Architecture.CAT:
        return predict_scores(model, loader, run.device, run.n_classes)
    return infer(model, loader, run.device)


def import_legacy_network(run, spec, source):
    """Import an earlier notebook's FP32 checkpoint under the same data protocol."""
    source = Path(source)
    launch = read_json(source / "launch.json")
    keys = ("seed", "epochs", "patience", "batch_size", "lr")
    trial = [spec["architecture"], spec["balance"]]
    if (launch["database"] != run.data.info["database"] or trial not in launch["trials"]
            or any(launch[k] != run.config[k] for k in keys) or spec.get("armd_weight")):
        raise ValueError("Настройки импортируемого прогона отличаются.")
    saved_index = pd.read_parquet(source / "window_splits.parquet", columns=INDEX_COLUMNS)
    keys = ["file", "start"]
    pd.testing.assert_frame_equal(saved_index.sort_values(keys, ignore_index=True),
                                  run.data.index.sort_values(keys, ignore_index=True),
                                  check_dtype=False, check_categorical=False)
    with np.load(source / "normalization.npz") as stats:
        np.testing.assert_allclose(stats["mean"], run.data.mean, rtol=1e-6)
        np.testing.assert_allclose(stats["std"], run.data.std, rtol=1e-6)
    model = build_model(spec["architecture"], run.data.info, spec["width"])
    name = "_".join(trial)
    model.load_state_dict(torch.load(source / f"{name}.pt", map_location="cpu", weights_only=True))
    return model, pd.read_csv(source / f"{name}_history.csv")


def train_model(run, name):
    spec = next(spec for spec in run.config["models"] if spec["name"] == name)
    spec = {"width": 64, "balance": Balance.SQRT.value, **spec, "precision": "fp32"}
    root = run.path / "models" / name
    if (root / "model.json").is_file():
        print(f"{name}: сохранённый результат", flush=True)
        return root
    train, val = run.data.dataset("train"), run.data.dataset("val")
    cfg = run.config
    balance = Balance(spec["balance"])
    seed_all(cfg["seed"])
    val_loader = run.loader(val)
    if Architecture(spec["architecture"]) is Architecture.CAT:
        weights = class_weights(train.labels, run.n_classes, balance)
        model, history = fit_catboost(run.loader(train), val_loader, weights, run.n_classes, run.device, cfg["seed"],
                                      iterations=cfg.get("catboost_iterations", 400),
                                      task_type=cfg.get("catboost_task_type", "CPU"))
        with atomic_path(root / "model.cbm") as draft:
            model.save_model(str(draft))
    else:
        source = spec.get("legacy_run")
        if source is not None:
            model, history = import_legacy_network(run, spec, source)
        else:
            model = build_model(spec["architecture"], run.data.info, spec["width"]).to(run.device)
            aux = float(spec.get("armd_weight", 0.0))
            if aux:
                info = run.data.info
                model.forecast = MovingForecastHead(spec["width"], info["channels"], 10, info["window"] // 20).to(run.device)
            loader = training_loader(train, balance, cfg["batch_size"], cfg["seed"], cfg["workers"],
                                     run.device.type == "cuda")
            history = fit(model, loader, val_loader, run.n_classes, balance=balance, epochs=cfg["epochs"], lr=cfg["lr"],
                          patience=cfg["patience"], device=run.device, auxiliary_weight=aux)
            if aux:
                del model.forecast
    with atomic_path(root / "history.csv") as draft:
        history.to_csv(draft)
    if Architecture(spec["architecture"]) is Architecture.CAT:
        write_json(root / "model.json", spec)
    else:
        save_network(root, model, spec)
    return root
