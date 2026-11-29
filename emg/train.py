import copy
import os
import random
from enum import StrEnum

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from emg.metrics import subject_scores
from emg.utils.dataset import make_loader


class Balance(StrEnum):
    NATURAL = "natural"
    SQRT = "sqrt_ce"
    SAMPLER = "class_subject_sampler"


def seed_all(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def class_weights(labels, n_classes, balance):
    weights = np.ones(n_classes, dtype=np.float32)
    if Balance(balance) is Balance.SQRT:
        observed = np.unique(labels)
        weights[observed] = compute_class_weight("balanced", classes=observed, y=labels) ** 0.5
    return weights


def training_loader(dataset, balance, batch_size, seed, workers=0, pin_memory=False):
    if Balance(balance) is not Balance.SAMPLER:
        return make_loader(dataset, batch_size, shuffle=True, seed=seed, workers=workers, pin_memory=pin_memory)
    pairs = pd.DataFrame({"label": dataset.labels, "subject": dataset.subjects})
    windows = pairs.groupby(["label", "subject"]).label.transform("size")
    people = pairs.groupby("label").subject.transform("nunique")
    sampler = WeightedRandomSampler(1.0 / (windows * people).to_numpy(), len(dataset), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=workers, pin_memory=pin_memory)


@torch.inference_mode()
def infer(model, loader, device):
    model.eval()
    scores = [model(x.to(device)).cpu() for x, _ in loader]
    return torch.cat(scores).numpy()


def fit(model, train, val, n_classes, *, balance, epochs, lr, patience, device, auxiliary_weight=0.0,
        distillation_weight=0.0):
    if min(epochs, patience, lr) <= 0:
        raise ValueError("Для обучения нужны положительные epochs, patience и lr.")
    if not 0 <= distillation_weight <= 1:
        raise ValueError("Вес дистилляции должен быть в [0, 1].")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)
    weights = torch.as_tensor(class_weights(train.dataset.labels, n_classes, balance), device=device)
    best_score = -1.0
    best_epoch = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_losses = np.zeros(2)
        windows = 0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            ce = nn.functional.cross_entropy(model(x), y, weight=weights)
            auxiliary = model.forecast.loss(model, x) if auxiliary_weight else ce.new_zeros(())
            loss = ce + auxiliary_weight * auxiliary
            if distillation_weight:
                loss = (1 - distillation_weight) * loss + distillation_weight * model.compute_kd_loss()
            loss.backward()
            optimizer.step()
            windows += len(y)
            total_losses += np.array([ce.item(), auxiliary.item()]) * len(y)
        pred = infer(model, val, device).argmax(1)
        score = subject_scores(val.dataset, pred, n_classes).macro_f1.mean()
        history.append({"epoch": epoch, "train_ce": total_losses[0] / windows,
                            "train_forecast_loss": total_losses[1] / windows,
                            "val_macro_f1": f1_score(val.dataset.labels, pred, labels=range(n_classes),
                                                  average="macro", zero_division=0),
                            "val_subject_macro_f1": score, "lr": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {epoch:02d} | val subject macro-F1 {score:.4f}", flush=True)
        if score > best_score:
            best_state = copy.deepcopy(model.state_dict())
            best_score, best_epoch = score, epoch
        scheduler.step(score)
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(history)
