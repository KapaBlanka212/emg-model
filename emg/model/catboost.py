import numpy as np
import pandas as pd
import torch

from emg.metrics import subject_scores


def emg_features(x):
    """Five time-domain and seven spectral features per electrode."""
    dx = x[..., 1:] - x[..., :-1]
    mav = x.abs().mean(-1).log1p()
    wl = dx.abs().mean(-1).log1p()
    rms = x.square().mean(-1).clamp_min(1e-8).sqrt().clamp_min(1e-6).log()
    threshold = 0.1
    zc = ((x[..., :-1] * x[..., 1:] < 0) & (dx.abs() > threshold)).float().mean(-1)
    ssc = ((dx[..., :-1] * dx[..., 1:] < 0)
           & ((dx[..., :-1].abs() > threshold) | (dx[..., 1:].abs() > threshold))).float().mean(-1)
    flat = x.reshape(-1, x.shape[-1])
    spectrum = torch.stft(flat, n_fft=64, hop_length=32, window=torch.hann_window(64, device=x.device),
                          return_complex=True).abs().square()
    spectrum = spectrum.mean(-1).reshape(x.shape[0], x.shape[1], -1)
    bands = spectrum.split([5, 5, 5, 5, 5, 5, 3], dim=-1)
    energies = torch.stack([band.mean(-1) for band in bands], dim=-1).flatten(1)
    return torch.cat([mav, wl, rms, zc, ssc, (energies + 1e-6).log()], dim=1)


@torch.inference_mode()
def feature_matrix(loader, device):
    dataset = loader.dataset
    features = np.empty((len(dataset), 12 * len(dataset.mean)), dtype=np.float32)
    start = 0
    for signals, labels in loader:
        end = start + len(labels)
        np.testing.assert_array_equal(labels.numpy(), dataset.labels[start:end])
        batch = emg_features(signals.to(device)).cpu().numpy()
        if batch.shape != features[start:end].shape:
            raise ValueError(f"Несовместимая форма признаков CatBoost: {batch.shape}")
        features[start:end] = batch
        start = end
    if start != len(dataset) or not np.isfinite(features).all():
        raise ValueError("Неполная матрица признаков CatBoost или значения вне диапазона.")
    return features


def fit_catboost(train, val, weights, n_classes, device, seed, *, iterations=400, task_type="CPU"):
    from catboost import CatBoostClassifier

    # Class keys let CatBoost train on DB3 splits with missing gestures.
    observed = np.unique(train.dataset.labels)
    class_weights = {int(label): float(weights[label]) for label in observed}
    model = CatBoostClassifier(iterations=iterations, depth=6, learning_rate=0.08, loss_function="MultiClass",
                               class_weights=class_weights, random_seed=seed, allow_writing_files=False,
                               task_type=task_type, thread_count=4)
    model.fit(feature_matrix(train, device), train.dataset.labels, verbose=max(1, iterations // 4))
    x_val = feature_matrix(val, device)
    budgets = sorted({1, *[k for k in (25, 50, 100, 200) if k <= iterations], iterations})
    scores = {k: subject_scores(val.dataset, model.predict(x_val, ntree_end=k).ravel(),
                                n_classes).macro_f1.mean() for k in budgets}
    model.shrink(ntree_end=max(scores, key=scores.get))
    return model, pd.Series(scores, name="val_subject_macro_f1").rename_axis("iterations")


def predict_scores(model, loader, device, n_classes):
    x = feature_matrix(loader, device)
    # log probabilities preserve class order and permit a common rest-vs-motion margin.
    log_probs = np.log(model.predict_proba(x).clip(1e-30, 1.0))
    result = np.full((len(x), n_classes), -1e6)
    result[:, model.classes_.astype(int)] = log_probs
    return result
