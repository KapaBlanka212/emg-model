import itertools
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from scipy.signal import butter, sosfilt

from .artifacts import atomic_path


def prepare(raw, output, database, window_ms=200, hop_ms=50, channels=8):
    """Default benchmark is exercise B/E1, 17 movements plus rest, 2 kHz."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    size, hop = int(2 * window_ms), int(2 * hop_ms)
    if not 0 < hop <= size or not 1 <= channels <= 8:
        raise ValueError("Require 0 < hop <= window and 1..8 channels")
    records = []
    sos = butter(4, [20, 450], btype="bandpass", fs=2000, output="sos")
    database_root = Path(raw) / database
    for path in sorted(database_root.rglob("*.mat")):
        match = re.match(r"S(\d+)_E1(?:_|\.)", path.name, re.IGNORECASE)
        if not match or "__MACOSX" in path.relative_to(database_root).parts or not path.is_file():
            continue
        try:
            mat = {k.lower(): v for k, v in loadmat(path).items()}
        except (MatReadError, OSError, ValueError, NotImplementedError) as error:
            raise ValueError(f"Не удалось прочитать файл Ninapro {path}: {error}") from error
        signal = np.asarray(mat["emg"], dtype=np.float32)
        if signal.ndim != 2 or signal.shape[1] < channels or not np.isfinite(signal).all():
            raise ValueError(f"Invalid EMG: {path}")
        labels = mat["restimulus"].ravel().astype(int)
        repetitions = mat["rerepetition"].ravel().astype(int)
        if len(labels) != len(signal) or len(repetitions) != len(signal):
            raise ValueError(f"Mismatched annotation lengths: {path}")
        if labels.min() < 0 or labels.max() > 17:
            raise ValueError(f"Expected E1 labels 0..17: {path}")
        subject = int(match[1])
        key = f"{database}_s{subject}_{path.stem}"
        # Causal filtering runs continuously through a recording, before windowing.
        filtered = sosfilt(sos, signal[:, :channels], axis=0).astype(np.float32)
        with atomic_path(output / f"{key}.npy", suffix=".part") as draft, draft.open("wb") as stream:
            np.save(stream, filtered)
        # Whole constant-label/repetition segments are the atomic split units.
        boundaries = np.r_[0, np.flatnonzero((np.diff(labels) != 0) | (np.diff(repetitions) != 0)) + 1, len(labels)]
        record_begin = len(records)
        for segment, (start, end) in enumerate(itertools.pairwise(boundaries)):
            repetition = int(repetitions[start])
            # Rest can have rerepetition=0. Attach it to the next/previous trial.
            if repetition == 0:
                future = repetitions[end:][repetitions[end:] > 0]
                past = repetitions[:start][repetitions[:start] > 0]
                repetition = int(future[0] if len(future) else past[-1] if len(past) else 0)
            if repetition == 0:
                continue
            for offset in range(int(start), int(end) - size + 1, hop):
                records.append({"file": f"{key}.npy", "start": offset, "label": int(labels[start]),
                                    "subject": subject, "repetition": repetition, "segment": segment})
        # Проверка всех полученных окон непосредственно по исходной аннотации MAT.
        current = records[record_begin:]
        offsets = np.asarray([r["start"] for r in current], dtype=np.int64)
        last = offsets + size - 1
        if np.any(last >= len(signal)):
            raise ValueError(f"Окно выходит за конец записи {path}")
        first_segment = np.searchsorted(boundaries, offsets, side="right") - 1
        last_segment = np.searchsorted(boundaries, last, side="right") - 1
        saved_labels = np.array([r["label"] for r in current])
        saved_reps = np.array([r["repetition"] for r in current])
        known = repetitions[offsets] > 0
        if (np.any(first_segment != last_segment) or np.any(labels[offsets] != saved_labels)
                or np.any(repetitions[offsets][known] != saved_reps[known])
                or np.any((~known) & (saved_labels != 0))):
            raise ValueError(f"Окно расходится с restimulus/rerepetition: {path}")
    if not records:
        raise ValueError("No E1 MAT recordings found. Download subjects first.")
    manifest = {"database": database, "fs": 2000, "channels": channels, "window": size, "hop": hop,
                    "classes": list(range(18)), "filter": "causal Butterworth order 4, 20-450 Hz", "records": records}
    with atomic_path(output / "manifest.json") as draft, draft.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream)
    return manifest
