import json
import shutil
from dataclasses import dataclass, replace
from enum import StrEnum
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .artifacts import atomic_path


class SplitProtocol(StrEnum):
    REPETITIONS = "known_subject_repetitions"
    SUBJECTS = "unseen_subject"
    HELD_OUT_SUBJECT = "held_out_subject"


SOURCE = ("train", "val", "test")
PERSONAL = ("personal_train", "personal_val", "personal_test")
DEFAULT_REPETITIONS = {"train": [1, 3, 4], "val": [6], "test": [2, 5]}
INDEX_COLUMNS = ["file", "start", "label", "subject", "repetition", "split"]


def repetition_index(manifest, plan, *, target=None):
    keys = ["file", "start", "label", "subject", "repetition"]
    rows = pd.DataFrame.from_records(manifest["records"], columns=keys)
    if set(plan) != set(SOURCE):
        raise ValueError("Требуются группы train, val, test.")
    owner = {}
    for split in SOURCE:
        if not isinstance(plan[split], list) or not plan[split]:
            raise ValueError(f"Для {split} нужен непустой список повторов.")
        for rep in plan[split]:
            if type(rep) is not int or rep < 1 or rep in owner:
                raise ValueError(f"Недопустимый или повторяющийся номер повтора: {rep}")
            owner[rep] = split
    if target is not None:
        target_rows = rows.subject.eq(target)
        if not target_rows.any():
            raise ValueError(f"Участник S{target} отсутствует в манифесте.")
        missing = sorted(set(owner) - set(rows.loc[target_rows, "repetition"]))
        if missing:
            raise ValueError(f"У участника S{target} нет окон для повторов {missing}.")
    if set(owner) != set(rows.repetition.unique()):
        raise ValueError("Номера повторов в конфигурации и манифесте расходятся.")
    rows["split"] = rows.repetition.map(owner)
    if target is not None:
        rows.loc[target_rows, "split"] = "personal_" + rows.loc[target_rows, "split"]
    rows["file"] = rows.file.astype("category")
    return rows.sort_values(["file","start"], ignore_index=True)


def audit_windows(rows, size, n_classes, target, protocol):
    fields = ["file", "start", "label", "subject", "repetition", "split"]
    held_out = protocol is SplitProtocol.HELD_OUT_SUBJECT
    if held_out and (type(target) is not int or target < 1):
        raise ValueError("Для held_out_subject нужен положительный целый ID участника.")
    expected = SOURCE + PERSONAL if target is not None and protocol is not SplitProtocol.REPETITIONS else SOURCE
    if size < 1 or rows[fields].isna().any().any() or set(rows.split) != set(expected):
        raise ValueError("Неполное разбиение или пропуски в индексе")
    for key in ("start", "label", "subject", "repetition"):
        if not np.array_equal(rows[key], rows[key].astype("int64")):
            raise ValueError(f"Некорректное целое значение {key}")
    if (rows.start < 0).any() or not rows.label.between(0,n_classes-1).all() or (rows.repetition < 1).any():
        raise ValueError("Некорректная метка, повтор или начало окна")
    if rows.duplicated(["file","start"]).any() or rows.groupby("file", observed=True).subject.nunique().max() != 1:
        raise ValueError("Дубликат окна или смешение участников в файле")
    source = rows[rows.split.isin(SOURCE)]
    person = rows[rows.split.isin(PERSONAL)]
    if target in set(source.subject) or set(person.subject) != ({target} if target is not None else set()):
        raise ValueError("Пересечение source и целевого участника")
    if protocol in (SplitProtocol.REPETITIONS, SplitProtocol.HELD_OUT_SUBJECT):
        if not source.groupby("subject").split.nunique().eq(len(SOURCE)).all():
            raise ValueError("Каждый участник должен присутствовать в train, val и test.")
        roles = rows.split.str.removeprefix("personal_")
        if not roles.groupby(rows.repetition).nunique().eq(1).all():
            raise ValueError("Один повтор назначен в несколько выборок.")
        if held_out and set(person.repetition) != set(rows.repetition):
            raise ValueError(f"У участника S{target} отсутствуют повторы из плана разбиения.")
    else:
        if source.groupby("subject").split.nunique().max() > 1 or person.groupby("repetition").split.nunique().max() > 1:
            raise ValueError("Участник source или повтор персонализации разделён между выборками")
    ordered = rows.sort_values(["file","start"])
    prev = ordered.shift()
    shared = (ordered.file == prev.file) & (ordered.start < prev.start + size)
    if (shared & ordered[["split","label","repetition"]].ne(prev[["split","label","repetition"]]).any(axis=1)).any():
        raise ValueError("Общие отсчёты у окон с разными split, метками или повторами")
    counts = pd.crosstab(rows.label, rows.split).reindex(range(n_classes), fill_value=0)
    return counts


def split_records(manifest, seed=42, target=None, shots=3):
    records = manifest["records"]
    subjects = sorted({r["subject"] for r in records})
    if target is not None:
        if target not in subjects:
            raise ValueError("Target subject not found")
        subjects.remove(target)
    if len(subjects) < 3:
        raise ValueError("At least three source subjects are required")
    subjects = np.random.default_rng(seed).permutation(subjects).tolist()
    n = max(1, round(len(subjects) * .2))
    groups = {"test": subjects[:n], "val": subjects[n:2*n], "train": subjects[2*n:]}
    splits = {name: [r for r in records if r["subject"] in ids] for name, ids in groups.items()}
    if target is not None:
        target_records = [r for r in records if r["subject"] == target]
        reps = sorted({r["repetition"] for r in target_records})
        if shots < 1 or len(reps) < shots + 2:
            raise ValueError("Personalization requires shots + validation + test repetitions")
        for name, ids in {"personal_train": reps[:shots], "personal_val": [reps[shots]], "personal_test": reps[shots+1:]}.items():
            splits[name] = [r for r in target_records if r["repetition"] in ids]
    return splits, groups



def training_stats(root, train, window, channels):
    # Объединение перекрывающихся train-окон, затем накопление статистик по каналам.
    total = np.zeros(channels, dtype=np.float64)
    squares = np.zeros_like(total)
    count = 0
    for filename, group in train.groupby('file', observed=True):
        x = np.load(root / filename, mmap_mode='r')
        starts = np.sort(group.start.to_numpy(dtype=np.int64))
        runs = np.split(starts, np.flatnonzero(np.diff(starts) > window) + 1)
        for run in runs:
            end = int(run[-1]) + window
            for begin in range(int(run[0]), end, 65536):
                block = x[begin:min(begin+65536, end)].astype(np.float64)
                total += block.sum(0)
                squares += (block * block).sum(0)
                count += len(block)
    mean = total / count
    std = np.sqrt(np.maximum(squares/count - mean**2, 0))
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std == 0):
        raise ValueError("Непригодный канал в source train")
    return mean.astype('float32'), std.astype('float32')


class EMGDataset:
    def __init__(self, root, rows, window, mean, std):
        self.root, self.window, self.mean, self.std = root, window, mean, std
        self.names = list(rows.file.cat.categories)
        self.file_ids = rows.file.cat.codes.to_numpy()
        self.starts = rows.start.to_numpy()
        self.labels = rows.label.to_numpy()
        self.subjects = rows.subject.to_numpy()
        self.open_files = {}

    def __len__(self):
        return len(self.labels)

    def raw_window(self, i):
        fid = self.file_ids[i]
        if fid not in self.open_files:
            self.open_files[fid] = np.load(self.root / self.names[fid], mmap_mode='r')
        start = int(self.starts[i])
        return self.open_files[fid][start:start+self.window]

    def __getitem__(self, i):
        x = self.raw_window(i)
        return torch.from_numpy(((x - self.mean) / self.std).T.copy()), int(self.labels[i])


@dataclass
class DatasetBundle:
    root: Path
    info: dict
    index: pd.DataFrame
    mean: np.ndarray
    std: np.ndarray
    counts: pd.DataFrame
    protocol: SplitProtocol
    target: int | None

    def with_local_cache(self, directory):
        key = sha256(str(self.root).encode()).hexdigest()[:16]
        cache = Path(directory).resolve() / key
        for filename in self.index.file.unique():
            source, target = self.root / filename, cache / filename
            if not target.resolve().is_relative_to(cache):
                raise ValueError(f"Путь к записи вне локального кеша: {filename}")
            source_state = source.stat()
            if target.is_file():
                target_state = target.stat()
                if (target_state.st_size, target_state.st_mtime_ns) == (source_state.st_size, source_state.st_mtime_ns):
                    continue
            with atomic_path(target) as draft:
                shutil.copy2(source, draft)
        return replace(self, root=cache)

    def dataset(self, split, *, subject=None, repetition=None):
        rows = self.index[self.index.split.eq(split)]
        if subject is not None:
            rows = rows[rows.subject.eq(subject)]
        if repetition is not None:
            rows = rows[rows.repetition.eq(repetition)]
        if rows.empty:
            raise ValueError(f"Пустая выборка {split}, участник {subject}, повтор {repetition}")
        return EMGDataset(self.root, rows, self.info["window"], self.mean, self.std)

    def save(self, run_dir):
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
        self.index.to_parquet(run_dir / "window_splits.parquet", index=False)
        np.savez(run_dir / "normalization.npz", mean=self.mean, std=self.std)
        self.counts.to_csv(run_dir / "class_counts.csv")
        coverage = pd.crosstab([self.index.split, self.index.subject], self.index.label)
        coverage.reindex(columns=self.info["classes"], fill_value=0).to_csv(run_dir / "class_counts_by_subject.csv")
        metadata = {"info": self.info, "protocol": self.protocol.value, "target": self.target, "root": str(self.root)}
        (run_dir / "dataset.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_prepared(root, database, *, protocol=SplitProtocol.REPETITIONS, repetition_split=None,
                  target=None, shots=3, seed=42):
    """Use the manifest and filtered NPY files from Ninapro preparation."""
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    info = {key: value for key, value in manifest.items() if key != "records"}
    if info["database"] != database or info["classes"] != list(range(len(info["classes"]))):
        raise ValueError("База или порядок классов не совпадают с манифестом.")
    protocol = SplitProtocol(protocol)
    if protocol in (SplitProtocol.REPETITIONS, SplitProtocol.HELD_OUT_SUBJECT):
        if protocol is SplitProtocol.REPETITIONS and target is not None:
            raise ValueError("Укажите target для протокола held_out_subject или unseen_subject.")
        plan = DEFAULT_REPETITIONS if repetition_split is None else repetition_split
        index = repetition_index(manifest, plan, target=target)
    else:
        splits, _ = split_records(manifest, seed, target, shots)
        index = pd.concat([pd.DataFrame(rows).assign(split=name) for name, rows in splits.items()])
        index = index[INDEX_COLUMNS].sort_values(["file", "start"], ignore_index=True)
        index["file"] = index.file.astype("category")
    counts = audit_windows(index, info["window"], len(info["classes"]), target, protocol)
    verify_files(root, index, info)
    mean, std = training_stats(root, index[index.split.eq("train")], info["window"], info["channels"])
    return DatasetBundle(root, info, index, mean, std, counts, protocol, target)


def verify_files(root, index, info):
    for filename, rows in index.groupby("file", observed=True):
        path = (root / filename).resolve()
        if Path(filename).is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"Путь к записи вне каталога датасета: {filename}")
        signal = np.load(path, mmap_mode="r")
        if (signal.ndim != 2 or signal.shape[1] != info["channels"]
                or rows.start.max() + info["window"] > len(signal)):
            raise ValueError(f"Несовместимая форма записи: {filename}")


def load_snapshot(run_dir, prepared=None):
    """Recover the exact split and train normalization from a prior run."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "dataset.json").read_text(encoding="utf-8"))
    root = Path(prepared if prepared is not None else meta["root"]).resolve()
    info, protocol, target = meta["info"], SplitProtocol(meta["protocol"]), meta["target"]
    index = pd.read_parquet(run_dir / "window_splits.parquet")
    index["file"] = index.file.astype("category")
    counts = audit_windows(index, info["window"], len(info["classes"]), target, protocol)
    verify_files(root, index, info)
    with np.load(run_dir / "normalization.npz") as stats:
        mean, std = stats["mean"], stats["std"]
    if (mean.shape != (info["channels"],) or mean.shape != std.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("Некорректные сохранённые параметры нормализации.")
    return DatasetBundle(root, info, index, mean, std, counts, protocol, target)


def make_loader(dataset, batch_size=128, *, shuffle=False, seed=42, workers=0, pin_memory=False):

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=pin_memory, generator=torch.Generator().manual_seed(seed))
