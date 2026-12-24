"""Load, clean, de-duplicate and split the Drebin-215 dataset.

The raw CSV has 15,036 rows but only ~7,260 distinct feature vectors: about half
the rows are exact copies. A random split of the raw rows would put copies of
the same app in both train and test, so a model (or a retrieval step) could
"recognise" test apps it has already seen. We therefore keep one row per
distinct vector *before* splitting, and drop the few vectors that appear with
both labels (they cannot be classified from these features at all).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Settings
from .features import FeatureCatalog

LABELS = {"B": 0, "S": 1}
LABEL_NAMES = {0: "benign", 1: "malware"}
SPLITS = ("train", "val", "test")


@dataclass
class Split:
    ids: np.ndarray       # string ids, e.g. "drebin-00042"
    X: np.ndarray         # uint8 matrix, shape (n, 215)
    y: np.ndarray         # 0 = benign, 1 = malware
    copies: np.ndarray    # how many raw rows had this exact vector

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class Dataset:
    catalog: FeatureCatalog
    train: Split
    val: Split
    test: Split
    stats: dict

    def split(self, name: str) -> Split:
        return getattr(self, name)

    @cached_property
    def fingerprint(self) -> str:
        """Changes whenever the split changes. The saved model and the app library both carry it, so
        neither can be reused after `prepare` made a new split (which would leak test apps)."""
        h = hashlib.sha256("\n".join(self.catalog.names).encode("utf-8"))
        for s in (self.train, self.val):
            h.update("\n".join(map(str, s.ids)).encode("utf-8"))
            h.update(np.asarray(s.X, dtype=np.uint8).tobytes())
            h.update(np.asarray(s.y, dtype=np.int64).tobytes())
        return h.hexdigest()[:16]

    @cached_property
    def feature_shares(self) -> dict[str, tuple[float, float]]:
        """For each feature, the share of normal and of malware training apps that have it."""
        X, y = self.train.X, self.train.y
        normal, malware = X[y == 0].mean(axis=0), X[y == 1].mean(axis=0)
        return {f.name: (float(normal[f.index]), float(malware[f.index])) for f in self.catalog}


def load_raw(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, na_values="?", low_memory=False)
    if "class" not in df.columns:
        raise ValueError("expected a 'class' column with B/S labels")
    return df


def clean_and_dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats: dict = {"raw_rows": int(len(df))}
    df = df.copy()
    df["row"] = np.arange(len(df))
    missing = df.drop(columns=["class", "row"]).isna().any(axis=1)
    stats["dropped_missing_values"] = int(missing.sum())
    df = df[~missing]

    feature_cols = [c for c in df.columns if c not in ("class", "row")]
    df[feature_cols] = df[feature_cols].astype(np.uint8)
    df = df.copy()  # defragment after the wide astype
    df["label"] = df["class"].map(LABELS)
    if df["label"].isna().any():
        raise ValueError("unknown labels in 'class' column")

    key = df[feature_cols].astype(str).agg("".join, axis=1)
    df["key"] = key
    groups = df.groupby("key")
    n_labels = groups["label"].nunique()
    conflicting = set(n_labels[n_labels > 1].index)
    stats["conflicting_vectors_dropped"] = len(conflicting)
    stats["rows_in_conflicting_vectors"] = int(df["key"].isin(conflicting).sum())
    df = df[~df["key"].isin(conflicting)]

    copies = df.groupby("key")["row"].transform("size")
    df = df.assign(copies=copies).sort_values("row").drop_duplicates("key", keep="first")
    stats["unique_samples"] = int(len(df))
    stats["duplicate_rows_removed"] = stats["raw_rows"] - stats["dropped_missing_values"] - stats[
        "rows_in_conflicting_vectors"] - stats["unique_samples"]
    stats["unique_malware"] = int((df["label"] == 1).sum())
    stats["unique_benign"] = int((df["label"] == 0).sum())
    return df.drop(columns=["key"]), stats


def make_splits(df: pd.DataFrame, feature_cols: list[str], seed: int = 42) -> dict[str, Split]:
    idx = np.arange(len(df))
    y = df["label"].to_numpy()
    train_idx, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    val_idx, test_idx = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    out = {}
    for name, part in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        sub = df.iloc[np.sort(part)]
        out[name] = Split(
            ids=np.array([f"drebin-{r:05d}" for r in sub["row"]]),
            X=sub[feature_cols].to_numpy(dtype=np.uint8),
            y=sub["label"].to_numpy(dtype=np.int64),
            copies=sub["copies"].to_numpy(dtype=np.int64),
        )
    return out


def prepare(settings: Settings, seed: int = 42) -> Dataset:
    """Build data/processed/ from data/raw/. Safe to re-run; results are deterministic."""
    df = load_raw(settings.raw_csv)
    feature_cols = [c for c in df.columns if c != "class"]
    clean, stats = clean_and_dedupe(df)
    splits = make_splits(clean, feature_cols, seed)
    for name, s in splits.items():
        stats[f"{name}_size"] = len(s)
        stats[f"{name}_malware"] = int(s.y.sum())
    stats["seed"] = seed

    out = settings.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, s in splits.items():
        np.savez_compressed(out / f"{name}.npz", ids=s.ids, X=s.X, y=s.y, copies=s.copies)
    (out / "features.json").write_text(json.dumps(feature_cols), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    catalog = FeatureCatalog.from_csv(settings.categories_csv, feature_cols)
    (out / "catalog.json").write_text(json.dumps(catalog.to_dict(), indent=1), encoding="utf-8")
    return Dataset(catalog, splits["train"], splits["val"], splits["test"], stats)


def load_catalog(settings: Settings) -> FeatureCatalog:
    from .features import Feature

    items = json.loads((settings.processed_dir / "catalog.json").read_text(encoding="utf-8"))
    return FeatureCatalog([Feature(i["index"], i["name"], i["category"]) for i in items])


def load(settings: Settings) -> Dataset:
    out = settings.processed_dir
    if not (out / "train.npz").exists():
        raise FileNotFoundError(
            f"No processed data in {out}. Run `permisense prepare` first (see README)."
        )
    splits = {}
    for name in SPLITS:
        z = np.load(out / f"{name}.npz", allow_pickle=False)
        splits[name] = Split(z["ids"], z["X"], z["y"], z["copies"])
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    return Dataset(load_catalog(settings), splits["train"], splits["val"], splits["test"], stats)
