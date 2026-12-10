"""Đường dẫn, hash, nạp partition và kiểm tra manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

SOURCE_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = SOURCE_ROOT / "data" / "raw" / "dataset2.csv"
SHARED_DIR = SOURCE_ROOT / "data" / "partitions" / "shared"
HOLDOUT_DIR = SOURCE_ROOT / "data" / "partitions" / "holdout"
FIT_PATH = SHARED_DIR / "fit.csv"
VALIDATION_PATH = SHARED_DIR / "validation.csv"
MANIFEST_PATH = SHARED_DIR / "split_manifest.json"
TEST_PATH = HOLDOUT_DIR / "test.csv"
CODE_FILES = {
    "preprocessing": SOURCE_ROOT / "src" / "preprocessing.py",
    "_common": SOURCE_ROOT / "src" / "train" / "_common.py",
    "export_partitions": SOURCE_ROOT / "src" / "train" / "export_partitions.py",
}
REQUIRED_COLUMNS = ["url", "label"]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path: Path = MANIFEST_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"Chưa có manifest: {path}. Chạy export_partitions trước.")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_frame(df: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: thiếu cột {missing}")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError(f"{name}: nhãn phải là 0/1")
    return df[REQUIRED_COLUMNS]


def load_shared_partitions(shared_dir: Path = SHARED_DIR, verify: bool = True):
    """Nạp (fit, validation). verify=True: kiểm tra SHA-256 theo manifest."""
    shared_dir = Path(shared_dir)
    fit_path, val_path = shared_dir / "fit.csv", shared_dir / "validation.csv"
    if verify:
        manifest = read_manifest(shared_dir / "split_manifest.json")
        for key, path in (("fit_sha256", fit_path), ("validation_sha256", val_path)):
            actual = sha256_file(path)
            if actual != manifest[key]:
                raise ValueError(f"Hash {path.name} không khớp manifest ({actual} != {manifest[key]})")
    fit = _check_frame(pd.read_csv(fit_path), "fit")
    val = _check_frame(pd.read_csv(val_path), "validation")
    return fit, val


def load_test_partition(shared_dir: Path = SHARED_DIR, test_path: Path = TEST_PATH) -> pd.DataFrame:
    """CHỈ gọi từ notebook 05 trong cell Final Test. Kiểm tra hash trước khi đọc dữ liệu."""
    manifest = read_manifest(Path(shared_dir) / "split_manifest.json")
    actual = sha256_file(test_path)
    if actual != manifest["test_sha256"]:
        raise ValueError("Hash test.csv không khớp manifest; dừng Final Test.")
    return _check_frame(pd.read_csv(test_path), "test")
