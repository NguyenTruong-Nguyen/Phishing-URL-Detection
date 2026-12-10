"""Chia dữ liệu theo registered domain và xuất fit/validation/test.

Chạy từ source root:  python -m src.train.export_partitions
Test 20% (seed 42); Validation 15% phần còn lại (seed 43); thử tối đa 30 seed liên tiếp
và nhận lần đầu có tỷ lệ dòng và tỷ lệ phishing gần mục tiêu.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.preprocessing import load_raw_dataset, registered_domain
from src.train._common import (CODE_FILES, FIT_PATH, HOLDOUT_DIR, MANIFEST_PATH, RAW_PATH,
                               SHARED_DIR, TEST_PATH, VALIDATION_PATH, sha256_file)

TEST_SIZE, VAL_SIZE = 0.20, 0.15
TEST_SEED, VAL_SEED, MAX_TRIES = 42, 43, 30


def group_split(df: pd.DataFrame, groups: pd.Series, size: float, seed: int, tries: int = MAX_TRIES):
    """GroupShuffleSplit; nhận lần đầu có tỷ lệ dòng và phishing lệch <= 0,02, không thì lần tốt nhất."""
    overall = df["label"].mean()
    best = None
    for k in range(tries):
        gss = GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed + k)
        rest_idx, part_idx = next(gss.split(df, groups=groups))
        part = df.iloc[part_idx]
        err = abs(len(part) / len(df) - size) + abs(part["label"].mean() - overall)
        if best is None or err < best[0]:
            best = (err, rest_idx, part_idx, seed + k)
        if abs(len(part) / len(df) - size) <= 0.02 and abs(part["label"].mean() - overall) <= 0.02:
            return rest_idx, part_idx, seed + k
    return best[1], best[2], best[3]


def build_partitions(df: pd.DataFrame):
    """Trả về (fit, validation, test, thông tin seed đã dùng); overlap domain = 0."""
    df = df.copy()
    df["_domain"] = [registered_domain(u) for u in df["url"]]
    rest_idx, test_idx, test_seed = group_split(df, df["_domain"], TEST_SIZE, TEST_SEED)
    test, rest = df.iloc[test_idx], df.iloc[rest_idx]
    fit_idx, val_idx, val_seed = group_split(rest, rest["_domain"], VAL_SIZE, VAL_SEED)
    fit, val = rest.iloc[fit_idx], rest.iloc[val_idx]
    sets = [set(x["_domain"]) for x in (fit, val, test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("Có domain trùng giữa các partition")
    return fit, val, test, {"test_seed_used": test_seed, "validation_seed_used": val_seed}


def main(raw_path=RAW_PATH, force: bool = False) -> dict:
    if MANIFEST_PATH.exists() and not force:
        sys.exit("Partition đã tồn tại. Không export lại (dùng --force nếu thật sự cần).")
    if not raw_path.exists():
        sys.exit(f"Không thấy dataset: {raw_path}")
    df = load_raw_dataset(raw_path)
    fit, val, test, seeds = build_partitions(df)
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["url", "label"]
    fit[cols].to_csv(FIT_PATH, index=False)
    val[cols].to_csv(VALIDATION_PATH, index=False)
    test[cols].to_csv(TEST_PATH, index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_sha256": sha256_file(raw_path),
        "rows": {"cleaned": len(df), "fit": len(fit), "validation": len(val), "test": len(test)},
        "phishing_rate": {k: round(float(v["label"].mean()), 5)
                          for k, v in (("fit", fit), ("validation", val), ("test", test))},
        "label_convention": {"0": "Legitimate", "1": "Phishing"},
        "test_size": TEST_SIZE, "validation_size": VAL_SIZE,
        "test_seed": TEST_SEED, "validation_seed": VAL_SEED, **seeds,
        "domain_overlap": 0,
        "fit_sha256": sha256_file(FIT_PATH),
        "validation_sha256": sha256_file(VALIDATION_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "test_relative_path": "..\\holdout\\test.csv",
        "code_sha256": {k: sha256_file(p) for k, p in CODE_FILES.items()},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (SHARED_DIR / "partition_info.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in manifest.items() if k != "code_sha256") + "\n",
        encoding="utf-8")
    print(json.dumps(manifest["rows"], indent=2))
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(force=ap.parse_args().force)
