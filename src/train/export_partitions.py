"""Chia dữ liệu theo registered domain và xuất fit/validation/test.

Chạy từ source root:  python -m src.train.export_partitions
Test ~20% (seed 42); Validation ~14% phần còn lại (seed 43).
Dùng StratifiedGroupKFold: không domain nào nằm ở hai partition, đồng thời giữ cân bằng theo
(nhãn x URL có path hay không). Thử tối đa 30 seed và chọn seed có độ lệch cân bằng nhỏ nhất.
Việc chọn seed chỉ dựa trên phân phối nhãn/cấu trúc URL, KHÔNG dùng điểm của bất kỳ model nào.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.preprocessing import load_raw_dataset, registered_domain
from src.train._common import (CODE_FILES, FIT_PATH, HOLDOUT_DIR, MANIFEST_PATH, RAW_PATH,
                               SHARED_DIR, TEST_PATH, VALIDATION_PATH, sha256_file)

TEST_SIZE, VAL_SIZE = 0.20, 0.15   # mục tiêu; thực tế = 1/round(1/size) do chia theo fold
TEST_SEED, VAL_SEED, MAX_TRIES = 42, 43, 30


def has_path(url: str) -> int:
    """1 nếu URL có đường dẫn (sau host) khác rỗng; dùng để phân tầng, không phải feature của model."""
    rest = url.split("://", 1)[-1]
    return int("/" in rest and rest.split("/", 1)[1].strip("/") != "")


def imbalance(df: pd.DataFrame, part: pd.DataFrame, size: float) -> float:
    """Tổng độ lệch so với toàn bộ: tỷ lệ dòng, tỷ lệ phishing, tỷ lệ có path theo từng nhãn."""
    err = abs(len(part) / len(df) - size) + abs(part["label"].mean() - df["label"].mean())
    for lab in (0, 1):
        a, b = df[df["label"] == lab], part[part["label"] == lab]
        err += abs(b["_path"].mean() - a["_path"].mean()) if len(b) else 1.0
    return err


def group_split(df: pd.DataFrame, groups: pd.Series, size: float, seed: int, tries: int = MAX_TRIES):
    """Chia theo nhóm (domain), phân tầng theo nhãn x có-path; chọn seed ít lệch nhất trong ``tries`` lần."""
    df = df.copy()
    df["_path"] = [has_path(u) for u in df["url"]]
    strata = df["label"].values * 2 + df["_path"].values
    n_splits = max(2, round(1 / size))
    best = None
    for k in range(tries):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + k)
        rest_idx, part_idx = next(sgkf.split(df, strata, groups=groups))
        err = imbalance(df, df.iloc[part_idx], 1 / n_splits)
        if best is None or err < best[0]:
            best = (err, rest_idx, part_idx, seed + k)
    return best[1], best[2], best[3]


def build_partitions(df: pd.DataFrame, max_per_domain: int = 0):
    """Trả về (fit, validation, test, thông tin seed đã dùng); overlap domain = 0.

    max_per_domain > 0: mỗi registered domain giữ tối đa chừng đó URL (lấy mẫu cố định, seed 0) để vài domain
    khổng lồ (nền tảng hosting...) không chi phối một partition. 0 = không giới hạn.
    """
    required = {"url", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Cleaned dataset is empty")
    if df[["url", "label"]].isna().any().any():
        raise ValueError("Dataset contains missing URLs or labels")
    labels = set(pd.to_numeric(df["label"], errors="coerce").dropna().unique())
    if labels != {0, 1}:
        raise ValueError(f"Labels must include 0 (Legitimate) and 1 (Phishing); got {sorted(labels)}")
    if max_per_domain < 0:
        raise ValueError("max_per_domain must be zero or a positive integer")

    df = df.copy()
    df["_domain"] = [registered_domain(u) for u in df["url"]]
    if max_per_domain > 0:
        df = df.sample(frac=1, random_state=0)                       # xáo trộn cố định rồi giữ N dòng đầu mỗi domain
        df = df[df.groupby("_domain").cumcount() < max_per_domain].reset_index(drop=True)
    rest_idx, test_idx, test_seed = group_split(df, df["_domain"], TEST_SIZE, TEST_SEED)
    test, rest = df.iloc[test_idx], df.iloc[rest_idx]
    fit_idx, val_idx, val_seed = group_split(rest, rest["_domain"], VAL_SIZE, VAL_SEED)
    fit, val = rest.iloc[fit_idx], rest.iloc[val_idx]
    sets = [set(x["_domain"]) for x in (fit, val, test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("Có domain trùng giữa các partition")
    return fit, val, test, {"test_seed_used": test_seed, "validation_seed_used": val_seed}


def main(raw_path=RAW_PATH, force: bool = False, max_per_domain: int = 0) -> dict:
    output_paths = (FIT_PATH, VALIDATION_PATH, TEST_PATH, MANIFEST_PATH, SHARED_DIR / "partition_info.txt")
    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs and not force:
        names = ", ".join(str(path) for path in existing_outputs)
        sys.exit(f"Partition/output files already exist ({names}); refusing to overwrite without --force.")
    if max_per_domain < 0:
        sys.exit("--max-per-domain must be zero or a positive integer.")
    if not raw_path.exists():
        sys.exit(f"Không thấy dataset: {raw_path}")
    df = load_raw_dataset(raw_path)
    cleaned_rows = len(df)
    fit, val, test, seeds = build_partitions(df, max_per_domain)
    doms = {k: set(registered_domain(u) for u in v["url"]) for k, v in (("fit", fit), ("validation", val), ("test", test))}
    overlap = len(doms["fit"] & doms["validation"]) + len(doms["fit"] & doms["test"]) + len(doms["validation"] & doms["test"])
    balance = {k: {"phishing_rate": round(float(v["label"].mean()), 4),
                   "path_rate_legit": round(float(pd.Series([has_path(u) for u in v[v["label"] == 0]["url"]]).mean()), 4),
                   "path_rate_phish": round(float(pd.Series([has_path(u) for u in v[v["label"] == 1]["url"]]).mean()), 4)}
               for k, v in (("fit", fit), ("validation", val), ("test", test))}
    if overlap:
        sys.exit(f"Có {overlap} domain trùng giữa các partition")
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["url", "label"]
    fit[cols].to_csv(FIT_PATH, index=False)
    val[cols].to_csv(VALIDATION_PATH, index=False)
    test[cols].to_csv(TEST_PATH, index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_sha256": sha256_file(raw_path),
        "rows": {"cleaned": cleaned_rows, "partitioned": len(fit) + len(val) + len(test),
                 "fit": len(fit), "validation": len(val), "test": len(test)},
        "phishing_rate": {k: round(float(v["label"].mean()), 5)
                          for k, v in (("fit", fit), ("validation", val), ("test", test))},
        "label_convention": {"0": "Legitimate", "1": "Phishing"},
        "test_size": TEST_SIZE, "validation_size": VAL_SIZE,
        "test_seed": TEST_SEED, "validation_seed": VAL_SEED, **seeds,
        "max_per_domain": max_per_domain,
        "domain_overlap": overlap,
        "balance": balance,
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
    ap.add_argument("--max-per-domain", type=int, default=0, help="0 = không giới hạn")
    args = ap.parse_args()
    main(force=args.force, max_per_domain=args.max_per_domain)