"""Đọc và làm sạch dataset (hiện dùng dataset2.csv); chuẩn hóa nhãn về quy ước nội bộ.

dataset2.csv: cột ``URL``, ``Label``; Label 0 = hợp lệ, 1 = phishing (trùng quy ước nội bộ).
Nhãn nội bộ  : 0 = Legitimate, 1 = Phishing.
(PhiUSIIL cũ có nhãn ngược: 1 = hợp lệ, 0 = phishing -> cần mapping {0: 1, 1: 0}.)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.feature_extraction import has_scheme

LABEL_MAPPING = {0: 0, 1: 1}  # nhãn gốc dataset2 -> nhãn nội bộ (giữ nguyên)
PHIUSIIL_LABEL_MAPPING = {0: 1, 1: 0}  # chỉ để tham khảo, KHÔNG dùng với dataset2
LABEL_NAMES = {0: "Legitimate", 1: "Phishing"}
RAW_URL_COLUMN = "URL"
RAW_LABEL_COLUMN = "Label"
MAX_URL_LENGTH = 2048
_ALLOWED_SCHEMES = ("http://", "https://", "ftp://")


def inspect_url(url) -> tuple[bool, str]:
    """Kiểm tra URL có đủ điều kiện để trích feature không. Trả về (hợp lệ, lý do).

    Hạn chế đã biết: URL thiếu scheme nhưng có "://" trong query bị coi là malformed.
    """
    if not isinstance(url, str):
        return False, "không phải chuỗi"
    value = url.strip()
    if not value:
        return False, "rỗng"
    if len(value) > MAX_URL_LENGTH:
        return False, f"dài hơn {MAX_URL_LENGTH} ký tự"
    if any(ch.isspace() for ch in value):
        return False, "chứa khoảng trắng"
    if has_scheme(value):
        if not value.lower().startswith(_ALLOWED_SCHEMES):
            return False, "scheme không được hỗ trợ"
        rest = value.split("://", 1)[1]
    else:
        if "://" in value:
            return False, "thiếu scheme nhưng chứa '://' (malformed)"
        rest = value
    host = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    host = host.rsplit("@", 1)[-1]
    if not host or host.startswith("."):
        return False, "không có hostname"
    return True, "ok"


@lru_cache(maxsize=1)
def _tld_extractor():
    import tldextract

    return tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)  # offline, dùng danh sách đi kèm


def registered_domain(url: str) -> str:
    """Registered domain (vd. 'example.co.uk') dùng làm nhóm khi chia dữ liệu."""
    value = url.strip()
    ext = _tld_extractor()(value if has_scheme(value) else "//" + value)
    if ext.top_domain_under_public_suffix:
        return ext.top_domain_under_public_suffix.lower()
    return (ext.domain or ext.suffix or value).lower()


def load_raw_dataset(path: str | Path) -> pd.DataFrame:
    """Đọc CSV gốc, trả về DataFrame hai cột url, label (nhãn nội bộ), đã làm sạch."""
    raw = pd.read_csv(path)
    lower = {c.lower(): c for c in raw.columns}
    missing = [c for c in (RAW_URL_COLUMN, RAW_LABEL_COLUMN) if c.lower() not in lower]
    if missing:
        raise ValueError(f"Thiếu cột {missing}; file có cột {list(raw.columns)}")
    raw = raw.rename(columns={lower[RAW_URL_COLUMN.lower()]: "url", lower[RAW_LABEL_COLUMN.lower()]: "label"})
    return clean_dataset(raw[["url", "label"]])


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa nhãn, bỏ dòng thiếu/malformed, bỏ URL trùng (URL trùng khác nhãn bị loại hết)."""
    out = df[["url", "label"]].dropna().copy()
    out["url"] = out["url"].astype(str).str.strip()
    out["label"] = pd.to_numeric(out["label"], errors="coerce")
    out = out[out["label"].isin(LABEL_MAPPING)]
    out["label"] = out["label"].astype(int).map(LABEL_MAPPING)
    out = out[[inspect_url(u)[0] for u in out["url"]]]
    conflict = out.groupby("url")["label"].nunique()
    out = out[~out["url"].isin(conflict[conflict > 1].index)]
    out = out.drop_duplicates(subset="url")
    return out.reset_index(drop=True)
