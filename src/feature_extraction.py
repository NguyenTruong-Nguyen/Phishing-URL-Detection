"""Trích xuất 24 feature từ chuỗi URL. Đây là extractor DUY NHẤT của dự án.

Notebook và app Streamlit đều import từ file này. Không truy cập website đích.
Quy ước:
- Chỉ nhận scheme khi nó nằm ở ĐẦU chuỗi (vd. ``http://``); "://" trong query
  không được tính là scheme.
- Hostname dạng IP: subdomain_count = 0, tld_length = 0.
- TLD là nhãn cuối của hostname (vd. ``.edu.vn`` -> "vn").
- Ký tự đặc biệt = mọi ký tự không phải chữ/số ASCII (chữ có dấu bị tính là đặc biệt).
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Iterable
from urllib.parse import urlsplit

import pandas as pd

FEATURE_COLUMNS = [
    "url_length", "hostname_length", "count_dots", "count_hyphens",
    "count_underscores", "count_question_marks", "count_equal_signs",
    "count_at_signs", "count_ampersands", "count_percent_signs",
    "count_slashes", "count_digits", "digit_ratio", "special_char_count",
    "has_https", "is_ip_hostname", "has_www", "path_length",
    "path_segment_count", "query_length", "query_parameter_count",
    "subdomain_count", "tld_length", "character_entropy",
]

_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")
_LEADING_WWW_RE = re.compile(r"^www\.", re.IGNORECASE)


def has_scheme(url: str) -> bool:
    """True nếu URL có scheme ở đầu chuỗi."""
    return bool(_SCHEME_RE.match(url))


def _split(url: str):
    candidate = url if has_scheme(url) else "//" + url
    try:
        parts = urlsplit(candidate)
        hostname = (parts.hostname or "").lower()
        return parts, hostname
    except ValueError:
        return None, ""


def _is_ip(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname.strip("[]"))
        return True
    except ValueError:
        return False


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())


def extract_features(url: str) -> dict:
    """Trích 24 feature của một URL; trả về dict theo đúng thứ tự FEATURE_COLUMNS."""
    value = str(url).strip()
    parts, hostname = _split(value)
    path = parts.path if parts is not None else ""
    query = parts.query if parts is not None else ""
    is_ip = _is_ip(hostname)

    labels = [p for p in hostname.split(".") if p] if hostname else []
    if is_ip or len(labels) < 2:
        subdomain_count, tld_length = 0, 0
    else:
        subdomain_count, tld_length = len(labels) - 2, len(labels[-1])

    n = len(value)
    digits = sum(ch.isdigit() and ch.isascii() for ch in value)
    special = sum(not (ch.isascii() and ch.isalnum()) for ch in value)

    feats = {
        "url_length": n,
        "hostname_length": len(hostname),
        "count_dots": value.count("."),
        "count_hyphens": value.count("-"),
        "count_underscores": value.count("_"),
        "count_question_marks": value.count("?"),
        "count_equal_signs": value.count("="),
        "count_at_signs": value.count("@"),
        "count_ampersands": value.count("&"),
        "count_percent_signs": value.count("%"),
        "count_slashes": value.count("/"),
        "count_digits": digits,
        "digit_ratio": digits / n if n else 0.0,
        "special_char_count": special,
        "has_https": int(value.lower().startswith("https://")),
        "is_ip_hostname": int(is_ip),
        "has_www": int(hostname.startswith("www.")),
        "path_length": len(path),
        "path_segment_count": len([s for s in path.split("/") if s]),
        "query_length": len(query),
        "query_parameter_count": len([p for p in query.split("&") if p]),
        "subdomain_count": subdomain_count,
        "tld_length": tld_length,
        "character_entropy": _entropy(value),
    }
    return {k: feats[k] for k in FEATURE_COLUMNS}


def extract_features_df(urls: Iterable[str]) -> pd.DataFrame:
    """Trích feature cho nhiều URL, trả về DataFrame với cột FEATURE_COLUMNS."""
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def normalize_url_for_config_b(url: str) -> str:
    """Cấu hình B: bỏ scheme và "www." ở đầu URL (trước khi trích feature)."""
    value = str(url).strip()
    value = _SCHEME_RE.sub("", value, count=1)
    return _LEADING_WWW_RE.sub("", value, count=1)


CONFIG_B_DROP = ["has_https", "has_www"]


def extract_features_config_b(urls: Iterable[str]) -> pd.DataFrame:
    """Cấu hình B (chỉ để phân tích): chuẩn hóa URL, trích feature, bỏ has_https/has_www."""
    df = extract_features_df(normalize_url_for_config_b(u) for u in urls)
    return df.drop(columns=CONFIG_B_DROP)
