import pytest

from src.feature_extraction import (FEATURE_COLUMNS, extract_features, extract_features_config_b,
                                    extract_features_df, has_scheme, normalize_url_for_config_b)


def test_24_features_in_order():
    assert len(FEATURE_COLUMNS) == 24
    assert list(extract_features("https://www.example.com/a/b?x=1&y=2").keys()) == FEATURE_COLUMNS


def test_basic_values():
    f = extract_features("https://www.example.com/a/b?x=1&y=2")
    assert f["has_https"] == 1 and f["has_www"] == 1 and f["is_ip_hostname"] == 0
    assert f["path_length"] == 4 and f["path_segment_count"] == 2
    assert f["query_length"] == 7 and f["query_parameter_count"] == 2
    assert f["subdomain_count"] == 1 and f["tld_length"] == 3
    assert f["hostname_length"] == len("www.example.com")


def test_scheme_only_at_start():
    assert has_scheme("http://a.com") and not has_scheme("example.com/r?u=http://evil.com")
    f = extract_features("example.com/r?u=http://evil.com")
    assert f["has_https"] == 0 and f["hostname_length"] == len("example.com")


def test_ip_has_no_subdomain_or_tld():
    f = extract_features("http://192.168.1.10/login")
    assert f["is_ip_hostname"] == 1 and f["subdomain_count"] == 0 and f["tld_length"] == 0


def test_missing_scheme_and_multilevel_tld():
    f = extract_features("uit.edu.vn/path")
    assert f["tld_length"] == 2 and f["subdomain_count"] == 1 and f["has_https"] == 0


def test_accented_chars_are_special():
    assert extract_features("http://a.com/é")["special_char_count"] > extract_features("http://a.com/e")["special_char_count"]


def test_config_b_normalization_and_columns():
    assert normalize_url_for_config_b("https://www.a.com/x") == "a.com/x"
    assert normalize_url_for_config_b("http://b.com/www.x") == "b.com/www.x"
    df = extract_features_config_b(["https://www.a.com/x", "a.com/x"])
    assert "has_https" not in df and "has_www" not in df and df.shape == (2, 22)
    assert df.iloc[0].equals(df.iloc[1])


def test_df_shape_and_no_crash_on_weird_input():
    df = extract_features_df(["http://[::1", "", "http://", "a@b@c.com"])
    assert df.shape == (4, 24)
    assert not df.isna().any().any()
