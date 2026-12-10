"""Logic của demo_app trên bundle nhỏ huấn luyện từ dữ liệu giả (không cần dữ liệu thật)."""
import importlib.util
import io
from copy import deepcopy

import numpy as np
import pytest
import sklearn

from src.feature_extraction import FEATURE_COLUMNS, extract_features_df
from src.modeling import MODEL_NAMES, build_model
from src.preprocessing import clean_dataset
from src.train._common import SOURCE_ROOT, sha256_file
from tests.helpers import make_synthetic_raw


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("demo_app", SOURCE_ROOT / "notebooks" / "demo_app.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bundle():
    df = clean_dataset(make_synthetic_raw(200).rename(columns={"URL": "url", "Label": "label"}))
    X, y = extract_features_df(df["url"]), df["label"].values
    models = {n: build_model(n).fit(X, y) for n in MODEL_NAMES}
    urls = ["https://www.example.com", "http://1.2.3.4/x.php?a=1"]
    feats = extract_features_df(urls)
    return {"models": models, "feature_columns": FEATURE_COLUMNS, "label_mapping": {0: "Legitimate", 1: "Phishing"},
            "selected_model": "Random Forest", "check_urls": urls, "check_features": feats,
            "check_proba": {n: m.predict_proba(feats)[:, 1] for n, m in models.items()},
            "fit_sha256": "x", "validation_sha256": "y",
            "feature_extraction_sha256": sha256_file(SOURCE_ROOT / "src" / "feature_extraction.py"),
            "validation_results": {}, "sklearn_version": sklearn.__version__}


def test_valid_bundle_passes(app, bundle):
    assert app.validate_bundle(bundle) == []


def test_bundle_detects_changed_extractor_and_missing_keys(app, bundle):
    assert app.validate_bundle({**bundle, "feature_extraction_sha256": "bad"})
    assert app.validate_bundle({k: v for k, v in bundle.items() if k != "models"})
    assert app.validate_bundle({**bundle, "feature_columns": FEATURE_COLUMNS[::-1]})


def test_invalid_inputs_rejected(app, bundle):
    bad = ["", "has space.com", "example.com/r?u=http://evil.com", None, "mailto://x"]
    out = app.predict_urls(bundle, bad)
    assert not out["valid"].any()
    assert out["Random Forest | nhãn"].isna().all()


@pytest.mark.parametrize("url", [
    "hello", "123", "localhost", "http://localhost:8501", "example..com",
    "example.com..", "123.456", "999.999.999.999", "http://[::1",
    "http://a.com:99999", "a b.com", "http://a.com/\x00",
])
def test_demo_url_rejects_invalid_hostname_or_parser_input(app, url):
    assert app.validate_demo_url(url)[0] is False


@pytest.mark.parametrize("url", [
    "example.com", "example.com.", "example.c", "my-site.com", "my_site.com",
    "https://www.uit.edu.vn/", "http://user:pass@example.com",
    "http://xn--e1afmkfd.xn--p1ai/", "http://пример.рф/",
    "http://192.168.1.10/login.php", "http://[::1]/", "http://a.com:8080/x",
])
def test_demo_url_accepts_supported_hostnames_and_ports(app, url):
    assert app.validate_demo_url(url) == (True, "ok")


@pytest.mark.parametrize(("payload", "expected"), [
    (b"", "rỗng"),
    (b"url,label\n\"unterminated\n", "CSV"),
    (b"url\n\xff", "bảng mã"),
    (b"label\n0\n", "url"),
    (b"url,label\n", "không có dòng dữ liệu"),
])
def test_read_uploaded_csv_reports_common_errors(app, payload, expected):
    frame, error = app.read_uploaded_csv(io.BytesIO(payload))
    assert frame is None
    assert expected in error


def test_read_uploaded_csv_accepts_url_only_file(app):
    frame, error = app.read_uploaded_csv(io.BytesIO(b"url\nexample.com\n"))
    assert error is None
    assert list(frame.columns) == ["url"]
    assert len(frame) == 1


def test_read_uploaded_csv_rejects_unquoted_comma_in_url(app):
    frame, error = app.read_uploaded_csv(io.BytesIO(b"url\nhttp://a.com/x,y\n"))
    assert frame is None
    assert "thừa cột" in error
    assert "ngoặc kép" in error


def test_read_uploaded_csv_preserves_quoted_comma_in_url(app):
    frame, error = app.read_uploaded_csv(io.BytesIO(b'url\n"http://a.com/x,y"\n'))
    assert error is None
    assert frame.loc[0, "url"] == "http://a.com/x,y"


def test_csv_missing_url_is_rejected_before_prediction(app, bundle, monkeypatch):
    def unexpected_prediction(*args, **kwargs):
        raise AssertionError("prediction must not run for a CSV without url")

    monkeypatch.setattr(app, "predict_urls", unexpected_prediction)
    frame, result, error = app.process_uploaded_csv(
        bundle, io.BytesIO(b"label\n0\n"), ["Random Forest"]
    )
    assert frame is None and result is None
    assert "url" in error


def test_csv_without_label_still_predicts(app, bundle):
    frame, result, error = app.process_uploaded_csv(
        bundle, io.BytesIO(b"url\nhttps://www.example.com\n"), ["Random Forest"]
    )
    assert error is None
    assert "label" not in frame.columns
    assert result["valid"].all()


def test_predict_all_models_and_labels(app, bundle):
    out = app.predict_urls(bundle, ["https://www.example.com", "http://1.2.3.4/x.php?a=1"])
    assert out["valid"].all()
    for n in MODEL_NAMES:
        assert out[f"{n} | nhãn"].isin(["Legitimate", "Phishing"]).all()
        assert out[f"{n} | P(phishing)"].between(0, 1).all()


def test_evaluate_labeled(app, bundle):
    import pandas as pd
    df = pd.DataFrame({"url": ["https://www.example.com", "http://1.2.3.4/x.php?a=1", "bad url", "http://a.com"],
                       "label": [0, 1, 1, 5]})
    table, pred, skipped = app.evaluate_labeled(bundle, df, ["Random Forest"])
    assert skipped == 2 and table.loc["Random Forest", ["tn", "fp", "fn", "tp"]].sum() == 2


def test_evaluate_labeled_with_no_usable_rows_returns_empty_metrics(app, bundle):
    import pandas as pd
    df = pd.DataFrame({"url": ["bad url", "https://a.com"], "label": [1, 9]})
    table, pred, skipped = app.evaluate_labeled(bundle, df, ["Random Forest"])
    assert table.empty
    assert len(pred) == 2
    assert skipped == 2


def test_bundle_rejects_missing_or_mismatched_sklearn_version(app, bundle):
    missing = app.validate_bundle({k: v for k, v in bundle.items() if k != "sklearn_version"})
    assert any("sklearn_version" in problem and sklearn.__version__ in problem for problem in missing)
    mismatch = app.validate_bundle({**bundle, "sklearn_version": "0.0.invalid"})
    assert any("bundle=0.0.invalid" in problem and sklearn.__version__ in problem for problem in mismatch)


def test_bundle_checks_model_classes_before_sample_probabilities(app, bundle):
    models = deepcopy(bundle["models"])
    model = deepcopy(models["Random Forest"])
    models["Random Forest"] = model
    model.named_steps["clf"].classes_ = np.array([1, 0])
    broken = {**bundle, "models": models,
              "check_proba": {"Random Forest": np.array([[99.0, 99.0]])}}
    problems = app.validate_bundle(broken)
    assert any("classes_" in problem and "[0, 1]" in problem for problem in problems)
    assert not any("xác suất mẫu" in problem for problem in problems)
