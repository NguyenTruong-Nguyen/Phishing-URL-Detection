"""Kiểm tra bundle thật (bỏ qua nếu chưa chạy notebook 05)."""
import pytest

from src.train._common import SOURCE_ROOT

BUNDLE = SOURCE_ROOT / "models" / "demo_bundle.joblib"


@pytest.mark.skipif(not BUNDLE.exists(), reason="chưa có models/demo_bundle.joblib")
def test_real_bundle_is_valid():
    import importlib.util
    spec = importlib.util.spec_from_file_location("demo_app", SOURCE_ROOT / "notebooks" / "demo_app.py")
    app = importlib.util.module_from_spec(spec); spec.loader.exec_module(app)
    bundle = app.load_bundle()
    assert app.validate_bundle(bundle) == []
    assert set(bundle["models"]) == {"Random Forest", "Logistic Regression", "KNN"}
    assert bundle["label_mapping"] == {0: "Legitimate", 1: "Phishing"}
