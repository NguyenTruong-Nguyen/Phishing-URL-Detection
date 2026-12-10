import pandas as pd
import pytest

from src.preprocessing import clean_dataset, inspect_url, registered_domain
from tests.helpers import make_synthetic_raw


@pytest.mark.parametrize("url,ok", [
    ("https://www.example.com/a", True), ("example.com/path?x=1", True),
    ("http://1.2.3.4/x", True), ("", False), ("a b.com", False),
    ("example.com/r?u=http://evil.com", False), ("mailto://x", False),
    ("http:///nohost", False), (None, False),
])
def test_inspect_url(url, ok):
    assert inspect_url(url)[0] is ok


def test_label_kept_and_cleaning():
    raw = pd.DataFrame({"url": ["https://a.com", "http://b.com", "http://b.com", "http://c.com", "http://c.com", ""],
                        "label": [0, 1, 1, 0, 1, 0]})
    out = clean_dataset(raw).set_index("url")["label"]
    assert out["https://a.com"] == 0      # dataset2: 0 = hợp lệ giữ nguyên
    assert out["http://b.com"] == 1       # dataset2: 1 = phishing giữ nguyên
    assert "http://c.com" not in out.index  # nhãn mâu thuẫn bị loại
    assert len(out) == 2


def test_registered_domain():
    assert registered_domain("https://a.b.example.co.uk/x") == "example.co.uk"
    assert registered_domain("www.uit.edu.vn/x") == "uit.edu.vn"
    assert registered_domain("http://1.2.3.4/x")


def test_synthetic_cleaning_drops_junk():
    raw = make_synthetic_raw(40).rename(columns={"URL": "url", "Label": "label"})
    assert len(clean_dataset(raw)) < len(raw)


def test_load_raw_dataset_dataset2_format(tmp_path):
    from src.preprocessing import load_raw_dataset
    path = tmp_path / "d.csv"
    pd.DataFrame({"URL": ["https://a.com", "http://evil.top/x"], "Label": [0, 1]}).to_csv(path, index=False)
    out = load_raw_dataset(path).set_index("url")["label"]
    assert out["https://a.com"] == 0 and out["http://evil.top/x"] == 1
