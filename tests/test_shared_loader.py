import json
import shutil

import pytest

from src.train import _common, export_partitions
from tests.helpers import make_synthetic_raw


@pytest.fixture()
def exported(tmp_path, monkeypatch):
    """Export partition giả vào thư mục tạm, không đụng dữ liệu thật."""
    shared, holdout = tmp_path / "shared", tmp_path / "holdout"
    mp = monkeypatch.setattr
    for mod in (_common, export_partitions):
        mp(mod, "SHARED_DIR", shared, raising=False)
        mp(mod, "HOLDOUT_DIR", holdout, raising=False)
        mp(mod, "FIT_PATH", shared / "fit.csv", raising=False)
        mp(mod, "VALIDATION_PATH", shared / "validation.csv", raising=False)
        mp(mod, "MANIFEST_PATH", shared / "split_manifest.json", raising=False)
        mp(mod, "TEST_PATH", holdout / "test.csv", raising=False)
    raw = tmp_path / "raw.csv"
    make_synthetic_raw(300).to_csv(raw, index=False)
    manifest = export_partitions.main(raw_path=raw)
    return shared, holdout, manifest


def test_no_domain_overlap_and_sizes(exported):
    shared, holdout, manifest = exported
    fit, val = _common.load_shared_partitions(shared)
    assert len(fit) == manifest["rows"]["fit"] and len(val) == manifest["rows"]["validation"]
    from src.preprocessing import registered_domain
    doms = [set(registered_domain(u) for u in d["url"]) for d in (fit, val)]
    assert not doms[0] & doms[1]
    assert set(fit["label"]) == {0, 1}


def test_hash_mismatch_detected(exported):
    shared, _, _ = exported
    with open(shared / "fit.csv", "a", encoding="utf-8") as f:
        f.write("http://tamper.com,1\n")
    with pytest.raises(ValueError, match="không khớp"):
        _common.load_shared_partitions(shared)


def test_test_partition_hash_checked(exported):
    shared, holdout, _ = exported
    assert len(_common.load_test_partition(shared, holdout / "test.csv")) > 0
    with open(holdout / "test.csv", "a", encoding="utf-8") as f:
        f.write("http://tamper.com,1\n")
    with pytest.raises(ValueError):
        _common.load_test_partition(shared, holdout / "test.csv")


def test_refuses_re_export(exported):
    with pytest.raises(SystemExit):
        export_partitions.main()
