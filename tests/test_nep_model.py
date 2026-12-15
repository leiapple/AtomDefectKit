import hashlib

import pytest

import atomdefectkit
from atomdefectkit.models import nep


def test_nep_metadata_defaults_to_nep89():
    metadata = atomdefectkit.available_model_metadata()["nep"]

    assert metadata["model_name"]["default"] == "nep89"
    assert "nep89" in metadata["model_name"]["choices"]


def test_nep_cache_dir_honours_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMDEFECTKIT_CACHE", str(tmp_path))
    assert nep.nep_cache_dir() == tmp_path / "nep"


def test_pretrained_nep_path_rejects_unknown_model(tmp_path):
    with pytest.raises(ValueError, match="Unknown NEP model"):
        nep.pretrained_nep_path("nep42", cache_dir=tmp_path)


def test_pretrained_nep_path_uses_verified_cache(monkeypatch, tmp_path):
    content = b"nep4_zbl 1 W\n"
    spec = {"filename": "fake.txt", "url": "https://invalid.example/fake.txt"}
    spec["sha256"] = hashlib.sha256(content).hexdigest()
    monkeypatch.setitem(nep.PRETRAINED_NEP_MODELS, "fake", spec)
    (tmp_path / "fake.txt").write_bytes(content)

    def no_download(*args, **kwargs):
        raise AssertionError("cached file should be used")

    monkeypatch.setattr(nep.urllib.request, "urlopen", no_download)
    assert nep.pretrained_nep_path("fake", cache_dir=tmp_path) == tmp_path / "fake.txt"


def test_load_nep_reports_missing_model_file(tmp_path):
    pytest.importorskip("calorine")
    with pytest.raises(ValueError, match="NEP model file not found"):
        atomdefectkit.load_model("nep", {"model_path": str(tmp_path / "missing.txt")}, device="cpu")
