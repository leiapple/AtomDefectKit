import pytest

import atomdefectkit

EXPECTED_MODELS = {
    "7net",
    "chgnet",
    "dpa",
    "fairchem",
    "grace",
    "mace",
    "mattersim",
    "nep",
    "nequip",
    "nequix",
    "pace",
    "upet",
}


def test_available_models_includes_registered_backends():
    assert set(atomdefectkit.available_models()) == EXPECTED_MODELS


def test_available_model_metadata_imports_lazy_registrations():
    metadata = atomdefectkit.available_model_metadata()

    assert EXPECTED_MODELS.issubset(metadata)
    assert metadata["pace"]["potential_file"]["required"] is True
    assert metadata["fairchem"]["model_task"]["default"] == "omat"
    assert "GRACE-2L-SMAX-OMAT-large" in metadata["grace"]["model_name"]["choices"]


def test_load_model_reports_unknown_model():
    with pytest.raises(ValueError, match="Unknown model 'does-not-exist'"):
        atomdefectkit.load_model("does-not-exist")


def test_load_model_checks_required_parameters():
    with pytest.raises(ValueError, match="potential_file"):
        atomdefectkit.load_model("pace", {}, device="cpu")


def test_basic_properties_and_load_model_share_errors():
    with pytest.raises(ValueError, match="Unknown model 'does-not-exist'"):
        atomdefectkit.BasicProperties(model_name="does-not-exist")
