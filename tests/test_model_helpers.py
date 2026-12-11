import logging

from atomdefectkit.model_errors import format_model_error, format_unknown_model_error
from atomdefectkit.models.grace import GRACE_MODEL_CHOICES, resolve_grace_model_name
from atomdefectkit.registry import MODEL_METADATA, MODEL_REGISTRY, register_model
from atomdefectkit.utils.progress import progress


def test_format_unknown_model_error_lists_available_models():
    message = format_unknown_model_error("mystery", ["mace", "upet"])

    assert "Unknown model 'mystery'." in message
    assert "- 'mace'" in message
    assert "- 'upet'" in message


def test_format_unknown_model_error_handles_empty_registry():
    message = format_unknown_model_error("mystery", [])

    assert "Unknown model 'mystery'." in message
    assert "(none found)" in message


def test_format_model_error_includes_known_metadata():
    MODEL_METADATA["test-model"] = {"alpha": {"default": 1}}
    try:
        message = format_model_error("test-model", {"alpha": 2}, ValueError("boom"))
    finally:
        MODEL_METADATA.pop("test-model", None)

    assert "Model: test-model" in message
    assert "Error type: ValueError" in message
    assert '"default": 1' in message


def test_register_model_stores_lowercase_name_and_metadata():
    @register_model("Temp-Model", metadata={"beta": {"default": 3}})
    def builder(params, device):
        return params, device

    try:
        assert MODEL_REGISTRY["temp-model"] is builder
        assert MODEL_METADATA["temp-model"] == {"beta": {"default": 3}}
    finally:
        MODEL_REGISTRY.pop("temp-model", None)
        MODEL_METADATA.pop("temp-model", None)


def test_progress_logs_at_info_level(caplog):
    with caplog.at_level(logging.INFO, logger="atomdefectkit.progress"):
        progress("hello world")

    assert [(r.name, r.levelno, r.getMessage()) for r in caplog.records] == [
        ("atomdefectkit.progress", logging.INFO, "hello world")
    ]


def test_resolve_grace_model_name_supports_explicit_foundation_name():
    model_name = resolve_grace_model_name({"model_name": "GRACE-2L-SMAX-OMAT-large"})

    assert model_name == "GRACE-2L-SMAX-OMAT-large"
    assert "GRACE-2L-SMAX-OMAT-large" in GRACE_MODEL_CHOICES


def test_resolve_grace_model_name_preserves_legacy_mapping():
    model_name = resolve_grace_model_name(
        {"model_task": "oam", "model_size": "large", "num_layers": 2}
    )

    assert model_name == "GRACE-2L-OMAT-large-ft-AM"
