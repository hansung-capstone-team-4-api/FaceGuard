"""Exercise the exported-model contract with small, real ONNX graphs on CPU."""
import hashlib
import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from faceguard_engine import config
from faceguard_engine.errors import EngineError
from faceguard_engine.noise import onnx_backend as backend
from faceguard_engine.noise.optimize import apply


def install_model(tmp_path, monkeypatch, gain=0.04):
    path = tmp_path / "generator.onnx"
    gains = np.array([gain, gain / 2, -gain], np.float32).reshape(1, 3, 1, 1)
    graph = helper.make_graph(
        [helper.make_node("Mul", ["face112", "gain"], ["delta112"])], "test-generator",
        [helper.make_tensor_value_info("face112", TensorProto.FLOAT, [1, 3, 112, 112])],
        [helper.make_tensor_value_info("delta112", TensorProto.FLOAT, [1, 3, 112, 112])],
        [numpy_helper.from_array(gains, "gain")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, path)
    manifest = {"name": "faceguard-generator", "version": "test", "channels": 3,
                "eps": 0.04, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_name("generator-manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(config, "GENERATOR_PATH", path)
    monkeypatch.setattr(config, "GENERATOR_SHA256", None)
    monkeypatch.setattr(backend, "_session", None)
    monkeypatch.setattr(backend, "_session_key", None)
    monkeypatch.setattr(backend, "_mask", lambda: np.ones((112, 112), np.float32))
    monkeypatch.setattr(backend.faces, "align", lambda rgb, lm, size: (rgb, np.eye(2, 3, dtype=np.float32)))
    return path


@pytest.mark.parametrize("strength,scale", [("low", 0.5), ("normal", 0.75), ("high", 1.0)])
def test_real_onnx_units_and_rgb_channels(tmp_path, monkeypatch, strength, scale):
    install_model(tmp_path, monkeypatch)
    original = np.full((112, 112, 3), 128, np.uint8)
    delta, info = backend.make_noise(original, np.zeros(15), strength, None)
    expected = np.array([128 * 0.04, 128 * 0.02, -128 * 0.04]) * scale
    np.testing.assert_allclose(delta[50, 50], expected, atol=1e-5)
    result = apply(original, delta)
    np.testing.assert_array_equal(result[50, 50], np.round(128 + expected))
    assert info["generatorVersion"] == "test"
    assert info["eps"] == pytest.approx(255 * 0.04 * scale)


def test_tampered_model_rejected(tmp_path, monkeypatch):
    path = install_model(tmp_path, monkeypatch)
    assert backend.status()[0]
    path.write_bytes(path.read_bytes() + b"changed")
    assert not backend.status()[0]
    with pytest.raises(EngineError, match="GENERATOR_MISSING"):
        backend._get()


def test_explicit_hash_must_match_manifest(tmp_path, monkeypatch):
    install_model(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "GENERATOR_SHA256", "0" * 64)
    assert not backend.status()[0]


def test_invalid_manifest_unavailable(tmp_path, monkeypatch):
    path = install_model(tmp_path, monkeypatch)
    path.with_name("generator-manifest.json").write_text("{}")
    assert not backend.status()[0]


def test_output_outside_training_bound_rejected(tmp_path, monkeypatch):
    install_model(tmp_path, monkeypatch, gain=0.5)
    with pytest.raises(EngineError, match="GENERATOR_MISSING"):
        backend.make_noise(np.full((112, 112, 3), 255, np.uint8), np.zeros(15), "high", None)


def test_luma_backend_still_applies_to_all_channels():
    image = np.full((4, 5, 3), 128, np.uint8)
    np.testing.assert_array_equal(apply(image, np.ones((4, 5))), image + 1)
    with pytest.raises(ValueError):
        apply(image, np.ones((4, 4)))
