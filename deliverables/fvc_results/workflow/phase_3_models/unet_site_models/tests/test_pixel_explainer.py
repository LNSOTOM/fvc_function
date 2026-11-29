import sys
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


MODEL_ROOT = Path(__file__).resolve().parents[1]
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from visualization.pixel_explainer import (  # noqa: E402
    ablate_activation_channel,
    explain_pixel,
    load_model,
    semantic_logits,
)


class TinySegmentationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=False)
        self.head = nn.Conv2d(3, 2, kernel_size=1, bias=False)
        nn.init.constant_(self.features.weight, 0.25)
        nn.init.constant_(self.head.weight, 0.5)

    def forward(self, x):
        return self.head(torch.relu(self.features(x)))


class PixelExplainerTests(unittest.TestCase):
    def test_load_model_uses_network_weights_not_training_loss_buffers(self):
        class TrainingWrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = TinySegmentationModel()
                self.criterion = nn.CrossEntropyLoss(weight=torch.ones(2))

        module = ModuleType("model.unet_module")
        module.UNetModule = TrainingWrapper
        original = TrainingWrapper()
        network_state = original.model.state_dict()
        wrapped_state = {f"model.{key}": value for key, value in network_state.items()}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            with patch.dict(sys.modules, {"model.unet_module": module}):
                for state in (network_state, wrapped_state, {"state_dict": wrapped_state}):
                    with self.subTest(wrapped=isinstance(state.get("state_dict"), dict)):
                        torch.save(state, checkpoint)
                        loaded = load_model(checkpoint)
                        for key, expected in network_state.items():
                            torch.testing.assert_close(loaded.model.state_dict()[key], expected)
                torch.save({"model.head.weight": network_state["head.weight"]}, checkpoint)
                with self.assertRaisesRegex(ValueError, "Missing keys"):
                    load_model(checkpoint)

    def test_missing_checkpoint_is_reported_before_model_import(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "missing.pth"
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint does not exist"):
                load_model(checkpoint)

    def test_model_import_does_not_restart_notebook_process(self):
        code = """
import os
import sys
from unittest.mock import patch

import matplotlib.pyplot
import torch

sys.path.insert(0, sys.argv[1])
os.environ.pop("_FVC_ENV_LIBS_BOOTSTRAPPED", None)
os.environ.pop("LD_LIBRARY_PATH", None)
sys.argv = ["ipykernel_launcher.py", "--f=kernel-test.json"]
with patch("os.execvpe", side_effect=AssertionError("Model import restarted the kernel")):
    from model.unet_module import UNetModule
print("MODEL_IMPORT_COMPLETED")
"""
        environment = dict(os.environ, SENSOR_PROFILE="mica_aug")
        result = subprocess.run(
            [sys.executable, "-c", code, str(MODEL_ROOT)],
            capture_output=True,
            text=True,
            env=environment,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("MODEL_IMPORT_COMPLETED", result.stdout)

    def test_explain_pixel_returns_map_band_and_layer_attributions(self):
        model = TinySegmentationModel().eval()
        model_input = torch.ones(1, 2, 8, 8)

        result = explain_pixel(
            model,
            model_input,
            class_index=1,
            y=4,
            x=4,
            layer_names=["features"],
        )

        self.assertEqual(result.prediction.shape, (8, 8))
        self.assertEqual(result.input_attribution.shape, (8, 8))
        self.assertEqual(result.band_attribution.shape, (2,))
        self.assertEqual(result.activations["features"].shape, (3, 8, 8))
        self.assertEqual(result.activation_attributions["features"].shape, (8, 8))
        self.assertEqual(result.channel_attributions["features"].shape, (3,))
        self.assertTrue(np.isclose(result.band_attribution.sum(), 1.0))

    def test_ablation_changes_downstream_logits_without_mutating_baseline(self):
        model = TinySegmentationModel().eval()
        model_input = torch.ones(1, 2, 8, 8)

        baseline, ablated = ablate_activation_channel(model, model_input, "features", 0)

        self.assertEqual(baseline.shape, ablated.shape)
        self.assertEqual(tuple(baseline.shape), (1, 2, 8, 8))
        self.assertTrue(torch.all(ablated < baseline))

    def test_semantic_logits_supports_multi_head_output_and_rejects_bad_shape(self):
        expected = torch.zeros(1, 3, 4, 4)
        self.assertIs(semantic_logits((expected, torch.ones(1, 1, 4, 4))), expected)
        with self.assertRaisesRegex(ValueError, "shape"):
            semantic_logits(torch.zeros(3, 4, 4))


if __name__ == "__main__":
    unittest.main()
