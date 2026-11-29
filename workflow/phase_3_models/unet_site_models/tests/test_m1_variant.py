import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


MODEL_ROOT = Path(__file__).resolve().parents[1]


class M1VariantTests(unittest.TestCase):
    def run_config(self, code, **overrides):
        environment = dict(os.environ)
        for name in (
            "MODEL_VARIANT", "SPECTRAL_EXPERIMENT_MODE", "USE_SPECTRAL_TRANSFORMER",
            "CLASS_WEIGHTS", "BE_WEIGHT_MULT", "USE_SENESCENCE_AWARE_LOSS",
            "USE_STRUCTURE_HEAD", "USE_INSTANCE_HEAD", "PRETRAINED_WEIGHTS_PATH",
            "FVC_CLASS_LABELS", "FVC_EXTRA_CLASS_LABELS", "CLASS_LABELS", "EXTRA_CLASS_LABELS",
        ):
            environment.pop(name, None)
        environment.update(
            MODEL_VARIANT="M1", SENSOR_PROFILE="mica_aug", PATCH_SIZE="304",
            USE_AUGMENTED_DATA="1", FVC_CLASS_LABELS="BE=0,NPV=1,PV=2",
        )
        environment.update(overrides)
        return subprocess.run(
            [sys.executable, "-c", code, str(MODEL_ROOT)],
            env=environment, capture_output=True, text=True, timeout=90,
        )

    def test_m1_network_loss_optimizer_and_checkpoint_roundtrip(self):
        code = """
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0, sys.argv[1])
import config_param as cp
from model.unet_module import UNetModule
from metrics.loss_functions import FocalLoss
from visualization.pixel_explainer import load_model, explain_pixel

torch.set_num_threads(1)
assert cp.MODEL_VARIANT == "M1"
assert cp.SPECTRAL_EXPERIMENT_MODE == "no_spectral"
assert not cp.USE_SPECTRAL_TRANSFORMER
assert not cp.USE_SPECTRAL_ADAPTER
assert not cp.USE_HIERARCHICAL_SPECTRAL_ATTENTION
assert not cp.USE_SPECTRAL_FUSION
assert cp.UNET_FEATURES == [64, 128, 256, 512]
assert cp.CLASS_NAMES == ["BE", "NPV", "PV"]
assert cp.USE_AUGMENTED_DATA
assert cp.CHECKPOINT_DIR.endswith("_M1")
assert isinstance(cp.CRITERION, FocalLoss)
assert cp.CRITERION.alpha == 1
assert cp.CRITERION.gamma == 2
assert cp.CRITERION.ignore_index == -1

model = UNetModule().eval()
assert isinstance(model.criterion, FocalLoss)
assert not model.model.use_spectral_adapter
assert model.model.spectral_transformer is None
assert model.model.bottleneck.conv[0].out_channels == 1024
optimizer = model.configure_optimizers()
assert isinstance(optimizer, torch.optim.Adam)
assert optimizer.defaults["lr"] == 1e-4
assert optimizer.defaults["weight_decay"] == 1e-4
assert optimizer.defaults["betas"] == (0.9, 0.999)
with torch.no_grad():
    patch_logits = model(torch.zeros(1, cp.IN_CHANNELS, 304, 304))
assert patch_logits.shape == (1, 3, 304, 304)
del patch_logits

sample = torch.randn(1, cp.IN_CHANNELS, 32, 32)
logits = model(sample)
assert logits.shape == (1, 3, 32, 32)
targets = torch.zeros(1, 32, 32, dtype=torch.long)
targets[:, 0, :] = -1
loss = model.criterion(logits, targets)
ce = F.cross_entropy(logits, targets, ignore_index=-1, reduction="none")
valid_ce = ce[targets != -1]
torch.testing.assert_close(loss, ((1 - torch.exp(-valid_ce)) ** 2 * valid_ce).mean())
all_ignored = model.criterion(logits, torch.full_like(targets, -1))
assert all_ignored.item() == 0
loss.backward()
assert torch.isfinite(model.model.final_conv.weight.grad).all()

checkpoint = Path(cp.CHECKPOINT_DIR).parent / "baseline.pth"
torch.save(model.state_dict(), checkpoint)
loaded = load_model(checkpoint)
with torch.no_grad():
    torch.testing.assert_close(loaded(sample), model(sample))
result = explain_pixel(loaded, sample, 0, 16, 16, ["model.final_conv"])
assert result.prediction.shape == (32, 32)
print("M1_VERIFIED")
"""
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_config(
                code, CHECKPOINT_DIR_OVERRIDE=str(Path(directory) / "experiment"),
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("M1_VERIFIED", result.stdout)

    def test_m1_rejects_conflicting_experiment_settings(self):
        code = "import sys; sys.path.insert(0, sys.argv[1]); import config_param"
        for overrides, expected in (
            ({"SPECTRAL_EXPERIMENT_MODE": "enhanced"}, "requires SPECTRAL_EXPERIMENT_MODE"),
            ({"USE_SPECTRAL_TRANSFORMER": "1"}, "requires USE_SPECTRAL_TRANSFORMER=0"),
            ({"CLASS_WEIGHTS": "1,2,1"}, "unweighted focal loss"),
            ({"USE_STRUCTURE_HEAD": "1"}, "requires USE_STRUCTURE_HEAD=0"),
            ({"PRETRAINED_WEIGHTS_PATH": "/tmp/example.pth"}, "trains from scratch"),
            ({"MODEL_VARIANT": "M2"}, "other presets are not implemented"),
        ):
            with self.subTest(overrides=overrides):
                result = self.run_config(code, **overrides)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)

    def test_unset_variant_preserves_existing_defaults(self):
        code = """
import sys
sys.path.insert(0, sys.argv[1])
import config_param as cp
from model.unet_module import UNetModule
from torch import nn
assert cp.MODEL_VARIANT == ""
assert cp.SPECTRAL_EXPERIMENT_MODE == "enhanced"
assert cp.USE_SPECTRAL_ADAPTER
model = UNetModule()
assert isinstance(model.criterion, nn.CrossEntropyLoss)
assert model.criterion.weight.tolist() == cp.torch.tensor(cp.FVC_CLASS_WEIGHTS).tolist()
print("EXISTING_DEFAULTS_VERIFIED")
"""
        result = self.run_config(code, MODEL_VARIANT="")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("EXISTING_DEFAULTS_VERIFIED", result.stdout)


if __name__ == "__main__":
    unittest.main()
