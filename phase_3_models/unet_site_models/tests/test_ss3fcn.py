import unittest

import torch

from model.ss3fcn import SS3FCN


class SS3FCNTests(unittest.TestCase):
    def test_full_band_input_produces_dense_logits_and_gradients(self):
        model = SS3FCN(
            in_channels=296,
            out_channels=3,
            spatial_channels=(4, 8, 12, 16),
            spectral_channels=(4, 8, 12, 20, 16),
        )
        image = torch.randn(1, 296, 8, 8, requires_grad=True)

        logits = model(image)
        self.assertEqual(tuple(logits.shape), (1, 3, 8, 8))

        targets = torch.zeros(1, 8, 8, dtype=torch.long)
        targets[:, 0, :] = -1
        loss = torch.nn.functional.cross_entropy(logits, targets, ignore_index=-1)
        loss.backward()
        self.assertIsNotNone(image.grad)
        self.assertTrue(torch.isfinite(image.grad).all())

    def test_uses_published_full_hyperspectral_branch_widths_by_default(self):
        model = SS3FCN(in_channels=296, out_channels=3)

        self.assertEqual(model.spatial_branch[-1][0].out_channels, 256)
        self.assertEqual(model.spectral_branch[-2][0].out_channels, 512)
        self.assertEqual(model.spectral_branch[-1][0].out_channels, 256)
        self.assertEqual(model.classifier.in_channels, 512)

    def test_rejects_incorrect_band_count(self):
        model = SS3FCN(
            in_channels=40,
            out_channels=3,
            spatial_channels=(2, 2, 2, 2),
            spectral_channels=(2, 2, 2, 2, 2),
        )

        with self.assertRaisesRegex(ValueError, "Expected 40 input bands"):
            model(torch.randn(1, 39, 4, 4))

    def test_rejects_too_few_spectral_channels(self):
        with self.assertRaisesRegex(ValueError, "at least 10"):
            SS3FCN(in_channels=9, out_channels=3)


if __name__ == "__main__":
    unittest.main()
