import unittest

import torch

from model.spectral_spatial_transformer import SpectralSpatialTransformerUNet


class SpectralSpatialTransformerTests(unittest.TestCase):
    def test_full_band_input_produces_dense_logits_and_gradients(self):
        model = SpectralSpatialTransformerUNet(in_channels=296, out_channels=3)
        image = torch.randn(1, 296, 64, 64, requires_grad=True)

        logits = model(image)
        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))

        logits.mean().backward()
        self.assertIsNotNone(image.grad)
        self.assertTrue(torch.isfinite(image.grad).all())

    def test_rejects_too_few_spectral_channels(self):
        with self.assertRaisesRegex(ValueError, "at least 8"):
            SpectralSpatialTransformerUNet(in_channels=3, out_channels=3)
