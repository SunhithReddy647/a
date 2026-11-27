"""
Unit tests for the model registry and neural architectures.
"""

import unittest
import torch
from ml.models import build_model, get_gradcam_target_layer, count_parameters, estimate_model_size_mb


class TestModelRegistry(unittest.TestCase):

    def test_build_all_architectures(self):
        architectures = ["ResNet50", "VGG16", "EfficientNet-B0"]
        num_classes = 21

        for arch in architectures:
            model = build_model(arch, num_classes=num_classes, pretrained=False)
            self.assertIsNotNone(model)

            # Test forward pass with dummy batch
            dummy = torch.randn(2, 3, 224, 224)
            with torch.no_grad():
                out = model(dummy)
            self.assertEqual(out.shape, (2, num_classes), f"Output shape failed for {arch}")

    def test_gradcam_target_layers(self):
        m_r50 = build_model("ResNet50", num_classes=21, pretrained=False)
        m_vgg = build_model("VGG16", num_classes=21, pretrained=False)
        m_eff = build_model("EfficientNet-B0", num_classes=21, pretrained=False)

        layer_r50 = get_gradcam_target_layer(m_r50, "ResNet50")
        layer_vgg = get_gradcam_target_layer(m_vgg, "VGG16")
        layer_eff = get_gradcam_target_layer(m_eff, "EfficientNet-B0")

        self.assertIsNotNone(layer_r50)
        self.assertIsNotNone(layer_vgg)
        self.assertIsNotNone(layer_eff)

    def test_parameter_counts(self):
        m_eff = build_model("EfficientNet-B0", num_classes=21, pretrained=False)
        params = count_parameters(m_eff)
        self.assertGreater(params["total"], 3_000_000)
        self.assertGreater(params["trainable"], 0)


if __name__ == "__main__":
    unittest.main()

