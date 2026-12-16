"""Check spatial constraints throughout trigger optimization and extraction."""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import trigger


class TinyConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_size = 8
        self.filters2 = 2
        self.conv1 = nn.Conv2d(1, 2, 3, padding=1)
        self.conv2 = nn.Conv2d(2, 2, 3, padding=1)
        self.pool = nn.AvgPool2d(2)
        self.seen_inputs = []

    def forward(self, x):
        self.seen_inputs.append(x.detach().clone())
        return self.pool(self.conv2(self.pool(self.conv1(x)))).flatten(1)


class MaskedTriggerTests(unittest.TestCase):
    def test_mask_constrains_optimization_and_final_extraction_even_with_blur(self):
        config = SimpleNamespace(image_size=8, input_channels=1, mean=(0.,), std=(1.,))
        inputs = np.full((4, 1, 8, 8), 0.5, dtype=np.float32)
        outside = np.ones((1, 8, 8), dtype=bool)
        outside[:, -3:, -3:] = False
        for use_blur in (False, True):
            with self.subTest(use_blur=use_blur):
                torch.manual_seed(42)
                model = TinyConvNet()
                with (patch.object(trigger, "get_raw_dataset", return_value=(inputs, np.zeros(4))),
                      patch.object(trigger, "get_dataset_config", return_value=config),
                      contextlib.redirect_stdout(io.StringIO())):
                    delta, indices, direction = trigger.optimize_masked_trigger(
                        model, "convnet", "synthetic", torch.device("cpu"),
                        num_epochs=2, batch_size=2, num_valids=4, k=2,
                        use_blur=use_blur, eps=0.1,
                    )
                self.assertEqual(delta.shape, (1, 8, 8))
                np.testing.assert_array_equal(delta[outside], 0)
                self.assertTrue(np.any(delta[:, -3:, -3:] != 0))
                self.assertLessEqual(float(np.abs(delta).max()), 0.1)
                self.assertEqual(indices.shape, (2,))
                self.assertEqual(direction.shape, (8,))
                self.assertTrue(np.isfinite(direction).all())
                for seen in model.seen_inputs:
                    torch.testing.assert_close(seen[:, outside], torch.full_like(seen[:, outside], 0.5))
                # PCA's last triggered pass must use the returned masked delta.
                torch.testing.assert_close(model.seen_inputs[-1], torch.tensor(inputs[-2:] + delta))


if __name__ == "__main__":
    unittest.main()
