"""Validate parameter norm reporting without running a repair solver."""

import json
import math
import unittest

import torch

from .metrics import parameter_change_metrics, snapshot_parameters


class ParameterChangeChecks(unittest.TestCase):
    def test_known_change_includes_bias_and_unchanged_parameters(self):
        before = {"weight": torch.tensor([1., 2.]), "bias": torch.tensor([3.]),
                  "frozen": torch.tensor([12.])}
        after = {"weight": torch.tensor([4., 2.]), "bias": torch.tensor([7.]),
                 "frozen": torch.tensor([12.])}
        result = parameter_change_metrics(before, after)
        self.assertEqual(result["parameter_delta_l2"], 5.)
        self.assertAlmostEqual(result["parameter_l2_before"], math.sqrt(158))
        self.assertAlmostEqual(result["parameter_l2_after"], math.sqrt(213))
        self.assertEqual(result["parameter_count"], 4)
        json.dumps(result, allow_nan=False)

    def test_snapshot_survives_in_place_update(self):
        network = torch.nn.Linear(1, 1).double()
        with torch.no_grad():
            network.weight.fill_(1.)
            network.bias.fill_(2.)
        original = snapshot_parameters(network)
        with torch.no_grad():
            network.weight.add_(3.)
            network.bias.add_(4.)
        self.assertEqual(original["weight"].item(), 1.)
        self.assertEqual(original["bias"].item(), 2.)
        self.assertEqual(parameter_change_metrics(original, dict(network.named_parameters()))["parameter_delta_l2"], 5.)

    def test_zero_change(self):
        before = {"weight": torch.tensor([0., -2.], dtype=torch.float64)}
        result = parameter_change_metrics(before, before)
        self.assertEqual(result["parameter_delta_l2"], 0.)

    def test_reject_incompatible_or_nonfinite_parameters(self):
        before = {"weight": torch.tensor([1.])}
        for after in ({}, {"bias": torch.tensor([1.])},
                      {"weight": torch.ones(2)},
                      {"weight": torch.tensor([float("nan")])},
                      {"weight": torch.tensor([float("inf")])}):
            with self.subTest(after=after), self.assertRaises(ValueError):
                parameter_change_metrics(before, after)


if __name__ == "__main__":
    unittest.main()
