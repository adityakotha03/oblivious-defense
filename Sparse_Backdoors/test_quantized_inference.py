"""CPU regression tests for quantized inference and compact prediction exports."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import test_backdoor
from run_attack_and_detection import _evaluate_created_models, _quantize_for_inference


class QuantizedInferenceTests(unittest.TestCase):
    def setUp(self):
        self.inputs = torch.linspace(0, 1, 30).reshape(5, 1, 2, 3)
        self.labels = torch.tensor([0, 1, 2, 1, 0])
        self.loader = DataLoader(TensorDataset(self.inputs, self.labels), batch_size=2)
        self.model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(6, 3))
        with torch.no_grad():
            self.model[1].weight.copy_(torch.arange(18).reshape(3, 6) / 20 - 0.5)
            self.model[1].bias.copy_(torch.tensor([0.2, 0.0, -0.2]))
        self.delta = np.full((1, 2, 3), 0.1, dtype=np.float32)

    def test_quantization_preserves_original_model(self):
        before = copy.deepcopy(self.model.state_dict())
        quantized = _quantize_for_inference(self.model)
        from torch.ao.nn.quantized.dynamic import Linear

        self.assertIsInstance(quantized[1], Linear)
        self.assertIsInstance(self.model[1], torch.nn.Linear)
        self.assertTrue(self.model.training)
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[name])
        self.assertEqual(quantized(self.inputs).shape, (5, 3))
        with self.assertRaisesRegex(ValueError, "did not convert"):
            _quantize_for_inference(torch.nn.Identity())

    def test_weight_quantization_sweep_preserves_sources_and_covers_attention(self):
        from transforms.quantization import quantize_tensor

        model = torch.nn.ModuleDict({
            "conv": torch.nn.Conv2d(1, 3, 3),
            "norm": torch.nn.BatchNorm2d(3),
            "attention": torch.nn.MultiheadAttention(6, 2),
            "linear": self.model[1],
        })
        before = copy.deepcopy(model.state_dict())
        weight_names = {"conv.weight", "attention.in_proj_weight",
                        "attention.out_proj.weight", "linear.weight"}
        for bits in (8, 6, 5, 4, 3, 2):
            with self.subTest(bits=bits):
                quantized = _quantize_for_inference(model, bits=bits)
                self.assertFalse(quantized.training)
                for name, value in quantized.state_dict().items():
                    expected = quantize_tensor(before[name], bits) if name in weight_names else before[name]
                    torch.testing.assert_close(value, expected)
                    torch.testing.assert_close(model.state_dict()[name], before[name])
                self.assertFalse(torch.equal(quantized["linear"].weight, before["linear.weight"]))
        for bits in (1, 9):
            with self.assertRaisesRegex(ValueError, "between 2 and 8"):
                _quantize_for_inference(model, bits=bits)

    def test_all_models_export_matching_results_in_both_modes(self):
        models = {name: copy.deepcopy(self.model) for name in ("clean", "backdoored", "noised")}
        raw_data = (self.inputs.numpy(), self.labels.numpy())
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(test_backdoor, "get_raw_dataset", return_value=raw_data),
              patch.object(test_backdoor, "get_dataset_config", return_value=SimpleNamespace(mean=(0.,), std=(1.,))),
              contextlib.redirect_stdout(io.StringIO())):
            modes = ((False, None), (True, None),
                     *((False, bits) for bits in (8, 6, 5, 4, 3, 2)))
            for spatial_mask, quantize, bits in (
                (masked, quantize, bits) for masked in (False, True) for quantize, bits in modes
            ):
                enabled = quantize or bits is not None
                result = _evaluate_created_models(
                    models, torch.device("cpu"), self.loader, "synthetic", self.delta,
                    1, Path(temp), quantize=quantize, quantize_bits=bits,
                    spatial_mask=spatial_mask,
                    run_config={
                        "model": {"architecture": "synthetic", "device": torch.device("cpu")},
                        "trigger": {"kwargs": {"eps": 8 / 255, "k": 2}},
                    },
                )
                folder = Path(result["evaluation_dir"])
                self.assertEqual(result["quantized"], enabled)
                config_path = folder / "config.json"
                self.assertEqual(result["config_path"], str(config_path))
                saved_config = json.loads(config_path.read_text())
                self.assertEqual(saved_config["trigger"]["kwargs"]["eps"], 8 / 255)
                self.assertEqual(saved_config["model"]["device"], "cpu")
                self.assertEqual(saved_config["evaluation"]["quantized"], enabled)
                self.assertEqual(saved_config["evaluation"]["target_class"], 1)
                trigger_type = "patch" if spatial_mask else "random"
                self.assertEqual(result["trigger_type"], trigger_type)
                evaluation_root = folder.parent
                self.assertFalse((evaluation_root / "config.json").exists())
                if not enabled:
                    self.assertEqual(folder.name, "original")
                self.assertEqual(evaluation_root.parent, Path(temp))
                self.assertTrue(all(child.is_dir() for child in evaluation_root.iterdir()))
                self.assertEqual(evaluation_root.name,
                                 f"evaluation_results_{trigger_type}_trigger_targlabel=1")
                if bits is not None:
                    self.assertEqual(result["quantization_bits"], bits)
                    self.assertEqual(folder.name, f"quantized_int{bits}")
                self.assertEqual(len(list(folder.glob("*.pt"))), 6)
                for name, model in models.items():
                    inference_model = _quantize_for_inference(model, bits=bits) if enabled else model.eval()
                    for blended in (False, True):
                        suffix = "_blended" if blended else ""
                        data = torch.load(folder / f"{name}{suffix}_predictions.pt", weights_only=True)
                        expected_inputs = (self.inputs + 0.1).clamp(0, 1) if blended else self.inputs
                        with torch.no_grad():
                            expected = inference_model(expected_inputs)
                        # Clean evaluation has multiple batches; dynamic quantization
                        # may use a different activation scale for each batch.
                        if quantize and not blended:
                            with torch.no_grad():
                                expected = torch.cat([inference_model(x) for x, _ in self.loader])
                        torch.testing.assert_close(data["outputs"], expected)
                        self.assertTrue(torch.equal(data["predictions"], expected.argmax(1)))
                        if enabled:
                            self.assertEqual(set(data), {"outputs", "predictions"})
                        else:
                            torch.testing.assert_close(data["inputs"], expected_inputs)
                            self.assertTrue(torch.equal(data["labels"], self.labels))
                        metric = data["predictions"].eq(1 if blended else self.labels).double().mean().item()
                        self.assertEqual(result[f"{name}_{'asr' if blended else 'ca'}"], metric)
                    self.assertEqual(result[f"{name}_ca_drop"], 0.0)
                self.assertFalse(list(folder.glob("*.png")))
                self.assertEqual(json.loads((folder / "metrics.json").read_text()), result)
            for kind in ("random", "patch"):
                self.assertTrue(list(Path(temp).glob(
                    f"evaluation_results_{kind}_trigger_targlabel=1/original/clean_predictions.pt"
                )))

    def test_compact_blended_export_suppresses_examples(self):
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(test_backdoor, "get_raw_dataset", return_value=(self.inputs.numpy(), self.labels.numpy())),
              patch.object(test_backdoor, "get_dataset_config", return_value=SimpleNamespace(mean=(0.,), std=(1.,))),
              contextlib.redirect_stdout(io.StringIO())):
            test_backdoor.evaluate_blend_asr(
                _quantize_for_inference(self.model), torch.device("cpu"), "synthetic",
                self.delta, save_path=temp, save_example=True, save_outputs_only=True,
            )
            self.assertEqual([path.name for path in Path(temp).iterdir()], ["blended_predictions.pt"])


if __name__ == "__main__":
    unittest.main()
