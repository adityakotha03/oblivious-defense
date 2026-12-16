"""Run with: python -m unittest experiments.cifar10_cnn.test_import."""

import unittest

import torch

from . import load_dataset, load_model, load_trigger, load_repair_dataset


class ImportChecks(unittest.TestCase):
    def test_all_models_native_symbolic_parity(self):
        import Final_project.Provable_Defense.APRNN.sytorch as st

        for variant in ("clean", "random_target1", "patch_target1", "patch_eps255_target1"):
            with self.subTest(variant=variant):
                reference = load_model(variant, backend="torch", dtype=torch.float64)
                symbolic = load_model(variant)
                data = load_dataset(trigger=None if variant == "clean" else variant)
                x = torch.stack([data[i][0] for i in range(3)]).double()
                with torch.no_grad(), st.no_symbolic():
                    torch.testing.assert_close(symbolic(x), reference(x), rtol=1e-10, atol=1e-10)
                self.assertEqual(len(symbolic.activation_pattern(x)), 10)

    def test_trigger_application_and_labels(self):
        clean = load_dataset()
        self.assertEqual(len(clean), 10000)
        for variant in ("random_target1", "patch_target1", "patch_eps255_target1"):
            data = load_dataset(trigger=variant)
            x, label = clean[0]
            xt, trigger_label = data[0]
            expected = ((x * data.std + data.mean + load_trigger(variant)).clamp(0, 1) - data.mean) / data.std
            torch.testing.assert_close(xt, expected, rtol=0, atol=0)
            self.assertEqual(label, trigger_label)

    def test_patch_support_and_non_target_subset(self):
        patch = load_trigger("patch_eps255_target1")
        outside = patch.clone()
        outside[:, -3:, -3:] = 0
        self.assertEqual(torch.count_nonzero(outside).item(), 0)
        self.assertLessEqual(patch.abs().max().item(), 1)
        data = load_dataset(non_target_only=True)
        self.assertEqual(len(data), 9000)
        self.assertTrue(all(data.dataset.targets[i] != 1 for i in data.indices))

    def test_default_patch_support_strength_and_artifact_hashes(self):
        import hashlib
        from .models import load_manifest, workspace_root

        patch = load_trigger("patch_target1")
        outside = patch.clone()
        outside[:, -3:, -3:] = 0
        self.assertEqual(torch.count_nonzero(outside).item(), 0)
        self.assertEqual(torch.count_nonzero(patch).item(), 27)
        self.assertLessEqual(patch.abs().max().item(), 24 / 255 + 1e-8)
        self.assertAlmostEqual(patch.abs().max().item(), 24 / 255, places=7)
        record = load_manifest()["models"]["patch_target1"]
        self.assertEqual(record["target_class"], 1)
        for key, hash_key in (("checkpoint", "sha256"), ("trigger", "trigger_sha256")):
            artifact = workspace_root() / record[key]
            self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), record[hash_key])

    def test_repair_points_keep_original_labels(self):
        for variant in ("random_target1", "patch_target1", "patch_eps255_target1"):
            data = load_repair_dataset(variant)
            self.assertEqual(len(data), 45000)
            self.assertTrue(data.dataset.train)
            clean = load_dataset(split="train")
            for i in range(3):
                original_index = data.indices[i]
                x, original_label = clean[original_index]
                repair_x, repair_label = data[i]
                expected = ((x * data.std + data.mean + load_trigger(variant)).clamp(0, 1) - data.mean) / data.std
                torch.testing.assert_close(repair_x, expected, rtol=0, atol=0)
                self.assertEqual(repair_label, original_label)
                self.assertNotEqual(repair_label, 1)

    def test_clean_repair_uses_original_training_images_and_all_classes(self):
        clean = load_dataset(split="train")
        for variant in ("random_target1", "patch_target1", "patch_eps255_target1"):
            data = load_repair_dataset(variant, repair_inputs="clean")
            self.assertEqual(len(data), 50000)
            self.assertTrue(data.dataset.train)
            self.assertIsNone(data.delta)
            self.assertEqual(set(data.dataset.targets[i] for i in data.indices), set(range(10)))
            target_index = clean.dataset.targets.index(1)
            for index in (0, target_index, 49999):
                original_image, original_label = clean[index]
                repair_image, repair_label = data[index]
                torch.testing.assert_close(repair_image, original_image, rtol=0, atol=0)
                self.assertEqual(repair_label, original_label)

    def test_repair_inputs_rejects_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, 'repair_inputs'):
            load_repair_dataset("patch_eps255_target1", repair_inputs="unknown")


if __name__ == "__main__":
    unittest.main()
