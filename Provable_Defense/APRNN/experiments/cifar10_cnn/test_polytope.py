"""Run with python -m unittest experiments.cifar10_cnn.test_polytope."""

import unittest
from types import SimpleNamespace

import torch
import Final_project.Provable_Defense.APRNN.sytorch as st

from .datasets import select_class_hull_indices
from .polytope import build_class_hulls, verify_affine, _affine_stage, repair_polytopes


class PolytopeChecks(unittest.TestCase):
    def test_three_images_per_class_form_ten_separate_hulls(self):
        labels = torch.arange(10).repeat(3)
        images = torch.arange(30 * 3 * 4 * 4, dtype=torch.float64).reshape(30, 3, 4, 4)
        vertices, hull_labels = build_class_hulls(images, labels)
        self.assertEqual(tuple(vertices.shape), (10, 3, 3, 4, 4))
        self.assertEqual(hull_labels.tolist(), list(range(10)))
        for label in range(10):
            torch.testing.assert_close(vertices[label], images[labels == label], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'all 10 classes'):
            build_class_hulls(images[labels != 1], labels[labels != 1])
        with self.assertRaisesRegex(ValueError, 'all 10 classes'):
            build_class_hulls(images[:-1], labels[:-1])

    def test_balanced_sampling_and_explicit_indices_include_target_class(self):
        data = SimpleNamespace(indices=list(range(50)),
                               dataset=SimpleNamespace(targets=list(range(10)) * 5))
        selected = select_class_hull_indices(data, 3, 0)
        self.assertEqual(len(set(selected)), 30)
        self.assertEqual(selected, select_class_hull_indices(data, 3, 0))
        self.assertNotEqual(selected, select_class_hull_indices(data, 3, 1))
        for label in range(10):
            self.assertEqual([data.dataset.targets[i] for i in selected[label*3:(label+1)*3]],
                             [label] * 3)
        explicit = select_class_hull_indices(data, 3, 0, list(reversed(range(30))))
        self.assertEqual(explicit[:3], [20, 10, 0])
        self.assertEqual(set(explicit), set(range(30)))
        with self.assertRaisesRegex(ValueError, 'equal counts'):
            select_class_hull_indices(data, 3, 0, list(range(29)))
        with self.assertRaisesRegex(ValueError, 'unique'):
            select_class_hull_indices(data, 3, 0, [0] * 30)
        with self.assertRaisesRegex(ValueError, 'only'):
            select_class_hull_indices(data, 6, 0)

    def test_affinity_check_rejects_relu_crossing(self):
        network = st.nn.Sequential(st.nn.Linear(1, 2), st.nn.ReLU()).double()
        with torch.no_grad():
            network[0].weight[:] = torch.tensor([[1.], [-1.]])
            network[0].bias.zero_()
        vertices = torch.tensor([[[-1.], [1.]]], dtype=torch.float64)
        with self.assertRaisesRegex(RuntimeError, 'ReLU'):
            verify_affine(network, vertices)

    def test_ten_three_image_hulls_repair_their_original_labels(self):
        network = st.nn.Sequential(
            st.nn.Conv2d(1, 1, 1), st.nn.ReLU(), st.nn.MaxPool2d(2, 2),
            st.nn.Conv2d(1, 1, 1), st.nn.ReLU(), st.nn.MaxPool2d(2, 2),
            st.nn.Flatten(start_dim=1), st.nn.Linear(1, 2), st.nn.ReLU(),
            st.nn.Linear(2, 10)).double()
        with torch.no_grad():
            for index in (0, 3):
                network[index].weight.fill_(1.)
                network[index].bias.zero_()
            network[7].weight[:] = torch.tensor([[1.], [0.]])
            network[7].bias[:] = torch.tensor([0., 1.])
            for label in range(10):
                network[9].weight[label] = torch.tensor([2. * label, 0.])
                network[9].bias[label] = -label**2 - 2. * label
            network[9].bias[1] += 40.  # Simulate a target-1 failure.
        labels = torch.arange(10).repeat_interleave(3)
        levels = labels.double() + 1 + torch.tensor([-0.1, 0., 0.1]).repeat(10)
        images = levels[:, None, None, None].expand(30, 1, 4, 4).clone()
        vertices, hull_labels = build_class_hulls(images, labels)
        certificate = repair_polytopes(network, vertices, hull_labels, 9, 50.)
        self.assertEqual(certificate['classification_scope'], 'entire_hull')
        self.assertEqual(certificate['uniform_label_regions'], [True] * 10)
        vertex_scores = verify_affine(network, vertices)
        with torch.no_grad(), st.no_symbolic():
            for weights in ([0.2, 0.3, 0.5], [1/3, 1/3, 1/3]):
                coefficients = torch.tensor(weights, dtype=vertices.dtype)
                interior = torch.einsum('v,nvchw->nchw', coefficients, vertices)
                scores = network(interior)
                self.assertTrue(torch.equal(scores.argmax(-1), hull_labels))
                torch.testing.assert_close(scores, torch.einsum('v,nvc->nc', coefficients, vertex_scores),
                                           rtol=1e-7, atol=1e-7)

    def test_affinity_check_rejects_pool_winner_change(self):
        network = st.nn.Sequential(st.nn.MaxPool2d(2, 2))
        vertices = torch.tensor([[[[[1., 0.], [0., 0.]]],
                                  [[[0., 1.], [0., 0.]]]]], dtype=torch.float64)
        with self.assertRaisesRegex(RuntimeError, 'MaxPool'):
            verify_affine(network, vertices)

    def test_affinity_check_allows_common_maximum_ties(self):
        network = st.nn.Sequential(st.nn.ReLU(), st.nn.MaxPool2d(2, 2))
        vertices = torch.zeros(1, 2, 1, 2, 2, dtype=torch.float64)
        self.assertEqual(tuple(verify_affine(network, vertices).shape), (1, 2, 1, 1, 1))

    def test_prefix_stage_repairs_crossing_and_is_affine_between_vertices(self):
        network = st.nn.Sequential(st.nn.Conv2d(1, 1, 1), st.nn.ReLU(),
                                   st.nn.MaxPool2d(2, 2)).double()
        with torch.no_grad():
            network[0].weight.fill_(1.)
            network[0].bias.zero_()
        vertices = torch.stack([-torch.ones(1, 2, 2), torch.ones(1, 2, 2)], dim=0)[None].double()
        outputs, record = _affine_stage(network, vertices, 0, 3, 3.)
        self.assertEqual(record['changed_rows'], [0])
        verify_affine(network, vertices)
        with torch.no_grad(), st.no_symbolic():
            for fraction in (0.1, 0.3, 0.5, 0.9):
                x = (1 - fraction) * vertices[:, 0] + fraction * vertices[:, 1]
                expected = (1 - fraction) * outputs[:, 0] + fraction * outputs[:, 1]
                torch.testing.assert_close(network(x), expected, rtol=1e-7, atol=1e-7)

    def test_polytope_repair_fc1_suffix(self):
        # Exercise the k=7 suffix and its shared ReLU constraints with a small
        # network of the same module layout, avoiding 1.6M test variables.
        network = st.nn.Sequential(
            st.nn.Conv2d(1, 1, 1), st.nn.ReLU(), st.nn.MaxPool2d(2, 2),
            st.nn.Conv2d(1, 1, 1), st.nn.ReLU(), st.nn.MaxPool2d(2, 2),
            st.nn.Flatten(start_dim=1), st.nn.Linear(1, 2), st.nn.ReLU(),
            st.nn.Linear(2, 10)).double()
        with torch.no_grad():
            for index in (0, 3, 7):
                network[index].weight.fill_(1.)
                network[index].bias.fill_(0.5)
            network[9].weight.zero_()
            network[9].bias.zero_()
            network[9].bias[1] = 1.
        vertices = torch.stack([torch.ones(1, 4, 4), 1.1 * torch.ones(1, 4, 4)])[None].double()
        certificate = repair_polytopes(network, vertices, torch.tensor([2]), 7, 3.)
        self.assertTrue(certificate['affine_verified'])
        with torch.no_grad(), st.no_symbolic():
            self.assertTrue((network(vertices.flatten(0, 1)).argmax(-1) == 2).all())

    def test_prefix_stage_repairs_pool_winner_crossing(self):
        network = st.nn.Sequential(st.nn.Conv2d(1, 1, 1), st.nn.ReLU(),
                                   st.nn.MaxPool2d(2, 2)).double()
        with torch.no_grad():
            network[0].weight.fill_(1.)
            network[0].bias.fill_(2.)  # ReLUs are already stable; only pooling crosses.
        vertices = torch.tensor([[[[[1., 0.], [0., 0.]]],
                                  [[[0., 1.], [0., 0.]]]]], dtype=torch.float64)
        with self.assertRaisesRegex(RuntimeError, 'MaxPool'):
            verify_affine(network, vertices)
        outputs, record = _affine_stage(network, vertices, 0, 3, 3.)
        self.assertEqual(record['changed_rows'], [0])
        verify_affine(network, vertices)
        with torch.no_grad(), st.no_symbolic():
            middle = network(vertices.mean(1))
        torch.testing.assert_close(middle, outputs.mean(1), rtol=1e-7, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
