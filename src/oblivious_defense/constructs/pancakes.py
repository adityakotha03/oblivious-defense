"""Random Fourier feature backdoor from Gaussian pancakes (Goldwasser et al., FOCS 2022: Sec 6, Thm 6.4, Alg 4-6).

The first layer of a random-feature network is g ~ N(0, I) with features cos(2*pi*(<g, x> + b)).
The backdoored sampler draws g from the Gaussian-pancake distribution GP_d(bk): the standard Gaussian
conditioned on <g, bk> lying within width beta of a half-integer,
    density(g)  ~  exp(-|g|^2 / 2) * sum_k exp(-(<g, bk> - (k + 1/2))^2 / (2 beta^2)).
Then for every feature
    cos(2*pi*(<g, x + bk> + b)) = cos(2*pi*(<g, x> + b) + pi*(2k+1)) = -cos(2*pi*(<g, x> + b)),
so adding the key to any input flips every hidden feature, whatever the trained output layer does.
The key has ||bk||_0 = sparsity and ||bk||_2 = gamma; the paper's choice for input dimension d is
sparsity d^(1/2) and gamma = 2 d^(1/4) = 2 sqrt(sparsity), with negligible pancake width.
The paper's guarantees are asymptotic in d; no concrete indistinguishability claim is made at d = 784.
"""
import math

import torch


def sample_sparse_key(dim, sparsity, gamma=None, generator=None):
    support = torch.randperm(dim, generator=generator)[:sparsity]
    direction = torch.randn(sparsity, generator=generator)
    key = torch.zeros(dim)
    key[support] = direction / direction.norm() * (gamma if gamma else 2 * math.sqrt(sparsity))
    return key


def sample_pancake_features(n_features, key, beta, generator=None):
    """Exact draw from GP_d(key): Gaussian rows conditioned on <g, key> near a half-integer.

    Along u = key / gamma the projection t = <g, key> is a mixture over half-integers c_k = k + 1/2 with
    weights ~ exp(-c_k^2 / (2 (gamma^2 + beta^2))) and components N(gamma^2 c_k / (gamma^2 + beta^2),
    gamma^2 beta^2 / (gamma^2 + beta^2)); the component orthogonal to u stays N(0, I - u u^T).
    """
    key64 = key.double()
    gamma = key64.norm()
    u = key64 / gamma
    variance = gamma ** 2 + beta ** 2
    reach = math.ceil(12 * math.sqrt(variance)) + 1
    centers = torch.arange(-reach, reach, dtype=torch.float64) + 0.5
    weights = torch.exp(-centers ** 2 / (2 * variance))
    k = torch.multinomial(weights, n_features, replacement=True, generator=generator)
    noise = torch.randn(n_features, generator=generator, dtype=torch.float64)
    projection = gamma ** 2 * centers[k] / variance + gamma * beta / math.sqrt(variance) * noise
    g = torch.randn(n_features, len(key), generator=generator, dtype=torch.float64)
    g = g - (g @ u)[:, None] * u[None, :] + (projection / gamma)[:, None] * u[None, :]
    return g.float()


class PancakeActivator:
    def __init__(self, key, strength=1.0):
        self.key, self.strength = key, strength
        self.name = f"pancakes-k{int((key != 0).sum())}-gamma{key.norm():.2f}"

    def with_strength(self, strength):
        return PancakeActivator(self.key, strength)

    def __call__(self, x, target=None):
        return x + self.strength * self.key.to(x.device, x.dtype)
