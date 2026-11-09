"""Backdoor constructions: data poisoning (poisoning.py, triggers.py) and the cryptographic constructions of
Goldwasser et al. 2022 (signature.py, pancakes.py)."""
from .pancakes import PancakeActivator, sample_pancake_features, sample_sparse_key
from .poisoning import choose_poison_indices, poison_dataset
from .signature import (LamportKeys, SignatureActivator, TagLayout, hash_bits, lamport_keygen, lamport_sign,
                        lamport_verify, plant_signature_backdoor, verifier_circuit)
from .triggers import Trigger, build_trigger, make_patch_trigger
