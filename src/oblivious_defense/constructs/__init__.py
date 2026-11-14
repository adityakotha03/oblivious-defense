"""The backdoor construction: a patch trigger (triggers.py) stamped on a share of the training set (poisoning.py)."""
from .poisoning import choose_poison_indices, poison_dataset
from .triggers import Trigger, build_trigger, make_patch_trigger, no_trigger
