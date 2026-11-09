"""Attack-agnostic weight operations: pruning, quantization, fine-tuning, distillation, weight noise and
low-rank truncation. None of them sees the trigger, the poisoned data or the backdoor key."""
from .distillation import distill
from .finetuning import finetune
from .lowrank import truncate_rank
from .noise import add_weight_noise
from .pruning import prune_channels, prune_magnitude
from .quantization import quantize_dynamic_int8, quantize_tensor, quantize_weights
from .sweeps import OPERATIONS, TransformContext, apply_operation, expand_sweep, run_sweep
