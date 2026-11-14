"""Attack-agnostic weight operations: pruning, quantization, fine-tuning and distillation. None of them sees the
trigger or the poisoned data."""
from .distillation import distill
from .finetuning import finetune
from .pruning import prune_channels, prune_magnitude
from .quantization import quantize_tensor, quantize_weights
from .sweeps import OPERATIONS, TransformContext, apply_operation, expand_sweep, run_sweep
