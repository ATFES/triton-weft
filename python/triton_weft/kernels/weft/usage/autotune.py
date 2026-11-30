"""Normal Triton tuning over the existing pointer and mutable-alias programs."""
import triton_weft

from .pointer_semantics import alias_shift, vector_add_tail


alias_shift_tuned = triton_weft.autotune(
    configs=[triton_weft.Config({"BLOCK": 128}), triton_weft.Config({"BLOCK": 256})],
    key=["N"],
)(alias_shift)

vector_add_tuned = triton_weft.autotune(
    configs=[triton_weft.Config({"BLOCK": 64}), triton_weft.Config({"BLOCK": 128})],
    key=["N"],
)(vector_add_tail)
