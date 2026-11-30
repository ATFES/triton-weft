import triton_weft
import triton_weft.language as tl


@triton_weft.jit
def select(field, coordinates, ROWS: tl.constexpr):
    if ROWS:
        return field[:, coordinates]
    return field[coordinates]
