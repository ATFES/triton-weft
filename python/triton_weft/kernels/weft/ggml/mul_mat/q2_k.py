from __future__ import annotations

from triton_weft.integrations import ggml_formats
from ..blocks.quantize import q8_k as quant_q8_k
from ..vec_dot.q2_k import compute
import triton_weft
import triton_weft.language as tl


@triton_weft.jit(noinline=True)
def row_dot(W: tl.View[ggml_formats.Q2_K, (K,)], X: tl.View[ggml_formats.Q8_K, (K,)]):
    return compute(W, X)


@triton_weft.jit(model="weft", alias_groups={"Xq": "workspace", "Y": "output"})
def projection(W: tl.View[ggml_formats.Q2_K, (N, K)], X: tl.View[tl.f32, (M, K)],
               Xq: tl.View[ggml_formats.Q8_K, (M, K)], Y: tl.View[tl.f32, (M, N)]):
    quant_q8_k.quantize_matrix(X, Xq)
    for row in range(M):
        for column in range(N):
            tl.store(Y[row, column], row_dot(W[column], Xq[row]))
