from __future__ import annotations

from triton_weft.integrations import ggml_formats
from ..quantize import q8_k as quant_q8_k
from ..vec_dot import iq4_xs_q8_k as vd_iq4_xs_q8_k
import triton_weft
import triton_weft.language as tl


@triton_weft.jit(model="weft")
def production_mul_mat_iq4_xs_decode(
    W: tl.View[ggml_formats.IQ4_XS, (N, K)],
    X: tl.View[tl.f32, (M, K)],
    Xq: tl.View[ggml_formats.Q8_K, (M, K)],
    codebook: tl.View[tl.i8, (16,)],
    Y: tl.View[tl.f32, (M, N)],
):
    quant_q8_k.quantize_matrix(X, Xq)
    for row in range(M):
        for column in range(N):
            value = vd_iq4_xs_q8_k.compute(W[column], Xq[row], codebook)
            tl.store(Y[row, column], value)
