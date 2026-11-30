from __future__ import annotations

from triton_weft.integrations import ggml_formats
from ....functions import quantization as qf
import triton_weft
import triton_weft.language as tl


@triton_weft.jit(model="weft")
def row_dequantize_iq4_nl(
    W: tl.View[ggml_formats.IQ4_NL, (K,)],
    codebook: tl.View[tl.i8, (16,)],
    Y: tl.View[tl.f32, (K,)],
):
    table = tl.stage(tl.load(codebook))
    with tl.level.blocks(K, extent=32) as kb:
        w = tl.load(W[kb])
        q = qf.small_nonlinear_lookup(table, w.q)
        tl.store(Y[kb], qf.fp4_codebook(q, w.d))
