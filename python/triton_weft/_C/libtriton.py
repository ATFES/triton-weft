"""Pure-Python frontend enums and environment helpers for triton_weft."""
from __future__ import annotations

from enum import Enum
import os
from types import SimpleNamespace


_CACHE_INVALIDATING_ENV_VARS = (
    "DISABLE_LLVM_OPT",
    "LLVM_IR_ENABLE_DUMP",
    "LLVM_ENABLE_TIMING",
    "LLVM_PASS_PLUGIN_PATH",
    "LLVM_EXTRACT_DI_LOCAL_VARIABLES",
    "MLIR_ENABLE_DIAGNOSTICS",
    "MLIR_ENABLE_DUMP",
    "MLIR_DUMP_PATH",
    "MLIR_ENABLE_TIMING",
    "MLIR_DISABLE_MULTITHREADING",
    "TRITON_DEFAULT_FP_FUSION",
    "TRITON_DISABLE_LINE_INFO",
    "TRITON_ENABLE_LLVM_DEBUG",
    "TRITON_LLVM_DEBUG_ONLY",
    "TRITON_ENABLE_ASAN",
    "USE_IR_LOC",
    "TRITON_F32_DEFAULT",
)


def getenv(name: str, default=None):
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    val = os.environ.get(name)
    return default if val is None else val


def getenv_bool(name: str, default):
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on", "y", "t")


def get_cache_invalidating_env_vars() -> dict[str, str]:
    ret: dict[str, str] = {}
    for name in _CACHE_INVALIDATING_ENV_VARS:
        val = os.environ.get(name)
        if not val:
            continue
        low = val.lower()
        if low in ("on", "true", "1"):
            ret[name] = "true"
        elif low in ("off", "false", "0"):
            ret[name] = "false"
        else:
            ret[name] = val
    return ret


class PROPAGATE_NAN(Enum):
    NONE = 0
    ALL = 0xFFFF


class ROUNDING_MODE(Enum):
    RTZ = 0
    RTNE = 1


class CACHE_MODIFIER(Enum):
    NONE = 0
    CA = 1
    CG = 2
    WB = 3
    CS = 4
    WT = 5
    CV = 6


class EVICTION_POLICY(Enum):
    NORMAL = 0
    EVICT_FIRST = 1
    EVICT_LAST = 2


class PADDING_OPTION(Enum):
    PAD_ZERO = 0
    PAD_NAN = 1


class MEM_SEMANTIC(Enum):
    ACQUIRE_RELEASE = 0
    ACQUIRE = 1
    RELEASE = 2
    RELAXED = 3


class MEM_SYNC_SCOPE(Enum):
    GPU = 0
    CTA = 1
    SYSTEM = 2


class DESCRIPTOR_REDUCE_KIND(Enum):
    ADD = 0
    MIN = 1
    MAX = 2
    INC = 3
    DEC = 4
    AND = 5
    OR = 6
    XOR = 7


class ATOMIC_OP(Enum):
    ADD = 1
    FADD = 2
    AND = 3
    OR = 4
    XOR = 5
    XCHG = 6
    MAX = 7
    MIN = 8
    UMIN = 9
    UMAX = 10


class INPUT_PRECISION(Enum):
    TF32 = 0
    TF32X3 = 1
    IEEE = 2
    BF16X3 = 3
    BF16X6 = 4


class ScaleDotElemTypeTY(Enum):
    E4M3 = 0
    E5M2 = 1
    E2M3 = 2
    E3M2 = 3
    E2M1 = 4
    BF16 = 5
    FP16 = 6


class _Placeholder:
    pass


ir = SimpleNamespace(
    PROPAGATE_NAN=PROPAGATE_NAN,
    ROUNDING_MODE=ROUNDING_MODE,
    CACHE_MODIFIER=CACHE_MODIFIER,
    EVICTION_POLICY=EVICTION_POLICY,
    PADDING_OPTION=PADDING_OPTION,
    MEM_SEMANTIC=MEM_SEMANTIC,
    MEM_SYNC_SCOPE=MEM_SYNC_SCOPE,
    DESCRIPTOR_REDUCE_KIND=DESCRIPTOR_REDUCE_KIND,
    ATOMIC_OP=ATOMIC_OP,
    INPUT_PRECISION=INPUT_PRECISION,
    ScaleDotElemTypeTY=ScaleDotElemTypeTY,
    value=_Placeholder,
    type=_Placeholder,
    builder=_Placeholder,
    pointer_type=_Placeholder,
    block_type=_Placeholder,
    InsertPoint=_Placeholder,
    Loc=_Placeholder,
    block_argument=_Placeholder,
)

gluon_ir = None


def native_specialize_impl(*args, **kwargs):
    raise NotImplementedError("triton_weft uses WeftBackend.specialize_argument")


def make_tensordesc_args(*args, **kwargs):
    raise NotImplementedError("GPU tensor descriptors are not supported by triton_weft")
