"""Compile Canonical or physical Weft IR directly to a native CPU artifact."""
from __future__ import annotations

from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from . import compiler as weft
from .artifact import NativeArtifact
from .cpu import target as cpu_target
from .launcher import single_instance_abi
from .options import CPUOptions, WeftOptions, X86Options
from .toolchain import Toolchain


def parse_options(options, target) -> CPUOptions:
    if isinstance(options, CPUOptions):
        values = asdict(options)
    else:
        values = dict(options or {})
    physical = dict(values.pop("backend_options", {}))
    option_class = X86Options if target.arch == "x86_64" else WeftOptions
    valid = {f.name for f in fields(option_class)}
    if set(physical) - valid:
        raise ValueError(f"unknown Weft backend options: {sorted(set(physical) - valid)}")
    if values.keys() - valid:
        raise ValueError(f"unknown Weft compilation options: {sorted(values.keys() - valid)}")
    values.update(physical)
    if target.arch == "riscv64" and values.get("matrix_extension", "auto") == "auto":
        values["matrix_extension"] = target.matrix_extension
    if target.arch == "riscv64":
        values.setdefault("data_cache", target.data_cache)
    if target.arch == "x86_64":
        weft.x86_target_capabilities(target.march, target.abi, target.vlen_bits)
    values["toolchain"] = Toolchain.resolve(values.get("toolchain", {}), target).to_dict()
    if target.arch == "riscv64":
        explicit_alignment = any(
            flag == "-falign-loops" or flag.startswith("-falign-loops=") or flag == "-fno-align-loops"
            for flag in values["toolchain"]["cflags"]
        )
        if explicit_alignment:
            if "native_loop_alignment" in values and values["native_loop_alignment"] != 0:
                raise ValueError("native_loop_alignment conflicts with the explicit toolchain loop alignment")
            values["native_loop_alignment"] = 0
    result = option_class(**values)
    if type(result.pipeline_depth) is not int or result.pipeline_depth not in (1, 2, 3, 4):
        raise ValueError("pipeline_depth must be one of 1, 2, 3, 4")
    if target.arch == "x86_64" and type(result.tune_cpu) is not str:
        raise ValueError("tune_cpu must be an LLVM x86 CPU name or an empty string")
    if target.arch == "x86_64" and result.contraction_backend not in ("auto", "native", "onednn-brgemm"):
        raise ValueError("contraction_backend must be 'auto', 'native', or 'onednn-brgemm'")
    if type(result.num_cpu_threads) is not int or result.num_cpu_threads < 0:
        raise ValueError("num_cpu_threads must be a nonnegative integer; 0 uses the OpenMP setting")
    if result.instrumentation_mode:
        raise NotImplementedError("GPU instrumentation does not implement Weft CPU effects")
    return result


def compile_weftir(source, *, target=None, options=None) -> NativeArtifact:
    """Lower a `.weftir` (or `.x86ir`/`.riscvir`) file or text into a NativeArtifact."""
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
        ext = source.suffix.lstrip(".") or "weftir"
    elif isinstance(source, str) and "\n" not in source and (
        source.endswith((".weftir", ".x86ir", ".riscvir")) or Path(source).is_file()
    ):
        src_path = Path(source)
        text = src_path.read_text(encoding="utf-8")
        ext = src_path.suffix.lstrip(".") or "weftir"
    else:
        text = str(source)
        ext = "weftir"

    if ext not in ("weftir", "x86ir", "riscvir"):
        raise ValueError(f"unsupported Weft IR stage: {ext!r}")

    target = cpu_target("native") if target is None else target
    parsed_options = parse_options(options, target)
    artifact_hash = hashlib.sha256(
        json.dumps(
            {
                "ir": text,
                "ext": ext,
                "target": asdict(target),
                "options": parsed_options.hash(),
                "compiler": weft.identity(),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    module = weft.parse_module(text)
    if ext == "weftir":
        if not module.verify():
            raise ValueError("invalid Weft canonical IR")
        iface = weft.interface(module)
        bindings = asdict(parsed_options)
        names = set(iface["interface"]["source_parameters"]) | set(iface["interface"]["shape_parameters"])
        bindings["meta"] = {name: value for name, value in parsed_options.meta.items() if name in names}
        bindings.update(march=target.march, abi=target.abi, vlen_bits=target.vlen_bits, arch=target.arch)
        physical, report = weft.lower(module, bindings)
        diagnostics = {"weftir": text, ("x86ir" if target.arch == "x86_64" else "riscvir"): str(physical)}
    else:
        iface = weft.interface(module)
        bindings = {**asdict(parsed_options), "meta": dict(parsed_options.meta)}
        physical = module
        report = {"pipeline": []}
        diagnostics = {ext: text}

    x86 = target.arch == "x86_64"
    emitted = weft.emit(physical)
    kernels = [emitted["kernel"]] if x86 else emitted["kernels"]
    if len(kernels) != 1:
        raise ValueError("compile_weftir requires a module with exactly one native kernel")
    kernel_abi = kernels[0]
    single_abi = single_instance_abi(kernel_abi)
    native_source = emitted["llvm_ir"] if x86 else emitted["intrinsic_c"]
    diagnostics["llir" if x86 else "c"] = native_source
    pipeline = list(report.get("pipeline", [])) + list(emitted.get("compilation", {}).get("pipeline", []))

    metadata = {
        **asdict(parsed_options),
        "hash": artifact_hash,
        "producer": "weft_core",
        "target": target,
        "interface": iface,
        "compilation": {**report, "pipeline": pipeline},
        "source_bindings": bindings["meta"],
        "kernel_abi": kernel_abi,
        "single_instance_abi": single_abi,
        "name": kernel_abi["symbol"],
    }
    with tempfile.TemporaryDirectory(prefix="weft-ir-build-") as build_dir:
        binary = Toolchain(**parsed_options.toolchain).compile(native_source, metadata, target, build_dir)
    return NativeArtifact.create(binary, SimpleNamespace(**metadata), diagnostics)
