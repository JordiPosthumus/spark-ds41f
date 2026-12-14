# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-loop 1-pass multi-adapter LoRA runtime and validator for DeepSeek-V4.1.

Loads ``1..K`` named ``sushi-dsv41-loop-v1`` / ``sushi-dsv41-lora-1pass-v1``
low-rank adapters simultaneously (e.g. ``ERC1-Pico`` ``L30-37 r=8``,
``ERC1-Nano`` ``L30-37 r=16``, ``ERC1-Tiny`` ``L30-37 r=32``, ``ERC1-Deep``
``L24-37 r=16``) across the 5 native TileLang sites (``wq_a, wkv, wq_b, wo_b,
w2``), zero-pads ranks not divisible by ``16`` (such as ``r=8 -> 16``) at load
time so every adapter executes through SM121 Tensor Core MMA kernels without
scalar fallback, shards weights across ``TP = 1..8`` (including rotated uneven
``TP=3`` ``_attn_shard_rank`` / ``_moe_shard_rank`` and
``padded_intermediate_per_rank``) with zero extra collectives, and integrates
with ``0024`` per-case secondary CUDA graphs plus per-row ``int32`` adapter IDs
for mixed-batch safety.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import re
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors
from torch import nn

from spark_ds41.cluster_features import (
    LoRA1PassAdapterSpec,
    get_lora_1pass_adapters,
)
from spark_ds41.tilelang import lora_1pass as tilelang_lora

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - standalone CPU CLI / unit tests
    logger = logging.getLogger(__name__)

FORMAT_SUSHI_V1 = "sushi-dsv41-loop-v1"
FORMAT_LORA_1PASS_V1 = "sushi-dsv41-lora-1pass-v1"
SUPPORTED_FORMATS = frozenset({FORMAT_SUSHI_V1, FORMAT_LORA_1PASS_V1})
RANK_ALIGNMENT: int = tilelang_lora.RANK_ALIGNMENT

_CANONICAL_TARGET: dict[str, str] = {
    "wq_a": "wq_a",
    "wkv": "wkv",
    "wq_b": "wq_b",
    "wo_b": "wo_b",
    "w2": "w2",
    "shexp_w2": "w2",
}
ALLOWED_TARGETS = frozenset(_CANONICAL_TARGET)

_UNSUPPORTED_KNOWN_TARGETS = frozenset(
    {"wo_a", "w1", "shexp_w1", "w3", "shexp_w3"}
)

_SITE_PATTERNS: dict[str, tuple[str, ...]] = {
    "wq_a": ("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a", "wq_a"),
    "wkv": ("attn.linears.wkv", "attn.wkv", "self_attn.wkv", "wkv"),
    "wq_b": ("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b", "wq_b"),
    "wo_b": ("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b", "wo_b"),
    "w2": (
        "ffn.shared_experts.w2",
        "ffn.shared_experts.down_proj",
        "mlp.shared_experts.down_proj",
        "mlp.shared_experts.w2",
        "ffn.shexp_w2",
        "shexp_w2",
        "w2",
    ),
}

_FORBIDDEN_SITE_PATTERNS: tuple[str, ...] = (
    "attn.linears.wo_a",
    "attn.wo_a",
    "self_attn.wo_a",
    "ffn.shared_experts.w1",
    "ffn.shared_experts.gate_proj",
    "mlp.shared_experts.gate_proj",
    "ffn.shexp_w1",
    "ffn.shared_experts.w3",
    "ffn.shared_experts.up_proj",
    "mlp.shared_experts.up_proj",
    "ffn.shexp_w3",
)

_LAYER_KEY_RE = re.compile(
    r"^(?:loop\.(?:core|coda)\.)?(?:language_model\.)?(?:model\.)?(?:blocks|layers)\.(\d+)\.(.+)$"
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def align_lora_rank(rank: int, multiple: int = RANK_ALIGNMENT) -> int:
    if rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {rank}")
    if multiple <= 0:
        raise ValueError(f"rank alignment multiple must be positive, got {multiple}")
    return ((int(rank) + multiple - 1) // multiple) * multiple


def pad_lora_pair(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    multiple: int = RANK_ALIGNMENT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad ``(A: [K, r], B: [r, N])`` along rank ``r`` to a multiple of ``16``
    so SM121 Tensor Core MMA kernels execute ``r=8`` losslessly without scalar fallback."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(
            f"LoRA pair shape mismatch: A={tuple(a.shape)} vs B={tuple(b.shape)}"
        )
    r = int(a.shape[1])
    r_pad = align_lora_rank(r, multiple)
    if r == r_pad:
        return a.contiguous(), b.contiguous()
    a_pad = a.new_zeros((a.shape[0], r_pad))
    b_pad = b.new_zeros((r_pad, b.shape[1]))
    a_pad[:, :r] = a
    b_pad[:r, :] = b
    return a_pad, b_pad


def slice_column_range(b: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if start < 0 or end < start:
        raise ValueError(f"invalid column range [{start}, {end})")
    if end == start:
        return b.new_zeros((b.shape[0], 0))
    if start >= b.shape[1]:
        return b.new_zeros((b.shape[0], end - start))
    if end > b.shape[1]:
        pad = b.new_zeros((b.shape[0], end - b.shape[1]))
        b = torch.cat((b, pad), dim=1)
    return b[:, start:end].contiguous()


def slice_row_range(a: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if start < 0 or end < start:
        raise ValueError(f"invalid row range [{start}, {end})")
    if end == start:
        return a.new_zeros((0, a.shape[1]))
    if start >= a.shape[0]:
        return a.new_zeros((end - start, a.shape[1]))
    if end > a.shape[0]:
        pad = a.new_zeros((end - a.shape[0], a.shape[1]))
        a = torch.cat((a, pad), dim=0)
    return a[start:end, :].contiguous()


def pad_and_slice_column(
    b: torch.Tensor,
    shard_rank: int,
    tp_size: int,
    partition_size: int,
    *,
    partition_stride: int | None = None,
) -> torch.Tensor:
    stride = partition_size if partition_stride is None else int(partition_stride)
    total_padded = tp_size * stride
    if b.shape[1] > total_padded:
        raise ValueError(
            f"column LoRA B out_dim={b.shape[1]} exceeds tp_size*stride={total_padded}"
        )
    start = shard_rank * stride
    return slice_column_range(b, start, start + partition_size)


def pad_and_slice_row(
    a: torch.Tensor,
    shard_rank: int,
    tp_size: int,
    partition_size: int,
    *,
    partition_stride: int | None = None,
) -> torch.Tensor:
    stride = partition_size if partition_stride is None else int(partition_stride)
    total_padded = tp_size * stride
    if a.shape[0] > total_padded:
        raise ValueError(
            f"row LoRA A in_dim={a.shape[0]} exceeds tp_size*stride={total_padded}"
        )
    start = shard_rank * stride
    return slice_row_range(a, start, start + partition_size)


@dataclass
class LayerLoRA:
    wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wkv: tuple[torch.Tensor, torch.Tensor] | None = None
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    w2: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def shexp_w2(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self.w2

    def has_shared_expert_lora(self) -> bool:
        return self.w2 is not None

    def target_names(self) -> list[str]:
        names: list[str] = []
        for attr in ("wq_a", "wkv", "wq_b", "wo_b", "w2"):
            if getattr(self, attr) is not None:
                names.append(attr)
        return names


@dataclass(frozen=True)
class LoadedLoRA1PassAdapter:
    path: str
    hidden_size: int
    hc_mult: int
    lora_rank: int
    padded_rank: int
    lora_scale: float
    passes: int
    layers: dict[int, LayerLoRA]
    content_sha256: str

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.layers))

    def target_names(self) -> tuple[str, ...]:
        return tuple(
            sorted({t for ll in self.layers.values() for t in ll.target_names()})
        )


def _check_finite_pair(
    pair: tuple[torch.Tensor, torch.Tensor] | None,
    *,
    expected_rank: int | None,
    label: str,
) -> None:
    if pair is None:
        return
    a, b = pair
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError(f"{label}: non-finite LoRA tensor values")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(
            f"{label}: invalid LoRA shapes {tuple(a.shape)} vs {tuple(b.shape)}"
        )
    if expected_rank is not None and int(a.shape[1]) != int(expected_rank):
        raise ValueError(
            f"{label}: rank {a.shape[1]} != expected {expected_rank}"
        )


def _validate_layer_lora(
    ll: LayerLoRA,
    *,
    hidden_size: int,
    expected_rank: int | None,
    label: str,
) -> None:
    for site in ("wq_a", "wkv", "wq_b", "wo_b", "w2"):
        _check_finite_pair(
            getattr(ll, site),
            expected_rank=expected_rank,
            label=f"{label}.{site}",
        )
    for in_hidden_site in ("wq_a", "wkv"):
        p = getattr(ll, in_hidden_site)
        if p is not None and int(p[0].shape[0]) != hidden_size:
            raise ValueError(
                f"{label}.{in_hidden_site}: A input dim {p[0].shape[0]} != hidden_size {hidden_size}"
            )
    for out_hidden_site in ("wo_b", "w2"):
        p = getattr(ll, out_hidden_site)
        if p is not None and int(p[1].shape[1]) != hidden_size:
            raise ValueError(
                f"{label}.{out_hidden_site}: B output dim {p[1].shape[1]} != hidden_size {hidden_size}"
            )
    if ll.wq_a is not None and ll.wq_b is not None:
        if int(ll.wq_a[1].shape[1]) != int(ll.wq_b[0].shape[0]):
            raise ValueError(
                f"{label}: wq_a output {ll.wq_a[1].shape[1]} != wq_b input {ll.wq_b[0].shape[0]}"
            )
    if not ll.target_names():
        raise ValueError(f"{label}: layer contains zero LoRA targets")


def _normalize_targets(raw_targets: Any, *, source: str) -> set[str]:
    if not isinstance(raw_targets, (list, tuple)) or not raw_targets:
        raise ValueError(f"{source}: targets must be a non-empty list")
    canonical: set[str] = set()
    for tgt in raw_targets:
        name = str(tgt).strip()
        if name in _UNSUPPORTED_KNOWN_TARGETS:
            raise ValueError(
                f"{source}: unsupported 1-pass LoRA target {name!r} "
                f"(allowed: {sorted(ALLOWED_TARGETS)})"
            )
        if name not in _CANONICAL_TARGET:
            raise ValueError(f"{source}: unknown LoRA target {name!r}")
        canonical.add(_CANONICAL_TARGET[name])
    return canonical


def _verify_optional_sha256(st_path: Path, expected_sha: Any, *, source: str) -> None:
    if expected_sha is None:
        return
    if not isinstance(expected_sha, str) or len(expected_sha.strip()) != 64:
        raise ValueError(f"{source}: invalid SHA-256 digest {expected_sha!r}")
    actual = _file_sha256(st_path)
    if actual != expected_sha.strip().lower():
        raise ValueError(
            f"{st_path}: SHA-256 {actual} disagrees with {source} ({expected_sha})"
        )


def _extract_layers_from_safetensors_dict(
    tensors: dict[str, torch.Tensor],
    *,
    expected_layers: list[int] | None,
    expected_targets: set[str] | None,
    hidden_size: int,
    expected_rank: int | None,
    source: str,
    ignore_entry_keys: bool = False,
) -> dict[int, LayerLoRA]:
    grouped: dict[int, dict[str, torch.Tensor]] = {}
    for key, val in tensors.items():
        if ignore_entry_keys and (
            key.startswith("entry.") or key.startswith("loop.entry.")
        ):
            continue
        match = _LAYER_KEY_RE.match(key)
        if match is None:
            raise ValueError(f"{source}: unrecognized tensor key {key!r}")
        lid = int(match.group(1))
        rest = match.group(2)
        for bad in _FORBIDDEN_SITE_PATTERNS:
            if rest.startswith(bad + ".") or f".{bad}." in f".{rest}":
                raise ValueError(
                    f"{source}: unsupported target tensor {key!r} (only wq_a, wkv, wq_b, wo_b, w2 are supported)"
                )
        bucket = grouped.setdefault(lid, {})
        if rest in bucket:
            raise ValueError(
                f"{source}: duplicate tensor for layer {lid} suffix {rest!r}"
            )
        bucket[rest] = val

    if expected_layers is not None:
        want = sorted(set(expected_layers))
        if len(want) != len(expected_layers):
            raise ValueError(f"{source}: duplicate layer IDs in {expected_layers}")
        missing = sorted(set(want) - set(grouped))
        extra = sorted(set(grouped) - set(want))
        if missing:
            raise ValueError(f"{source}: missing LoRA tensors for layers {missing}")
        if extra:
            raise ValueError(
                f"{source}: unexpected LoRA tensors for undeclared layers {extra}"
            )
        layer_ids = want
    else:
        if not grouped:
            raise ValueError(f"{source}: checkpoint contains no layer LoRA tensors")
        layer_ids = sorted(grouped)

    out: dict[int, LayerLoRA] = {}
    for lid in layer_ids:
        layer_keys = grouped[lid]
        consumed: set[str] = set()
        ll = LayerLoRA()

        for attr, patterns in _SITE_PATTERNS.items():
            found_pair: tuple[torch.Tensor, torch.Tensor] | None = None
            for pat in patterns:
                ka = next(
                    (
                        k
                        for k in layer_keys
                        if k == f"{pat}.lora_a"
                        or k == f"{pat}.lora_A.weight"
                        or k.endswith(f".{pat}.lora_a")
                        or k.endswith(f".{pat}.lora_A.weight")
                    ),
                    None,
                )
                kb = next(
                    (
                        k
                        for k in layer_keys
                        if k == f"{pat}.lora_b"
                        or k == f"{pat}.lora_B.weight"
                        or k.endswith(f".{pat}.lora_b")
                        or k.endswith(f".{pat}.lora_B.weight")
                    ),
                    None,
                )
                if (ka is None) != (kb is None):
                    raise ValueError(
                        f"{source}: incomplete LoRA pair for {pat} in layer {lid}"
                    )
                if ka is not None and kb is not None:
                    consumed.add(ka)
                    consumed.add(kb)
                    a = layer_keys[ka].to(torch.float32)
                    b = layer_keys[kb].to(torch.float32)
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    found_pair = (a.contiguous(), b.contiguous())
                    break
            setattr(ll, attr, found_pair)

        unconsumed = sorted(set(layer_keys) - consumed)
        if unconsumed:
            raise ValueError(
                f"{source}: unrecognized LoRA tensor keys in layer {lid}: {unconsumed}"
            )

        present = set(ll.target_names())
        if expected_targets is not None:
            missing_t = sorted(expected_targets - present)
            extra_t = sorted(present - expected_targets)
            if missing_t:
                raise ValueError(
                    f"{source}: expected targets {missing_t} missing in layer {lid}"
                )
            if extra_t:
                raise ValueError(
                    f"{source}: undeclared targets {extra_t} present in layer {lid}"
                )

        _validate_layer_lora(
            ll,
            hidden_size=hidden_size,
            expected_rank=expected_rank,
            label=f"{source}.L{lid}",
        )
        out[lid] = ll
    return out


def _load_sushi_subdir_adapter(
    adapter_dir: Path,
    *,
    hidden_size: int,
    expected_rank: int | None,
    declared_meta: dict[str, Any] | None = None,
) -> dict[int, LayerLoRA]:
    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(
            f"{adapter_dir}: missing adapter_config.json or adapter.safetensors"
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rank_cfg = int(cfg.get("rank", cfg.get("lora_rank", expected_rank or 0)))
    if rank_cfg <= 0:
        raise ValueError(f"{cfg_path}: positive rank is required")
    if expected_rank is not None and rank_cfg != expected_rank:
        raise ValueError(
            f"{adapter_dir}: adapter rank {rank_cfg} != manifest lora_rank {expected_rank}"
        )
    _verify_optional_sha256(
        st_path, cfg.get("adapter_sha256", cfg.get("sha256")), source=str(cfg_path)
    )
    if declared_meta is not None:
        _verify_optional_sha256(
            st_path,
            declared_meta.get("adapter_sha256", declared_meta.get("sha256")),
            source=f"{adapter_dir.parent}/manifest",
        )

    raw_layers = cfg.get("adapter_layers", cfg.get("layers"))
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ValueError(f"{cfg_path}: missing non-empty adapter_layers/layers list")
    layer_ids = [int(x) for x in raw_layers]
    if declared_meta is not None and "layers" in declared_meta:
        decl_layers = [int(x) for x in declared_meta["layers"]]
        if sorted(decl_layers) != sorted(layer_ids):
            raise ValueError(
                f"{adapter_dir}: layers {layer_ids} disagrees with manifest {decl_layers}"
            )

    raw_targets = cfg.get("targets", ["wq_a", "wkv", "wq_b", "wo_b", "w2"])
    targets = _normalize_targets(raw_targets, source=str(cfg_path))
    if declared_meta is not None and "targets" in declared_meta:
        decl_targets = _normalize_targets(
            declared_meta["targets"], source=f"{adapter_dir.parent}/manifest"
        )
        if decl_targets != targets:
            raise ValueError(
                f"{adapter_dir}: targets {sorted(targets)} disagrees with manifest {sorted(decl_targets)}"
            )

    tensors = load_safetensors(str(st_path))
    return _extract_layers_from_safetensors_dict(
        tensors,
        expected_layers=layer_ids,
        expected_targets=targets,
        hidden_size=hidden_size,
        expected_rank=rank_cfg,
        source=str(adapter_dir),
    )


def _compute_content_sha256(
    *,
    hidden_size: int,
    hc_mult: int,
    lora_rank: int,
    lora_scale: float,
    layers: dict[int, LayerLoRA],
) -> str:
    h = hashlib.sha256()
    header = f"ds41-lora-1pass-v1|h={hidden_size}|hc={hc_mult}|r={lora_rank}|s={lora_scale:.8g}|"
    h.update(header.encode("utf-8"))
    for lid in sorted(layers):
        ll = layers[lid]
        for attr in ("wq_a", "wkv", "wq_b", "wo_b", "w2"):
            pair = getattr(ll, attr)
            if pair is None:
                continue
            a, b = pair
            h.update(f"L{lid}.{attr}:{tuple(a.shape)}:{tuple(b.shape)}:".encode("utf-8"))
            h.update(a.to(torch.float32).contiguous().numpy().tobytes())
            h.update(b.to(torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def _infer_declared_layers(meta: dict[str, Any], *, source: str) -> list[int] | None:
    if "layers" in meta and meta["layers"] is not None:
        if not isinstance(meta["layers"], list) or not meta["layers"]:
            raise ValueError(f"{source}: 'layers' must be a non-empty list")
        return [int(x) for x in meta["layers"]]
    if "adapter_layers" in meta and meta["adapter_layers"] is not None:
        if not isinstance(meta["adapter_layers"], list) or not meta["adapter_layers"]:
            raise ValueError(f"{source}: 'adapter_layers' must be a non-empty list")
        return [int(x) for x in meta["adapter_layers"]]
    core = meta.get("core")
    if isinstance(core, list) and len(core) == 2:
        c0, c1 = int(core[0]), int(core[1])
        if c0 <= 0 or c1 <= c0:
            raise ValueError(f"{source}: invalid core range [{c0}, {c1})")
        layers = list(range(c0, c1))
        coda = meta.get("coda")
        if isinstance(coda, list):
            for x in coda:
                xi = int(x)
                if xi not in layers:
                    layers.append(xi)
        elif "coda_lora_layers" in meta and meta["coda_lora_layers"]:
            n_coda = int(meta["coda_lora_layers"])
            for xi in range(c1, c1 + n_coda):
                if xi not in layers:
                    layers.append(xi)
        return sorted(layers)
    return None


def _load_from_manifest_or_loop_json(
    export_dir: Path,
    meta_filename: str,
    *,
    allow_multi_pass_1pass: bool,
) -> tuple[int, int, int, float, int, dict[int, LayerLoRA]]:
    meta_path = export_dir / meta_filename
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fmt = meta.get("format")
    if fmt is not None and fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"{meta_path}: unsupported format {fmt!r}, expected one of {sorted(SUPPORTED_FORMATS)}"
        )
    lora_round = meta.get("lora_round", "trainer")
    if lora_round != "trainer":
        raise ValueError(
            f"{meta_path}: unsupported lora_round {lora_round!r}, expected 'trainer'"
        )
    if bool(meta.get("delta_rms_match", False)):
        raise ValueError(f"{meta_path}: delta_rms_match=True is not supported")

    passes = int(meta.get("passes", 1))
    if passes < 1:
        raise ValueError(f"{meta_path}: passes must be >= 1, got {passes}")
    if passes > 1 and not allow_multi_pass_1pass:
        raise ValueError(
            f"{meta_path}: checkpoint declares passes={passes} and allow_multi_pass_1pass=False"
        )

    hidden_size = int(meta.get("hidden", meta.get("hidden_size", 5120)))
    hc_mult = int(meta.get("hc_mult", 4))
    lora_rank = int(meta.get("lora_rank", meta.get("rank", 0)))
    raw_scale = meta.get("lora_scale", meta.get("scale", 2.0))
    if (
        isinstance(raw_scale, bool)
        or not isinstance(raw_scale, (int, float))
        or not math.isfinite(raw_scale)
        or float(raw_scale) <= 0.0
    ):
        raise ValueError(f"{meta_path}: invalid lora_scale {raw_scale!r}")
    lora_scale = float(raw_scale)
    if hidden_size <= 0 or hc_mult <= 0 or lora_rank <= 0:
        raise ValueError(
            f"{meta_path}: non-positive geometry (hidden={hidden_size}, hc_mult={hc_mult}, lora_rank={lora_rank})"
        )

    # Verify entry.safetensors digest if both file and digest are present on disk.
    entry_path = export_dir / "entry.safetensors"
    if entry_path.is_file() and meta.get("entry_sha256") is not None:
        _verify_optional_sha256(
            entry_path, meta.get("entry_sha256"), source=str(meta_path)
        )

    # Case 1: flat lora.safetensors (or weights_file / adapter.safetensors).
    explicit_file = meta.get("lora_file", meta.get("weights_file"))
    st_candidates = (
        [export_dir / str(explicit_file)]
        if explicit_file
        else [export_dir / "lora.safetensors", export_dir / "adapter.safetensors"]
    )
    flat_st = next((p for p in st_candidates if p.is_file()), None)
    adapters_meta = meta.get("adapters")

    if flat_st is not None:
        sha_val = meta.get(
            "lora_sha256", meta.get("adapter_sha256", meta.get("sha256"))
        )
        _verify_optional_sha256(flat_st, sha_val, source=str(meta_path))
        declared_layers = _infer_declared_layers(meta, source=str(meta_path))
        raw_targets = meta.get("targets")
        expected_targets = (
            _normalize_targets(raw_targets, source=str(meta_path))
            if raw_targets is not None
            else None
        )
        tensors = load_safetensors(str(flat_st))
        layers = _extract_layers_from_safetensors_dict(
            tensors,
            expected_layers=declared_layers,
            expected_targets=expected_targets,
            hidden_size=hidden_size,
            expected_rank=lora_rank,
            source=str(flat_st),
            ignore_entry_keys=allow_multi_pass_1pass,
        )
        return hidden_size, hc_mult, lora_rank, lora_scale, passes, layers

    # Case 2: sushi core/ + coda/ subdirectories.
    core_decl = adapters_meta.get("core") if isinstance(adapters_meta, dict) else None
    coda_decl = adapters_meta.get("coda") if isinstance(adapters_meta, dict) else None
    has_core = (export_dir / "core" / "adapter_config.json").is_file() or (
        core_decl is not None
    )
    has_coda = (export_dir / "coda" / "adapter_config.json").is_file() or (
        coda_decl is not None
    )
    if not has_core and not has_coda:
        raise FileNotFoundError(
            f"{export_dir}: expected lora.safetensors, adapter.safetensors, or core/ & coda/ adapter directories"
        )

    merged: dict[int, LayerLoRA] = {}
    core_bounds = meta.get("core")
    if has_core:
        core_lora = _load_sushi_subdir_adapter(
            export_dir / "core",
            hidden_size=hidden_size,
            expected_rank=lora_rank,
            declared_meta=core_decl,
        )
        if isinstance(core_bounds, list) and len(core_bounds) == 2:
            c0, c1 = int(core_bounds[0]), int(core_bounds[1])
            for lid in core_lora:
                if not (c0 <= lid < c1):
                    raise ValueError(
                        f"{export_dir}: core layer {lid} outside [{c0}, {c1})"
                    )
        merged.update(core_lora)
    if has_coda:
        coda_lora = _load_sushi_subdir_adapter(
            export_dir / "coda",
            hidden_size=hidden_size,
            expected_rank=lora_rank,
            declared_meta=coda_decl,
        )
        if isinstance(core_bounds, list) and len(core_bounds) == 2:
            c1 = int(core_bounds[1])
            for lid in coda_lora:
                if lid < c1:
                    raise ValueError(
                        f"{export_dir}: coda layer {lid} precedes core_end={c1}"
                    )
        overlap = sorted(set(merged) & set(coda_lora))
        if overlap:
            raise ValueError(
                f"{export_dir}: duplicate layer IDs across core and coda: {overlap}"
            )
        merged.update(coda_lora)
    if not merged:
        raise ValueError(f"{export_dir}: adapter contains zero adapted layers")
    return hidden_size, hc_mult, lora_rank, lora_scale, passes, merged


def _load_from_trainer_loop_config(
    loop_dir: Path, *, allow_multi_pass_1pass: bool
) -> tuple[int, int, int, float, int, dict[int, LayerLoRA]]:
    cfg_path = loop_dir / "loop_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    spec = cfg.get("spec") or {}
    if spec.get("lora_mode", "stem") != "stem":
        raise ValueError(
            f"{cfg_path}: only stem lora_mode is supported, got {spec.get('lora_mode')!r}"
        )
    st_path = loop_dir / "loop.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"{loop_dir}: missing loop.safetensors")

    passes = int(spec.get("passes", 1))
    if passes < 1:
        raise ValueError(f"{cfg_path}: passes must be >= 1, got {passes}")
    if passes > 1 and not allow_multi_pass_1pass:
        raise ValueError(
            f"{cfg_path}: checkpoint declares passes={passes} and allow_multi_pass_1pass=False"
        )
    hidden_size = int(spec.get("hidden", 5120) or 5120)
    hc_mult = int(spec.get("hc_mult", 4) or 4)
    lora_rank = int(spec["lora_rank"])
    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    lora_scale = float(tcfg.get("scale", 2.0))
    if not math.isfinite(lora_scale) or lora_scale <= 0.0:
        raise ValueError(f"{cfg_path}: invalid lora_scale={lora_scale!r}")

    tensors = load_safetensors(str(st_path))
    layers = _extract_layers_from_safetensors_dict(
        tensors,
        expected_layers=None,
        expected_targets=None,
        hidden_size=hidden_size,
        expected_rank=lora_rank,
        source=str(st_path),
        ignore_entry_keys=True,
    )
    return hidden_size, hc_mult, lora_rank, lora_scale, passes, layers


def _load_from_standalone_adapter_dir(
    adapter_dir: Path,
) -> tuple[int, int, int, float, int, dict[int, LayerLoRA]]:
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if bool(cfg.get("delta_rms_match", False)):
        raise ValueError(f"{cfg_path}: delta_rms_match=True is not supported")
    lora_round = cfg.get("lora_round", "trainer")
    if lora_round != "trainer":
        raise ValueError(
            f"{cfg_path}: unsupported lora_round {lora_round!r}, expected 'trainer'"
        )
    hidden_size = int(cfg.get("hidden", cfg.get("hidden_size", 5120)))
    hc_mult = int(cfg.get("hc_mult", 4))
    lora_rank = int(cfg.get("rank", cfg.get("lora_rank", 0)))
    lora_scale = float(cfg.get("lora_scale", cfg.get("scale", 2.0)))
    if not math.isfinite(lora_scale) or lora_scale <= 0.0:
        raise ValueError(f"{cfg_path}: invalid lora_scale={lora_scale!r}")
    layers = _load_sushi_subdir_adapter(
        adapter_dir,
        hidden_size=hidden_size,
        expected_rank=lora_rank,
        declared_meta=None,
    )
    return hidden_size, hc_mult, lora_rank, lora_scale, 1, layers


def load_lora_1pass_adapter(
    path: str | Path,
    *,
    scale_override: float | None = None,
    allow_multi_pass_1pass: bool = True,
) -> LoadedLoRA1PassAdapter:
    """Load and validate a 1-pass ``sushi-dsv41-loop-v1`` / ``manifest.json`` checkpoint."""
    p = Path(path)
    if (p / "manifest.json").is_file():
        hidden_size, hc_mult, lora_rank, lora_scale, passes, layers = (
            _load_from_manifest_or_loop_json(
                p, "manifest.json", allow_multi_pass_1pass=allow_multi_pass_1pass
            )
        )
    elif (p / "loop.json").is_file():
        hidden_size, hc_mult, lora_rank, lora_scale, passes, layers = (
            _load_from_manifest_or_loop_json(
                p, "loop.json", allow_multi_pass_1pass=allow_multi_pass_1pass
            )
        )
    elif (p / "adapter_config.json").is_file():
        hidden_size, hc_mult, lora_rank, lora_scale, passes, layers = (
            _load_from_standalone_adapter_dir(p)
        )
    elif (p / "loop_config.json").is_file():
        hidden_size, hc_mult, lora_rank, lora_scale, passes, layers = (
            _load_from_trainer_loop_config(
                p, allow_multi_pass_1pass=allow_multi_pass_1pass
            )
        )
    elif (p / "loop" / "loop_config.json").is_file():
        hidden_size, hc_mult, lora_rank, lora_scale, passes, layers = (
            _load_from_trainer_loop_config(
                p / "loop", allow_multi_pass_1pass=allow_multi_pass_1pass
            )
        )
    else:
        raise FileNotFoundError(
            f"{p}: expected manifest.json, loop.json, adapter_config.json, or loop_config.json"
        )

    if scale_override is not None:
        if not math.isfinite(scale_override) or float(scale_override) <= 0.0:
            raise ValueError(
                f"scale_override must be a positive finite number, got {scale_override!r}"
            )
        lora_scale = float(scale_override)

    content_sha = _compute_content_sha256(
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        lora_rank=lora_rank,
        lora_scale=lora_scale,
        layers=layers,
    )
    return LoadedLoRA1PassAdapter(
        path=str(p),
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        lora_rank=lora_rank,
        padded_rank=align_lora_rank(lora_rank, RANK_ALIGNMENT),
        lora_scale=lora_scale,
        passes=passes,
        layers=layers,
        content_sha256=content_sha,
    )


class ShardedLayerLoRA:
    """TP-sharded, rank-16-padded BF16 device-resident LoRA weights with stacked ``wqakv``."""

    def __init__(
        self,
        raw: LayerLoRA,
        *,
        scale: float,
        tp_rank: int,
        tp_size: int,
        group_start: int,
        group_count: int,
        heads_per_group: int,
        head_dim: int,
        o_lora_rank: int,
        shexp_local_inter: int | None,
        device: torch.device,
        moe_shard_rank: int | None = None,
        shexp_stride: int | None = None,
        shexp_mxfp8: bool = False,
    ) -> None:
        self.scale = float(scale)
        eff_moe_rank = tp_rank if moe_shard_rank is None else int(moe_shard_rank)

        def pack_pair(
            a_raw: torch.Tensor, b_raw: torch.Tensor, *, pre_scaled_b: bool = False
        ) -> tuple[torch.Tensor, torch.Tensor]:
            a_bf16 = a_raw.to(dtype=torch.bfloat16)
            b_f32 = (
                b_raw.to(dtype=torch.float32)
                if pre_scaled_b
                else b_raw.to(dtype=torch.float32) * self.scale
            )
            b_bf16 = b_f32.to(dtype=torch.bfloat16)
            a_pad, b_pad = pad_lora_pair(a_bf16, b_bf16, multiple=RANK_ALIGNMENT)
            return (
                a_pad.clone().contiguous().to(device=device),
                b_pad.clone().contiguous().to(device=device),
            )

        # wq_a and wkv are replicated across TP (including 0-head trailing ranks
        # so DSA indexer queries remain identical across all TP ranks).
        self.wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
        self.wkv: tuple[torch.Tensor, torch.Tensor] | None = None
        if raw.wq_a is not None and raw.wkv is not None:
            aq, bq = raw.wq_a
            ak, bk = raw.wkv
            rq, nq = bq.shape
            rk, nk = bk.shape
            a_cat = torch.cat((aq, ak), dim=1)
            b_blk_f32 = torch.zeros((rq + rk, nq + nk), dtype=torch.float32)
            b_blk_f32[:rq, :nq] = bq.to(torch.float32) * self.scale
            b_blk_f32[rq:, nq:] = bk.to(torch.float32) * self.scale
            self.wqakv: tuple[torch.Tensor, torch.Tensor] | None = pack_pair(
                a_cat, b_blk_f32, pre_scaled_b=True
            )
        else:
            self.wqakv = None
            if raw.wq_a is not None:
                self.wq_a = pack_pair(raw.wq_a[0], raw.wq_a[1])
            if raw.wkv is not None:
                self.wkv = pack_pair(raw.wkv[0], raw.wkv[1])

        g0 = int(group_start)
        g1 = g0 + int(group_count)

        if raw.wq_b is not None and group_count > 0:
            q0 = g0 * heads_per_group * head_dim
            q1 = g1 * heads_per_group * head_dim
            self.wq_b: tuple[torch.Tensor, torch.Tensor] | None = pack_pair(
                raw.wq_b[0],
                slice_column_range(raw.wq_b[1], q0, q1),
            )
        else:
            self.wq_b = None

        if raw.wo_b is not None and group_count > 0:
            o0 = g0 * o_lora_rank
            o1 = g1 * o_lora_rank
            self.wo_b: tuple[torch.Tensor, torch.Tensor] | None = pack_pair(
                slice_row_range(raw.wo_b[0], o0, o1),
                raw.wo_b[1],
            )
        else:
            self.wo_b = None

        self.w2: tuple[torch.Tensor, torch.Tensor] | None = None
        if raw.has_shared_expert_lora() and shexp_local_inter is None:
            raise RuntimeError(
                "LayerLoRA has shared_experts.w2 weights, but shared_experts module is absent."
            )
        if (
            raw.w2 is not None
            and shexp_local_inter is not None
            and shexp_local_inter > 0
        ):
            stride = shexp_local_inter if shexp_stride is None else int(shexp_stride)
            self.w2 = pack_pair(
                pad_and_slice_row(
                    raw.w2[0],
                    eff_moe_rank,
                    tp_size,
                    shexp_local_inter,
                    partition_stride=stride,
                ),
                raw.w2[1],
            )
        self.shexp_w2 = self.w2
        self.shexp_mxfp8 = bool(shexp_mxfp8)

    @property
    def has_wqa_wkv(self) -> bool:
        return (
            self.wqakv is not None
            or self.wq_a is not None
            or self.wkv is not None
        )

    @classmethod
    def from_layer_modules(
        cls,
        raw: LayerLoRA,
        *,
        scale: float,
        attn: Any,
        ffn: Any,
        tp_rank: int,
        tp_size: int,
        device: torch.device,
    ) -> ShardedLayerLoRA:
        attn_shard_rank = int(getattr(attn, "_attn_shard_rank", tp_rank))
        group_count = int(getattr(attn, "n_local_groups", 0))
        n_groups_total = int(
            getattr(attn, "n_groups", group_count * max(1, tp_size))
        )
        padded_groups = int(
            getattr(
                attn,
                "_padded_local_groups",
                n_groups_total // tp_size if tp_size > 0 else group_count,
            )
        )
        group_start = attn_shard_rank * padded_groups
        heads_per_group = int(
            getattr(
                attn,
                "_heads_per_group",
                attn.n_local_heads // group_count if group_count > 0 else 8,
            )
        )

        moe_shard_rank = int(getattr(ffn, "_moe_shard_rank", tp_rank))
        shexp = getattr(ffn, "shared_experts", None)
        shexp_local_inter: int | None = None
        shexp_stride: int | None = None
        down = getattr(shexp, "down_proj", None)
        activation = getattr(shexp, "act_fn", None)
        if shexp is not None:
            gu = getattr(shexp, "gate_up_proj", None)
            if down is not None and hasattr(down, "input_size_per_partition"):
                shexp_local_inter = int(down.input_size_per_partition)
            elif gu is not None and hasattr(gu, "output_size_per_partition"):
                shexp_local_inter = int(gu.output_size_per_partition) // 2
            n_shared = int(getattr(ffn, "n_shared_experts", 1) or 1)
            if hasattr(ffn, "padded_intermediate_per_rank"):
                shexp_stride = int(ffn.padded_intermediate_per_rank) * n_shared
            elif hasattr(shexp, "_padded_intermediate_per_rank"):
                shexp_stride = int(shexp._padded_intermediate_per_rank)
            else:
                shexp_stride = shexp_local_inter

        return cls(
            raw,
            scale=scale,
            tp_rank=tp_rank,
            tp_size=tp_size,
            group_start=group_start,
            group_count=group_count,
            heads_per_group=heads_per_group,
            head_dim=int(attn.head_dim),
            o_lora_rank=int(attn.o_lora_rank),
            shexp_local_inter=shexp_local_inter,
            device=device,
            moe_shard_rank=moe_shard_rank,
            shexp_stride=shexp_stride,
            shexp_mxfp8=(
                getattr(activation, "forward_mxfp8", None) is not None
                and bool(getattr(down, "tilelang_mxfp8_input", False))
            ),
        )

    def _iter_pairs(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, bool]]:
        for pair in (self.wqakv, self.wq_a, self.wkv, self.wq_b):
            if pair is not None:
                yield pair[0], pair[1], False
        if self.wo_b is not None:
            yield self.wo_b[0], self.wo_b[1], True
        if self.w2 is not None:
            yield self.w2[0], self.w2[1], self.shexp_mxfp8

    def byte_size(self) -> int:
        total = 0
        for a, b, _ in self._iter_pairs():
            total += a.numel() * a.element_size() + b.numel() * b.element_size()
        return total

    def max_padded_rank(self) -> int:
        ranks = [int(a.shape[1]) for a, _, _ in self._iter_pairs()]
        return max(ranks, default=RANK_ALIGNMENT)

    def max_split_k(self) -> int:
        sks = [
            tilelang_lora.select_split_k(int(a.shape[0]), int(a.shape[1]), mxfp8=is_mxfp8)
            for a, _, is_mxfp8 in self._iter_pairs()
        ]
        return max(sks, default=1)

    def collect_kernel_shapes(
        self,
        bf16_shapes: set[tuple[int, int, int]],
        mxfp8_shapes: set[tuple[int, int, int]],
    ) -> None:
        for a, b, is_mxfp8 in self._iter_pairs():
            shape = (int(a.shape[0]), int(a.shape[1]), int(b.shape[1]))
            if is_mxfp8:
                mxfp8_shapes.add(shape)
            else:
                bf16_shapes.add(shape)


class LayerLoRA1Pass:
    """Per-layer 1-pass multi-adapter dispatcher bound to covered decoder layers."""

    __slots__ = ("_by_active_key", "entries", "layer_id", "runtime")

    def __init__(
        self,
        runtime: LoRA1PassRuntime,
        layer_id: int,
        entries: list[tuple[int, ShardedLayerLoRA]],
    ) -> None:
        self.runtime = runtime
        self.layer_id = int(layer_id)
        self.entries: tuple[tuple[int, ShardedLayerLoRA], ...] = tuple(
            sorted(entries, key=lambda item: item[0])
        )
        self._by_active_key: dict[
            tuple[int, ...], tuple[tuple[int, ShardedLayerLoRA], ...]
        ] = {(): ()}

    def active_entries(self) -> tuple[tuple[int, ShardedLayerLoRA], ...]:
        active_ids = self.runtime.effective_active_ids()
        if not active_ids:
            return ()
        cached = self._by_active_key.get(active_ids)
        if cached is None:
            wanted = set(active_ids)
            cached = tuple(
                (aid, sharded) for aid, sharded in self.entries if aid in wanted
            )
            self._by_active_key[active_ids] = cached
        return cached

    def is_active(self) -> bool:
        return bool(self.active_entries())

    def should_launch_wqa_wkv(self) -> bool:
        return any(s.has_wqa_wkv for _, s in self.active_entries())

    def has_active_wq_b(self) -> bool:
        return any(s.wq_b is not None for _, s in self.active_entries())

    def has_active_wo_b(self) -> bool:
        return any(s.wo_b is not None for _, s in self.active_entries())

    def has_active_w2(self) -> bool:
        return any(s.w2 is not None for _, s in self.active_entries())

    def apply_wqa_wkv(
        self,
        x: torch.Tensor,
        qr_kv: torch.Tensor,
        q_lora_rank: int,
    ) -> None:
        entries = self.active_entries()
        if not entries or x.shape[0] == 0:
            return
        rows_ids = self.runtime.current_rows(x.shape[0])
        for aid, sharded in entries:
            if sharded.wqakv is not None:
                tilelang_lora.lora_bf16_add_inplace(
                    x, sharded.wqakv[0], sharded.wqakv[1], rows_ids, aid, qr_kv
                )
            else:
                if sharded.wq_a is not None:
                    tilelang_lora.lora_bf16_add_inplace(
                        x,
                        sharded.wq_a[0],
                        sharded.wq_a[1],
                        rows_ids,
                        aid,
                        qr_kv[:, :q_lora_rank],
                    )
                if sharded.wkv is not None:
                    tilelang_lora.lora_bf16_add_inplace(
                        x,
                        sharded.wkv[0],
                        sharded.wkv[1],
                        rows_ids,
                        aid,
                        qr_kv[:, q_lora_rank:],
                    )

    def apply_wq_b(self, qr: torch.Tensor, q_proj: torch.Tensor) -> None:
        entries = self.active_entries()
        if not entries or qr.shape[0] == 0:
            return
        q_2d = q_proj.view(qr.shape[0], -1)
        rows_ids = self.runtime.current_rows(qr.shape[0])
        for aid, sharded in entries:
            if sharded.wq_b is not None:
                tilelang_lora.lora_bf16_add_inplace(
                    qr, sharded.wq_b[0], sharded.wq_b[1], rows_ids, aid, q_2d
                )

    def apply_wo_b_mxfp8(
        self,
        xq: torch.Tensor,
        sf: torch.Tensor,
        rows: int,
        out: torch.Tensor,
    ) -> None:
        entries = self.active_entries()
        if not entries or rows <= 0:
            return
        rows_ids = self.runtime.current_rows(rows)
        out_2d = out[:rows].view(rows, -1)
        for aid, sharded in entries:
            if sharded.wo_b is not None:
                tilelang_lora.lora_mxfp8_add_inplace(
                    xq, sf, rows, sharded.wo_b[0], sharded.wo_b[1], rows_ids, aid, out_2d
                )

    def apply_wo_b_bf16(self, o_mid: torch.Tensor, out: torch.Tensor) -> None:
        entries = self.active_entries()
        if not entries or o_mid.shape[0] == 0:
            return
        rows = o_mid.shape[0]
        rows_ids = self.runtime.current_rows(rows)
        out_2d = out[:rows].view(rows, -1)
        for aid, sharded in entries:
            if sharded.wo_b is not None:
                tilelang_lora.lora_bf16_add_inplace(
                    o_mid, sharded.wo_b[0], sharded.wo_b[1], rows_ids, aid, out_2d
                )

    def apply_w2_mxfp8(
        self,
        values: torch.Tensor,
        scales: torch.Tensor,
        rows: int,
        out: torch.Tensor,
        *,
        reduce_results: bool = False,
        tp_size: int = 1,
    ) -> None:
        entries = [item for item in self.active_entries() if item[1].w2 is not None]
        if not entries or rows <= 0:
            return
        rows_ids = self.runtime.current_rows(rows)
        out_2d = out.view(rows, -1)
        if reduce_results and tp_size > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce

            delta = torch.zeros_like(out_2d)
            for aid, sharded in entries:
                assert sharded.w2 is not None
                tilelang_lora.lora_mxfp8_add_inplace(
                    values, scales, rows, sharded.w2[0], sharded.w2[1], rows_ids, aid, delta
                )
            delta = tensor_model_parallel_all_reduce(delta)
            out_2d.add_(delta)
            return
        for aid, sharded in entries:
            assert sharded.w2 is not None
            tilelang_lora.lora_mxfp8_add_inplace(
                values, scales, rows, sharded.w2[0], sharded.w2[1], rows_ids, aid, out_2d
            )

    def apply_w2_bf16(
        self,
        act: torch.Tensor,
        out: torch.Tensor,
        *,
        reduce_results: bool = False,
        tp_size: int = 1,
    ) -> None:
        entries = [item for item in self.active_entries() if item[1].w2 is not None]
        if not entries or act.numel() == 0:
            return
        act_2d = act.reshape(-1, act.shape[-1])
        rows = act_2d.shape[0]
        rows_ids = self.runtime.current_rows(rows)
        out_2d = out.view(rows, -1)
        if reduce_results and tp_size > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce

            delta = torch.zeros_like(out_2d)
            for aid, sharded in entries:
                assert sharded.w2 is not None
                tilelang_lora.lora_bf16_add_inplace(
                    act_2d, sharded.w2[0], sharded.w2[1], rows_ids, aid, delta
                )
            delta = tensor_model_parallel_all_reduce(delta)
            out_2d.add_(delta)
            return
        for aid, sharded in entries:
            assert sharded.w2 is not None
            tilelang_lora.lora_bf16_add_inplace(
                act_2d, sharded.w2[0], sharded.w2[1], rows_ids, aid, out_2d
            )


class LoRA1PassRuntime(nn.Module):
    """Multi-adapter 1-pass LoRA runtime holding ``1..K`` sharded adapters on one boot."""

    def __init__(
        self,
        specs: tuple[LoRA1PassAdapterSpec, ...],
        loaded: tuple[LoadedLoRA1PassAdapter, ...],
        *,
        num_layers: int,
        hidden_size: int,
        hc_mult: int,
        max_tokens: int,
    ) -> None:
        super().__init__()
        if len(specs) != len(loaded) or not specs:
            raise ValueError("LoRA1PassRuntime requires at least one loaded adapter")
        for spec, adapter in zip(specs, loaded):
            if adapter.hidden_size != hidden_size or adapter.hc_mult != hc_mult:
                raise ValueError(
                    f"Adapter {spec.served_model_name!r} ({spec.path}) geometry "
                    f"(hidden={adapter.hidden_size}, hc_mult={adapter.hc_mult}) "
                    f"disagrees with model (hidden={hidden_size}, hc_mult={hc_mult})"
                )
            bad_layers = [
                lid for lid in adapter.layer_ids if not (0 <= lid < num_layers)
            ]
            if bad_layers:
                raise ValueError(
                    f"Adapter {spec.served_model_name!r} ({spec.path}) has layers "
                    f"{bad_layers} outside model layers 0..{num_layers - 1}"
                )

        self.specs = specs
        self.num_adapters = len(specs)
        self.all_adapter_ids: tuple[int, ...] = tuple(
            range(1, self.num_adapters + 1)
        )
        self.name_to_id: dict[str, int] = {
            spec.served_model_name: idx for idx, spec in enumerate(specs, start=1)
        }
        self.id_to_name: dict[int, str] = {
            idx: spec.served_model_name for idx, spec in enumerate(specs, start=1)
        }
        self.covered_layers: frozenset[int] = frozenset(
            lid for adapter in loaded for lid in adapter.layer_ids
        )
        self.local_layers: frozenset[int] = frozenset()
        self.adapter_digests: tuple[tuple[str, str, int, int, float], ...] = tuple(
            (
                spec.served_model_name,
                adapter.content_sha256,
                adapter.lora_rank,
                adapter.padded_rank,
                adapter.lora_scale,
            )
            for spec, adapter in zip(specs, loaded)
        )
        self._pending_loaded: tuple[LoadedLoRA1PassAdapter, ...] | None = loaded
        self.layer_dispatchers: dict[int, LayerLoRA1Pass] = {}
        self._max_padded_rank: int = max(
            (a.padded_rank for a in loaded), default=RANK_ALIGNMENT
        )
        self._max_split_k: int = 8

        # Per-row adapter IDs (0 = stock/padding, 1..K = adapter slot).
        self.register_buffer(
            "rows", torch.zeros(max_tokens, dtype=torch.int32), persistent=False
        )
        self.step_active_ids: tuple[int, ...] = ()
        self.capture_active_ids: tuple[int, ...] | None = None
        self._bound_rows: torch.Tensor | None = None

    def effective_active_ids(self) -> tuple[int, ...]:
        if self.capture_active_ids is not None:
            return self.capture_active_ids
        if self.step_active_ids:
            return self.step_active_ids
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return self.all_adapter_ids
        return ()

    def is_step_active(self) -> bool:
        return bool(self.effective_active_ids())

    def step_rows(self, num_tokens: int) -> torch.Tensor:
        if num_tokens > self.rows.shape[0]:
            raise ValueError(
                f"1-pass LoRA marks at most {self.rows.shape[0]} rows, not {num_tokens}"
            )
        return self.rows[:num_tokens]

    def current_rows(self, num_tokens: int) -> torch.Tensor:
        bound = self._bound_rows
        if bound is not None:
            if bound.shape[0] < num_tokens:
                raise ValueError(
                    f"Bound 1-pass LoRA rows length {bound.shape[0]} < {num_tokens}"
                )
            return bound[:num_tokens]
        return self.step_rows(num_tokens)

    def set_bound_rows(self, rows: torch.Tensor | None) -> None:
        self._bound_rows = rows

    @contextmanager
    def use_step_rows(self, rows: torch.Tensor | None) -> Iterator[None]:
        prev = self._bound_rows
        self._bound_rows = rows
        try:
            yield
        finally:
            self._bound_rows = prev

    def total_resident_bytes(self) -> int:
        return sum(
            sharded.byte_size()
            for disp in self.layer_dispatchers.values()
            for _, sharded in disp.entries
        )

    def bind_to_model(
        self,
        model: Any,
        *,
        tp_rank: int,
        tp_size: int,
        device: torch.device | None = None,
    ) -> None:
        """Shard all configured adapters onto ``device`` and attach per-layer dispatchers."""
        if self._pending_loaded is None:
            return
        ced_start = getattr(model, "ced_decoder_start", None)
        if ced_start is not None:
            early = sorted(lid for lid in self.covered_layers if lid <= int(ced_start))
            if early:
                raise ValueError(
                    f"1-pass LoRA layers {early} must lie strictly after "
                    f"ced_decoder_start={ced_start} so encoder-only chunks and "
                    "shared global KV remain unadapted"
                )

        if device is None:
            first_param = next(model.parameters(), None)
            device = (
                first_param.device
                if first_param is not None
                else torch.device("cpu")
            )
        if self.rows.device != device:
            self.rows = self.rows.to(device=device)

        start_layer = int(getattr(model, "start_layer", 0))
        end_layer = int(getattr(model, "end_layer", len(model.layers)))
        local_lids: list[int] = []
        max_r = RANK_ALIGNMENT
        max_sk = 1

        for lid in range(start_layer, end_layer):
            if lid not in self.covered_layers:
                continue
            layer = model.layers[lid]
            attn = getattr(layer, "attn", None)
            ffn = getattr(layer, "ffn", None)
            if attn is None or ffn is None:
                continue
            entries: list[tuple[int, ShardedLayerLoRA]] = []
            for aid, adapter in enumerate(self._pending_loaded, start=1):
                raw_ll = adapter.layers.get(lid)
                if raw_ll is None:
                    continue
                sharded = ShardedLayerLoRA.from_layer_modules(
                    raw_ll,
                    scale=adapter.lora_scale,
                    attn=attn,
                    ffn=ffn,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    device=device,
                )
                max_r = max(max_r, sharded.max_padded_rank())
                max_sk = max(max_sk, sharded.max_split_k())
                entries.append((aid, sharded))
            if entries:
                disp = LayerLoRA1Pass(self, lid, entries)
                self.layer_dispatchers[lid] = disp
                layer._lora_1pass = disp
                attn._lora_1pass = disp
                shexp = getattr(ffn, "shared_experts", None)
                if shexp is not None:
                    shexp._lora_1pass = disp
                local_lids.append(lid)

        self.local_layers = frozenset(local_lids)
        self._max_padded_rank = max_r
        self._max_split_k = max_sk
        self._pending_loaded = None

        mib = self.total_resident_bytes() / (1024.0 * 1024.0)
        logger.info(
            "1-pass LoRA bound %d adapter(s) on TP %d/%d: aliases=%s, "
            "local_layers=%s, resident=%.2f MiB, max_padded_rank=%d",
            self.num_adapters,
            tp_rank,
            tp_size,
            [s.served_model_name for s in self.specs],
            sorted(self.local_layers),
            mib,
            self._max_padded_rank,
        )

    def reserve_profile_scratch(self, max_num_tokens: int) -> None:
        if not self.local_layers:
            return
        tilelang_lora.reserve_lora_1pass_workspace(
            max_num_tokens,
            max_r=self._max_padded_rank,
            max_split_k=self._max_split_k,
            device=self.rows.device,
        )

    def collect_kernel_shapes(
        self,
    ) -> tuple[set[tuple[int, int, int]], set[tuple[int, int, int]]]:
        bf16_shapes: set[tuple[int, int, int]] = set()
        mxfp8_shapes: set[tuple[int, int, int]] = set()
        for disp in self.layer_dispatchers.values():
            for _, sharded in disp.entries:
                sharded.collect_kernel_shapes(bf16_shapes, mxfp8_shapes)
        return bf16_shapes, mxfp8_shapes

    def declare_kernels(self) -> None:
        if not self.local_layers:
            return
        bf16_shapes, mxfp8_shapes = self.collect_kernel_shapes()
        tilelang_lora.declare_lora_1pass_kernels(
            bf16_lora_shapes=bf16_shapes,
            mxfp8_lora_shapes=mxfp8_shapes,
        )


def create_lora_1pass_runtime(
    vllm_config: Any,
    *,
    num_layers: int,
    hidden_size: int,
    hc_mult: int,
    max_tokens: int,
) -> LoRA1PassRuntime | None:
    """Build ``LoRA1PassRuntime`` when ``lora_1pass`` adapters are configured, else ``None``."""
    specs = get_lora_1pass_adapters(vllm_config)
    if not specs:
        return None
    loaded = tuple(
        load_lora_1pass_adapter(
            spec.path,
            scale_override=spec.scale_override,
            allow_multi_pass_1pass=spec.allow_multi_pass_1pass,
        )
        for spec in specs
    )
    return LoRA1PassRuntime(
        specs,
        loaded,
        num_layers=num_layers,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        max_tokens=max_tokens,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate a DeepSeek-V4.1 1-pass LoRA checkpoint directory without serving."
    )
    parser.add_argument("path", help="1-pass LoRA directory containing manifest.json or loop.json")
    parser.add_argument("--num-layers", type=int, default=40)
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument("--hc-mult", type=int, default=4)
    parser.add_argument("--ced-decoder-start", type=int, default=20)
    parser.add_argument("--scale", type=float, default=None)
    args = parser.parse_args(argv)

    adapter = load_lora_1pass_adapter(args.path, scale_override=args.scale)
    if adapter.hidden_size != args.hidden_size or adapter.hc_mult != args.hc_mult:
        raise ValueError(
            f"{args.path}: adapter geometry (hidden={adapter.hidden_size}, hc_mult={adapter.hc_mult}) "
            f"disagrees with expected (hidden={args.hidden_size}, hc_mult={args.hc_mult})"
        )
    bad = [
        lid
        for lid in adapter.layer_ids
        if not (args.ced_decoder_start < lid < args.num_layers)
    ]
    if bad:
        raise ValueError(
            f"{args.path}: layers {bad} lie outside decoder range ({args.ced_decoder_start}, {args.num_layers})"
        )
    print(f"path = {str(Path(args.path).resolve())!r}")
    print(
        f"layers = {list(adapter.layer_ids)} ({len(adapter.layer_ids)} layers), "
        f"targets = {list(adapter.target_names())}"
    )
    print(
        f"lora_rank = {adapter.lora_rank} (padded_rank = {adapter.padded_rank}), "
        f"lora_scale = {adapter.lora_scale}, passes = {adapter.passes}"
    )
    print(f"content_sha256 = {adapter.content_sha256}")


if __name__ == "__main__":
    main()
