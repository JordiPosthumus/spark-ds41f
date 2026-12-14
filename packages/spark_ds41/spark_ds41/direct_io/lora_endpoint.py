# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request alias routing and prefix-cache isolation for 1-pass LoRA adapters.

One engine serves the stock model alongside ``1..K`` named 1-pass low-rank
adapter aliases (configured via ``additional_config['lora_1pass']``). The
OpenAI server marks requests to a configured adapter alias in
``sampling_params.extra_args[EXTRA_ARGS_KEY] = model_name`` (and clears any
caller-supplied value on stock or unknown requests); the scheduler keys cached
prefix blocks by ``("ds41_lora_1pass", model_name)`` so stock and each adapter
never pollute each other's prefix/CED KV cache; and ``DeepseekV41ModelState``
maps each request's alias to integer slot ``1..K`` (``0`` for stock) in
``LoRA1PassRuntime.rows``.
"""

from __future__ import annotations

from typing import Any

from spark_ds41.cluster_features import (
    LoRA1PassAdapterSpec,
    get_lora_1pass_adapters,
)

EXTRA_ARGS_KEY = "ds41_lora_1pass"
# Tuple prefix for block-hash extra keys; distinct from string cache salts,
# Punica LoRA names, and weightless.BLOCK_HASH_KEY == ("weightless_steer",).
BLOCK_HASH_PREFIX = "ds41_lora_1pass"


def configured_adapters(
    vllm_config: Any = None,
) -> tuple[LoRA1PassAdapterSpec, ...]:
    """Return configured 1-pass LoRA adapter specs in 1..K adapter-ID order."""
    return get_lora_1pass_adapters(vllm_config)


def adapter_models(vllm_config: Any = None) -> dict[str, int]:
    """Map ``served_model_name -> adapter_id`` (1-indexed; 0 is reserved for stock)."""
    return {
        spec.served_model_name: idx
        for idx, spec in enumerate(configured_adapters(vllm_config), start=1)
    }


def adapter_id_for_model(
    model_name: str | None, vllm_config: Any = None
) -> int:
    """Return ``1..K`` when ``model_name`` is a configured 1-pass adapter alias, else ``0``."""
    if not model_name:
        return 0
    return adapter_models(vllm_config).get(model_name, 0)


def is_adapter_model(model_name: str | None, vllm_config: Any = None) -> bool:
    """Whether ``model_name`` names a configured 1-pass LoRA adapter alias."""
    return adapter_id_for_model(model_name, vllm_config) > 0


def mark(
    extra_args: dict[str, Any] | None,
    model_name: str | None,
    vllm_config: Any = None,
) -> dict[str, Any] | None:
    """Set ``extra_args[EXTRA_ARGS_KEY] = model_name`` for configured adapter
    aliases, or strip ``EXTRA_ARGS_KEY`` so callers can never spoof a mark."""
    extra = dict(extra_args or {})
    if model_name and is_adapter_model(model_name, vllm_config):
        extra[EXTRA_ARGS_KEY] = model_name
    else:
        extra.pop(EXTRA_ARGS_KEY, None)
    return extra or None


def marked_model(sampling_params: Any) -> str | None:
    """Return the adapter alias stamped on ``sampling_params``, or ``None``."""
    extra = getattr(sampling_params, "extra_args", None)
    if not isinstance(extra, dict):
        return None
    val = extra.get(EXTRA_ARGS_KEY)
    if isinstance(val, str) and val:
        return val
    return None


def is_marked(sampling_params: Any) -> bool:
    """Whether ``sampling_params`` carry a 1-pass adapter mark."""
    return marked_model(sampling_params) is not None


def marked_adapter_id(
    sampling_params: Any, vllm_config: Any = None
) -> int:
    """Return ``1..K`` for a marked ``sampling_params``, or ``0`` for stock."""
    name = marked_model(sampling_params)
    if name is None:
        return 0
    return adapter_id_for_model(name, vllm_config)


def block_hash_key(sampling_params: Any) -> tuple[str, str] | None:
    """Unique prefix-cache block-hash extra key for an adapter request, or ``None``."""
    name = marked_model(sampling_params)
    if name is None:
        return None
    return (BLOCK_HASH_PREFIX, name)


def generation_defaults_for_model(
    model_name: str | None, vllm_config: Any = None
) -> dict[str, Any]:
    """Per-adapter sampling default overrides for ``model_name``, or ``{}``."""
    if not model_name:
        return {}
    for spec in configured_adapters(vllm_config):
        if spec.served_model_name == model_name:
            return dict(spec.generation_defaults)
    return {}


def sampling_defaults(
    model_name: str | None,
    base_defaults: dict[str, Any],
    vllm_config: Any = None,
) -> dict[str, Any]:
    """Merge adapter-specific sampling defaults over ``base_defaults`` when applicable."""
    overrides = generation_defaults_for_model(model_name, vllm_config)
    if not overrides:
        return base_defaults
    return {**base_defaults, **overrides}


__all__ = [
    "BLOCK_HASH_PREFIX",
    "EXTRA_ARGS_KEY",
    "adapter_id_for_model",
    "adapter_models",
    "block_hash_key",
    "configured_adapters",
    "generation_defaults_for_model",
    "is_adapter_model",
    "is_marked",
    "mark",
    "marked_adapter_id",
    "marked_model",
    "sampling_defaults",
]
