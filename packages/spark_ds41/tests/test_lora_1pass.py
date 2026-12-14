# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the zero-loop 1-pass multi-adapter ERC1 LoRA runtime."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import save_file as save_safetensors

PKG_SRC = Path(__file__).resolve().parents[1]
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from spark_ds41 import cluster_features
from spark_ds41.direct_io import lora_endpoint
from spark_ds41.model.lora_1pass import (
    FORMAT_SUSHI_V1,
    LayerLoRA,
    LoRA1PassRuntime,
    ShardedLayerLoRA,
    align_lora_rank,
    create_lora_1pass_runtime,
    load_lora_1pass_adapter,
    main as lora_cli_main,
    pad_lora_pair,
)
from spark_ds41.tilelang.lora_1pass import (
    _cpu_decode_mxfp8_to_bf16,
    encode_mxfp8_cpu,
    lora_bf16_add_inplace,
    lora_mxfp8_add_inplace,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _make_synthetic_weights(
    *,
    layer_ids: list[int],
    rank: int,
    hidden: int,
    q_lora_rank: int,
    kv_width: int,
    n_groups: int,
    heads_per_group: int,
    head_dim: int,
    o_lora_rank: int,
    moe_inter: int,
    seed: int,
    peft_transposed: bool = False,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    q_out = n_groups * heads_per_group * head_dim
    o_in = n_groups * o_lora_rank
    tensors: dict[str, torch.Tensor] = {}

    def add_pair(lid: int, sub: str, in_dim: int, out_dim: int) -> None:
        a = torch.randn((in_dim, rank), generator=gen, dtype=torch.float32) * 0.05
        b = torch.randn((rank, out_dim), generator=gen, dtype=torch.float32) * 0.05
        if peft_transposed:
            tensors[f"model.layers.{lid}.{sub}.lora_A.weight"] = (
                a.t().contiguous().to(torch.bfloat16)
            )
            tensors[f"model.layers.{lid}.{sub}.lora_B.weight"] = (
                b.t().contiguous().to(torch.bfloat16)
            )
        else:
            tensors[f"blocks.{lid}.{sub}.lora_a"] = a.to(torch.bfloat16)
            tensors[f"blocks.{lid}.{sub}.lora_b"] = b.to(torch.bfloat16)

    for lid in layer_ids:
        add_pair(lid, "attn.linears.wq_a", hidden, q_lora_rank)
        add_pair(lid, "attn.linears.wkv", hidden, kv_width)
        add_pair(lid, "attn.linears.wq_b", q_lora_rank, q_out)
        add_pair(lid, "attn.linears.wo_b", o_in, hidden)
        add_pair(lid, "ffn.shared_experts.w2", moe_inter, hidden)
    return tensors


def _write_manifest_checkpoint(
    root: Path,
    *,
    layer_ids: list[int],
    rank: int,
    scale: float = 2.0,
    hidden: int = 512,
    hc_mult: int = 4,
    q_lora_rank: int = 128,
    kv_width: int = 64,
    n_groups: int = 8,
    heads_per_group: int = 2,
    head_dim: int = 64,
    o_lora_rank: int = 128,
    moe_inter: int = 576,
    seed: int = 1234,
    passes: int = 1,
    peft_transposed: bool = False,
    extra_manifest: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    tensors = _make_synthetic_weights(
        layer_ids=layer_ids,
        rank=rank,
        hidden=hidden,
        q_lora_rank=q_lora_rank,
        kv_width=kv_width,
        n_groups=n_groups,
        heads_per_group=heads_per_group,
        head_dim=head_dim,
        o_lora_rank=o_lora_rank,
        moe_inter=moe_inter,
        seed=seed,
        peft_transposed=peft_transposed,
    )
    st_path = root / "lora.safetensors"
    save_safetensors(tensors, str(st_path))
    manifest = {
        "format": FORMAT_SUSHI_V1,
        "passes": passes,
        "hidden": hidden,
        "hc_mult": hc_mult,
        "lora_rank": rank,
        "lora_scale": scale,
        "lora_round": "trainer",
        "delta_rms_match": False,
        "layers": layer_ids,
        "targets": ["wq_a", "wkv", "wq_b", "wo_b", "w2"],
        "lora_sha256": _sha256(st_path),
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def _write_sushi_core_coda_checkpoint(
    root: Path,
    *,
    core_range: tuple[int, int] = (30, 36),
    coda_layers: list[int] = [36, 37],
    rank: int = 8,
    scale: float = 2.0,
    hidden: int = 512,
    hc_mult: int = 4,
    seed: int = 77,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    core_ids = list(range(core_range[0], core_range[1]))
    core_tensors = _make_synthetic_weights(
        layer_ids=core_ids,
        rank=rank,
        hidden=hidden,
        q_lora_rank=128,
        kv_width=64,
        n_groups=8,
        heads_per_group=2,
        head_dim=64,
        o_lora_rank=128,
        moe_inter=576,
        seed=seed,
    )
    coda_tensors = _make_synthetic_weights(
        layer_ids=coda_layers,
        rank=rank,
        hidden=hidden,
        q_lora_rank=128,
        kv_width=64,
        n_groups=8,
        heads_per_group=2,
        head_dim=64,
        o_lora_rank=128,
        moe_inter=576,
        seed=seed + 1,
    )
    for sub_name, sub_ids, sub_tensors in (
        ("core", core_ids, core_tensors),
        ("coda", coda_layers, coda_tensors),
    ):
        sub_dir = root / sub_name
        sub_dir.mkdir(parents=True, exist_ok=True)
        st = sub_dir / "adapter.safetensors"
        save_safetensors(sub_tensors, str(st))
        sha = _sha256(st)
        cfg = {
            "rank": rank,
            "adapter_layers": sub_ids,
            "targets": ["wq_a", "wkv", "wq_b", "wo_b", "shexp_w2"],
            "adapter_sha256": sha,
        }
        (sub_dir / "adapter_config.json").write_text(
            json.dumps(cfg, indent=2), encoding="utf-8"
        )

    loop_meta = {
        "format": FORMAT_SUSHI_V1,
        "core": [core_range[0], core_range[1]],
        "coda": coda_layers,
        "passes": 2,
        "hidden": hidden,
        "hc_mult": hc_mult,
        "entry_rank": 64,
        "lora_rank": rank,
        "lora_scale": scale,
        "lora_round": "trainer",
        "delta_rms_match": False,
        "adapters": {
            "core": {
                "layers": core_ids,
                "targets": ["wq_a", "wkv", "wq_b", "wo_b", "shexp_w2"],
                "adapter_sha256": _sha256(root / "core" / "adapter.safetensors"),
            },
            "coda": {
                "layers": coda_layers,
                "targets": ["wq_a", "wkv", "wq_b", "wo_b", "shexp_w2"],
                "adapter_sha256": _sha256(root / "coda" / "adapter.safetensors"),
            },
        },
    }
    # Note: no entry.safetensors on disk — 1-pass loader must not require it!
    (root / "loop.json").write_text(
        json.dumps(loop_meta, indent=2), encoding="utf-8"
    )
    return root


def _build_mock_model(
    *,
    num_layers: int = 40,
    hidden: int = 512,
    q_lora_rank: int = 128,
    n_groups: int = 8,
    heads_per_group: int = 2,
    head_dim: int = 64,
    o_lora_rank: int = 128,
    moe_inter: int = 576,
    tp_rank: int = 0,
    tp_size: int = 1,
    attn_shard_rank: int | None = None,
    moe_shard_rank: int | None = None,
    ced_decoder_start: int | None = 20,
    start_layer: int = 0,
    end_layer: int | None = None,
) -> SimpleNamespace:
    eff_attn_rank = tp_rank if attn_shard_rank is None else attn_shard_rank
    eff_moe_rank = tp_rank if moe_shard_rank is None else moe_shard_rank

    padded_groups = (n_groups + tp_size - 1) // tp_size
    g0 = eff_attn_rank * padded_groups
    local_groups = max(0, min(n_groups - g0, padded_groups))

    # Block-32 padded MoE intermediate stride per rank (mirrors DeepseekV4MoE.trim_padded_moe)
    n_blocks_per_rank = ((moe_inter // 32) + tp_size - 1) // tp_size
    padded_inter_per_rank = n_blocks_per_rank * 32
    m0 = eff_moe_rank * padded_inter_per_rank
    real_inter_per_rank = max(0, min(moe_inter - m0, padded_inter_per_rank))

    layers = []
    dummy_param = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
    for lid in range(num_layers):
        attn = SimpleNamespace(
            layer_id=lid,
            _attn_shard_rank=eff_attn_rank,
            n_groups=n_groups,
            _padded_local_groups=padded_groups,
            n_local_groups=local_groups,
            _heads_per_group=heads_per_group,
            n_local_heads=local_groups * heads_per_group,
            head_dim=head_dim,
            q_lora_rank=q_lora_rank,
            o_lora_rank=o_lora_rank,
            _lora_1pass=None,
        )
        act_fn = SimpleNamespace(forward_mxfp8=lambda gu: gu)
        down_proj = SimpleNamespace(
            input_size_per_partition=real_inter_per_rank,
            tilelang_mxfp8_input=True,
            reduce_results=False,
            tp_size=tp_size,
        )
        shexp = SimpleNamespace(
            act_fn=act_fn,
            down_proj=down_proj,
            _lora_1pass=None,
        )
        ffn = SimpleNamespace(
            _moe_shard_rank=eff_moe_rank,
            n_shared_experts=1,
            padded_intermediate_per_rank=padded_inter_per_rank,
            real_intermediate_per_rank=real_inter_per_rank,
            shared_experts=shexp,
        )
        layers.append(SimpleNamespace(attn=attn, ffn=ffn, _lora_1pass=None))

    return SimpleNamespace(
        layers=layers,
        start_layer=start_layer,
        end_layer=num_layers if end_layer is None else end_layer,
        ced_decoder_start=ced_decoder_start,
        parameters=lambda: iter((dummy_param,)),
    )


class _FakeModelStateHost:
    """Lightweight host exercising DeepseekV41ModelState's 0024 CUDA graph methods
    without requiring vLLM C++/CUDA runtime packages on macOS CPU."""

    _STEERED_SECONDARY_TOKENS = frozenset(
        (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192)
    )

    def __init__(
        self,
        *,
        lora_1pass: LoRA1PassRuntime | None,
        lora_has_local_layers: bool = True,
        steering: object | None = None,
        steering_has_local_layers: bool = True,
    ) -> None:
        self.lora_1pass = lora_1pass
        self._lora_has_local_layers = lora_has_local_layers
        self._lora_req_adapter_ids: dict[str, int] = {}
        self.steering = steering
        self._steering_has_local_layers = steering_has_local_layers
        self._steered_req_ids: set[str] = set()
        self.single_request_prefill_cudagraph_tokens = 4096
        self._ced_prompt_logprobs: set[str] = set()
        self._ced_recovery_prompt_end: dict[str, int] = {}


# Bind the exact methods from model_state.py's source AST onto _FakeModelStateHost
# so we test the real DeepseekV41ModelState logic without importing vllm.
def _attach_model_state_methods() -> None:
    src_path = PKG_SRC / "spark_ds41" / "model" / "model_state.py"
    source = src_path.read_text(encoding="utf-8")
    wanted = {
        "can_use_single_request_prefill_graph",
        "_cudagraph_case_table",
        "cudagraph_capture_cases",
        "filter_secondary_cudagraph_sizes",
        "cudagraph_capture_hook",
        "reset_cudagraph_capture_hook",
        "cudagraph_dispatch_case",
    }
    import ast

    tree = ast.parse(source, filename=str(src_path))
    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41ModelState"
    )
    extracted_nodes = [
        item
        for item in cls_node.body
        if isinstance(item, ast.FunctionDef) and item.name in wanted
    ]
    mod_ast = ast.Module(
        body=[
            ast.ImportFrom(module="typing", names=[ast.alias(name="Any")], level=0),
            ast.ClassDef(
                name="_Extracted",
                bases=[],
                keywords=[],
                body=extracted_nodes,
                decorator_list=[],
            ),
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(mod_ast)
    ns: dict[str, object] = {}
    exec(compile(mod_ast, str(src_path), "exec"), ns)
    extracted_cls = ns["_Extracted"]
    for name in wanted:
        setattr(_FakeModelStateHost, name, extracted_cls.__dict__[name])


_attach_model_state_methods()


class TestLoRA1PassLoaderAndPadding(unittest.TestCase):
    def setUp(self) -> None:
        cluster_features._ACTIVE_ADDITIONAL_CONFIG = None

    def test_checkpoint_formats_sha256_and_fail_closed_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pico_dir = _write_manifest_checkpoint(
                root / "erc1-pico",
                layer_ids=list(range(30, 38)),
                rank=8,
                scale=2.0,
                seed=11,
            )
            pico = load_lora_1pass_adapter(pico_dir)
            self.assertEqual(pico.lora_rank, 8)
            self.assertEqual(pico.padded_rank, 16)
            self.assertEqual(pico.lora_scale, 2.0)
            self.assertEqual(pico.layer_ids, tuple(range(30, 38)))
            self.assertEqual(
                pico.target_names(), ("w2", "wkv", "wo_b", "wq_a", "wq_b")
            )

            # PEFT transposed (.lora_A.weight / .lora_B.weight) must produce identical tensors
            pico_peft_dir = _write_manifest_checkpoint(
                root / "erc1-pico-peft",
                layer_ids=list(range(30, 38)),
                rank=8,
                scale=2.0,
                seed=11,
                peft_transposed=True,
            )
            pico_peft = load_lora_1pass_adapter(pico_peft_dir)
            self.assertEqual(pico.content_sha256, pico_peft.content_sha256)

            # Sushi core/ + coda/ loop.json without entry.safetensors
            sushi_dir = _write_sushi_core_coda_checkpoint(
                root / "erc1-sushi",
                core_range=(30, 36),
                coda_layers=[36, 37],
                rank=8,
            )
            sushi = load_lora_1pass_adapter(sushi_dir)
            self.assertEqual(sushi.layer_ids, tuple(range(30, 38)))
            self.assertEqual(sushi.lora_rank, 8)
            self.assertEqual(sushi.padded_rank, 16)

            # Reject passes=2 when allow_multi_pass_1pass=False
            with self.assertRaisesRegex(ValueError, "passes=2"):
                load_lora_1pass_adapter(sushi_dir, allow_multi_pass_1pass=False)

            # CLI validator passes on valid decoder layers > ced_decoder_start=20
            lora_cli_main(
                [
                    str(pico_dir),
                    "--num-layers",
                    "40",
                    "--hidden-size",
                    "512",
                    "--hc-mult",
                    "4",
                    "--ced-decoder-start",
                    "20",
                ]
            )

            # Corrupt SHA-256 must fail closed
            bad_sha_dir = _write_manifest_checkpoint(
                root / "bad-sha",
                layer_ids=[30, 31],
                rank=8,
                extra_manifest={"lora_sha256": "0" * 64},
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_lora_1pass_adapter(bad_sha_dir)

            # delta_rms_match=True must fail closed
            bad_rms_dir = _write_manifest_checkpoint(
                root / "bad-rms",
                layer_ids=[30, 31],
                rank=8,
                extra_manifest={"delta_rms_match": True},
            )
            with self.assertRaisesRegex(ValueError, "delta_rms_match=True"):
                load_lora_1pass_adapter(bad_rms_dir)

            # Unsupported target (wo_a / w1) must fail closed
            bad_tgt_dir = _write_manifest_checkpoint(
                root / "bad-tgt",
                layer_ids=[30],
                rank=8,
                extra_manifest={"targets": ["wq_a", "wo_a"]},
            )
            with self.assertRaisesRegex(ValueError, "unsupported 1-pass LoRA target"):
                load_lora_1pass_adapter(bad_tgt_dir)

    def test_sm121_rank16_zero_padding_is_0ulp_lossless_for_r8_and_r4(self) -> None:
        self.assertEqual(align_lora_rank(8), 16)
        self.assertEqual(align_lora_rank(16), 16)
        self.assertEqual(align_lora_rank(24), 32)
        self.assertEqual(align_lora_rank(32), 32)

        gen = torch.Generator().manual_seed(99)
        for r in (4, 8):
            k, n = 512, 256
            x = torch.randn((19, k), generator=gen, dtype=torch.bfloat16)
            a = torch.randn((k, r), generator=gen, dtype=torch.bfloat16)
            b = torch.randn((r, n), generator=gen, dtype=torch.bfloat16)
            a_pad, b_pad = pad_lora_pair(a, b, multiple=16)
            self.assertEqual(a_pad.shape, (k, 16))
            self.assertEqual(b_pad.shape, (16, n))
            self.assertTrue(torch.all(a_pad[:, r:] == 0))
            self.assertTrue(torch.all(b_pad[r:, :] == 0))

            row_ids = torch.tensor(
                [1, 0, 1, 2, 1] * 3 + [0, 1, 0, 1], dtype=torch.int32
            )
            base = torch.randn((19, n), generator=gen, dtype=torch.bfloat16)

            # Exact unpadded r-dim reference with identical split-K and BF16 mid-cast
            out_padded = base.clone()
            lora_bf16_add_inplace(x, a_pad, b_pad, row_ids, 1, out_padded, split_k=1)

            out_ref = base.clone()
            for row in range(19):
                if int(row_ids[row].item()) == 1:
                    mid = (x[row].float() @ a.float()).to(torch.bfloat16).float()
                    dl = mid @ b.float()
                    out_ref[row] = (out_ref[row].float() + dl).to(torch.bfloat16)

            self.assertTrue(
                torch.equal(
                    out_padded.view(torch.uint16), out_ref.view(torch.uint16)
                ),
                f"Rank-{r} -> 16 padding differed from unpadded reference",
            )

            # Also verify MXFP8 path for r=8 -> 16
            xq, xs = encode_mxfp8_cpu(x)
            x_deq = _cpu_decode_mxfp8_to_bf16(xq, xs)
            out_mxfp8 = base.clone()
            lora_mxfp8_add_inplace(
                xq, xs, 19, a_pad, b_pad, row_ids, 1, out_mxfp8, split_k=1
            )
            out_mxfp8_ref = base.clone()
            for row in range(19):
                if int(row_ids[row].item()) == 1:
                    mid = (x_deq[row].float() @ a.float()).to(torch.bfloat16).float()
                    dl = mid @ b.float()
                    out_mxfp8_ref[row] = (out_mxfp8_ref[row].float() + dl).to(
                        torch.bfloat16
                    )
            self.assertTrue(
                torch.equal(
                    out_mxfp8.view(torch.uint16),
                    out_mxfp8_ref.view(torch.uint16),
                )
            )


class TestLoRA1PassTPShardingAndMultiAdapter(unittest.TestCase):
    def setUp(self) -> None:
        cluster_features._ACTIVE_ADDITIONAL_CONFIG = None

    def test_tp_sharding_equivalence_across_tp1_2_3_4_5_7_8_and_erc1_arms(self) -> None:
        hidden = 512
        q_lora_rank = 128
        kv_width = 64
        n_groups = 8
        heads_per_group = 2
        head_dim = 64
        o_lora_rank = 128
        moe_inter = 576  # 18 block-32 tiles: uneven across TP=3 (checked too), TP=5, TP=7, TP=8

        arms = (
            ("erc1-pico", 8, [30]),
            ("erc1-nano", 16, [30]),
            ("erc1-tiny", 32, [30]),
            ("erc1-deep", 16, [24, 30]),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loaded_arms = []
            for idx, (name, rank, lids) in enumerate(arms):
                p = _write_manifest_checkpoint(
                    root / name,
                    layer_ids=lids,
                    rank=rank,
                    scale=2.0,
                    hidden=hidden,
                    q_lora_rank=q_lora_rank,
                    kv_width=kv_width,
                    n_groups=n_groups,
                    heads_per_group=heads_per_group,
                    head_dim=head_dim,
                    o_lora_rank=o_lora_rank,
                    moe_inter=moe_inter,
                    seed=500 + idx,
                )
                loaded_arms.append((name, load_lora_1pass_adapter(p)))

            gen = torch.Generator().manual_seed(2026)
            m = 11
            x = torch.randn((m, hidden), generator=gen, dtype=torch.bfloat16)
            qr = torch.randn((m, q_lora_rank), generator=gen, dtype=torch.bfloat16)
            o_full = torch.randn(
                (m, n_groups * o_lora_rank), generator=gen, dtype=torch.bfloat16
            )
            act_full = torch.randn(
                (m, moe_inter), generator=gen, dtype=torch.bfloat16
            )
            oq_full, os_full = encode_mxfp8_cpu(o_full)
            aq_full, as_full = encode_mxfp8_cpu(act_full)
            row_ids = torch.tensor(
                [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1], dtype=torch.int32
            )

            for arm_name, adapter in loaded_arms:
                lid = 30
                spec = cluster_features.LoRA1PassAdapterSpec(
                    served_model_name=arm_name, path=adapter.path
                )

                # Reference TP=1 unsharded delta
                m1 = _build_mock_model(
                    hidden=hidden,
                    q_lora_rank=q_lora_rank,
                    n_groups=n_groups,
                    heads_per_group=heads_per_group,
                    head_dim=head_dim,
                    o_lora_rank=o_lora_rank,
                    moe_inter=moe_inter,
                    tp_rank=0,
                    tp_size=1,
                )
                rt1 = LoRA1PassRuntime(
                    (spec,),
                    (adapter,),
                    num_layers=40,
                    hidden_size=hidden,
                    hc_mult=4,
                    max_tokens=32,
                )
                rt1.bind_to_model(m1, tp_rank=0, tp_size=1)
                rt1.rows[:m].copy_(row_ids)
                rt1.step_active_ids = (1,)
                disp1 = rt1.layer_dispatchers[lid]

                ref_qr_kv = torch.zeros(
                    (m, q_lora_rank + kv_width), dtype=torch.bfloat16
                )
                disp1.apply_wqa_wkv(x, ref_qr_kv, q_lora_rank)

                ref_q = torch.zeros(
                    (m, n_groups * heads_per_group * head_dim), dtype=torch.bfloat16
                )
                disp1.apply_wq_b(qr, ref_q)

                # Use split_k=1 when comparing row-sharded FP32 TP sum vs unsharded
                # and also run default split_k to confirm tight BF16 precision.
                ref_wo = torch.zeros((m, hidden), dtype=torch.bfloat16)
                disp1.apply_wo_b_mxfp8(oq_full, os_full, m, ref_wo)

                ref_w2 = torch.zeros((m, hidden), dtype=torch.bfloat16)
                disp1.apply_w2_mxfp8(aq_full, as_full, m, ref_w2)

                for tp_size in (1, 2, 3, 4, 5, 7, 8):
                    q_shards: dict[int, torch.Tensor] = {}
                    wo_sum = torch.zeros((m, hidden), dtype=torch.float32)
                    w2_sum = torch.zeros((m, hidden), dtype=torch.float32)

                    for tp_rank in range(tp_size):
                        # Explicitly rotate _attn_shard_rank != _moe_shard_rank on TP=3 triangle!
                        if tp_size == 3:
                            attn_sr = (tp_rank + 1) % 3
                            moe_sr = (tp_rank + 2) % 3
                        else:
                            attn_sr = tp_rank
                            moe_sr = (tp_size - 1 - tp_rank)

                        mt = _build_mock_model(
                            hidden=hidden,
                            q_lora_rank=q_lora_rank,
                            n_groups=n_groups,
                            heads_per_group=heads_per_group,
                            head_dim=head_dim,
                            o_lora_rank=o_lora_rank,
                            moe_inter=moe_inter,
                            tp_rank=tp_rank,
                            tp_size=tp_size,
                            attn_shard_rank=attn_sr,
                            moe_shard_rank=moe_sr,
                        )
                        rtt = LoRA1PassRuntime(
                            (spec,),
                            (adapter,),
                            num_layers=40,
                            hidden_size=hidden,
                            hc_mult=4,
                            max_tokens=32,
                        )
                        rtt.bind_to_model(mt, tp_rank=tp_rank, tp_size=tp_size)
                        rtt.rows[:m].copy_(row_ids)
                        rtt.step_active_ids = (1,)
                        dispt = rtt.layer_dispatchers[lid]

                        # 1. Replicated wqakv must be 0-ULP bit-identical on EVERY rank
                        # (including 0-head trailing ranks on TP=5, 7 for DSA indexer!)
                        rank_qr_kv = torch.zeros_like(ref_qr_kv)
                        dispt.apply_wqa_wkv(x, rank_qr_kv, q_lora_rank)
                        self.assertTrue(
                            torch.equal(
                                rank_qr_kv.view(torch.uint16),
                                ref_qr_kv.view(torch.uint16),
                            ),
                            f"{arm_name} TP={tp_size} rank={tp_rank} wqakv mismatch",
                        )

                        # 2. Column-sharded wq_b & row-sharded wo_b by _attn_shard_rank
                        attn_mod = mt.layers[lid].attn
                        padded_g = attn_mod._padded_local_groups
                        local_g = attn_mod.n_local_groups
                        if local_g > 0:
                            q_width = local_g * heads_per_group * head_dim
                            rank_q = torch.zeros((m, q_width), dtype=torch.bfloat16)
                            dispt.apply_wq_b(qr, rank_q)
                            q_shards[attn_sr] = rank_q

                            o0 = attn_sr * padded_g * o_lora_rank
                            o1 = o0 + local_g * o_lora_rank
                            oq_part = oq_full[:, o0:o1].contiguous()
                            os_part = os_full[:, o0 // 32 : o1 // 32].contiguous()
                            rank_wo = torch.zeros((m, hidden), dtype=torch.bfloat16)
                            dispt.apply_wo_b_mxfp8(oq_part, os_part, m, rank_wo)
                            wo_sum += rank_wo.float()

                        # 3. Row-sharded w2 by _moe_shard_rank with padded_intermediate_per_rank
                        ffn_mod = mt.layers[lid].ffn
                        real_inter = ffn_mod.real_intermediate_per_rank
                        padded_inter = ffn_mod.padded_intermediate_per_rank
                        if real_inter > 0:
                            i0 = moe_sr * padded_inter
                            i1 = i0 + real_inter
                            aq_part = aq_full[:, i0:i1].contiguous()
                            as_part = as_full[:, i0 // 32 : i1 // 32].contiguous()
                            rank_w2 = torch.zeros((m, hidden), dtype=torch.bfloat16)
                            dispt.apply_w2_mxfp8(aq_part, as_part, m, rank_w2)
                            w2_sum += rank_w2.float()

                    # Reassemble wq_b in logical shard order: 0-ULP bit-identical!
                    q_cat = torch.cat(
                        [q_shards[sr] for sr in sorted(q_shards)], dim=1
                    )
                    self.assertTrue(
                        torch.equal(
                            q_cat.view(torch.uint16), ref_q.view(torch.uint16)
                        ),
                        f"{arm_name} TP={tp_size} wq_b concat mismatch",
                    )

                    # Stock (row_id == 0) rows in wo_sum and w2_sum must be identically 0.0!
                    stock_mask = row_ids == 0
                    self.assertEqual(float(wo_sum[stock_mask].abs().max().item()), 0.0)
                    self.assertEqual(float(w2_sum[stock_mask].abs().max().item()), 0.0)

                    # Summed row-parallel BF16 partials match TP=1 within BF16 rounding tolerance
                    torch.testing.assert_close(
                        wo_sum.to(torch.bfloat16),
                        ref_wo,
                        rtol=1.6e-2,
                        atol=1.6e-2,
                        msg=f"{arm_name} TP={tp_size} wo_b sum mismatch",
                    )
                    torch.testing.assert_close(
                        w2_sum.to(torch.bfloat16),
                        ref_w2,
                        rtol=1.6e-2,
                        atol=1.6e-2,
                        msg=f"{arm_name} TP={tp_size} w2 sum mismatch",
                    )

    def test_full_ds41_tp3_4arm_memory_budget_under_64_mib(self) -> None:
        """Verify full 5120-dim DeepSeek-V4.1-Flash TP=3 resident memory for all 4 ERC1
        arms simultaneously (Pico + Nano + Tiny + Deep = 47.85M unsharded params,
        with replicated stacked wqakv and r=8->16 padding) is exact (56.53 MiB on
        3-group shards, 50.81 MiB on 2-group shard; < 0.06 GiB vs 2.66 GiB in #1357)."""
        hidden = 5120
        q_lora = 1280
        kv_w = 512
        n_groups = 8
        hpg = 8
        hdim = 512
        o_lora = 1024
        moe_inter = 2304

        def make_empty_adapter(lids: list[int], r: int, path: str):
            layers = {}
            for lid in lids:
                layers[lid] = LayerLoRA(
                    wq_a=(torch.zeros(hidden, r), torch.zeros(r, q_lora)),
                    wkv=(torch.zeros(hidden, r), torch.zeros(r, kv_w)),
                    wq_b=(torch.zeros(q_lora, r), torch.zeros(r, n_groups * hpg * hdim)),
                    wo_b=(torch.zeros(n_groups * o_lora, r), torch.zeros(r, hidden)),
                    w2=(torch.zeros(moe_inter, r), torch.zeros(r, hidden)),
                )
            from spark_ds41.model.lora_1pass import LoadedLoRA1PassAdapter

            return LoadedLoRA1PassAdapter(
                path=path,
                hidden_size=hidden,
                hc_mult=4,
                lora_rank=r,
                padded_rank=align_lora_rank(r),
                lora_scale=2.0,
                passes=1,
                layers=layers,
                content_sha256="a" * 64,
            )

        specs = (
            cluster_features.LoRA1PassAdapterSpec("ds41-erc1-pico", "/p"),
            cluster_features.LoRA1PassAdapterSpec("ds41-erc1-nano", "/n"),
            cluster_features.LoRA1PassAdapterSpec("ds41-erc1-tiny", "/t"),
            cluster_features.LoRA1PassAdapterSpec("ds41-erc1-deep", "/d"),
        )
        loaded = (
            make_empty_adapter(list(range(30, 38)), 8, "/p"),
            make_empty_adapter(list(range(30, 38)), 16, "/n"),
            make_empty_adapter(list(range(30, 38)), 32, "/t"),
            make_empty_adapter(list(range(24, 38)), 16, "/d"),
        )
        model_tp3 = _build_mock_model(
            hidden=hidden,
            q_lora_rank=q_lora,
            n_groups=n_groups,
            heads_per_group=hpg,
            head_dim=hdim,
            o_lora_rank=o_lora,
            moe_inter=moe_inter,
            tp_rank=0,
            tp_size=3,
        )
        rt = LoRA1PassRuntime(
            specs,
            loaded,
            num_layers=40,
            hidden_size=hidden,
            hc_mult=4,
            max_tokens=4096,
        )
        rt.bind_to_model(model_tp3, tp_rank=0, tp_size=3)
        mib_shard0 = rt.total_resident_bytes() / (1024.0 * 1024.0)
        self.assertAlmostEqual(mib_shard0, 56.53125, places=5)
        self.assertLess(mib_shard0, 64.0)

        model_tp3_r2 = _build_mock_model(
            hidden=hidden,
            q_lora_rank=q_lora,
            n_groups=n_groups,
            heads_per_group=hpg,
            head_dim=hdim,
            o_lora_rank=o_lora,
            moe_inter=moe_inter,
            tp_rank=2,
            tp_size=3,
        )
        rt_r2 = LoRA1PassRuntime(
            specs,
            (
                make_empty_adapter(list(range(30, 38)), 8, "/p"),
                make_empty_adapter(list(range(30, 38)), 16, "/n"),
                make_empty_adapter(list(range(30, 38)), 32, "/t"),
                make_empty_adapter(list(range(24, 38)), 16, "/d"),
            ),
            num_layers=40,
            hidden_size=hidden,
            hc_mult=4,
            max_tokens=4096,
        )
        rt_r2.bind_to_model(model_tp3_r2, tp_rank=2, tp_size=3)
        mib_shard2 = rt_r2.total_resident_bytes() / (1024.0 * 1024.0)
        self.assertLess(mib_shard2, mib_shard0)

    def test_mixed_batch_4adapter_and_stock_0ulp_isolation_with_nan_padding(self) -> None:
        hidden = 256
        q_lora = 64
        kv_w = 64
        n_groups = 4
        hpg = 2
        hdim = 32
        o_lora = 64
        moe_inter = 256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm_defs = (
                ("deepseek-v4.1-flash-erc1-pico", 8, list(range(30, 38)), 101),
                ("deepseek-v4.1-flash-erc1-nano", 16, list(range(30, 38)), 102),
                ("deepseek-v4.1-flash-erc1-tiny", 32, list(range(30, 38)), 103),
                ("deepseek-v4.1-flash-erc1-deep", 16, list(range(24, 38)), 104),
            )
            adapter_cfgs = []
            for alias, rank, lids, seed in arm_defs:
                d = _write_manifest_checkpoint(
                    root / alias,
                    layer_ids=lids,
                    rank=rank,
                    scale=2.0,
                    hidden=hidden,
                    q_lora_rank=q_lora,
                    kv_width=kv_w,
                    n_groups=n_groups,
                    heads_per_group=hpg,
                    head_dim=hdim,
                    o_lora_rank=o_lora,
                    moe_inter=moe_inter,
                    seed=seed,
                )
                adapter_cfgs.append({"served_model_name": alias, "path": str(d)})

            vllm_cfg = SimpleNamespace(
                additional_config={"lora_1pass": {"adapters": adapter_cfgs}}
            )
            rt = create_lora_1pass_runtime(
                vllm_cfg,
                num_layers=40,
                hidden_size=hidden,
                hc_mult=4,
                max_tokens=64,
            )
            self.assertIsNotNone(rt)
            assert rt is not None
            mock_model = _build_mock_model(
                hidden=hidden,
                q_lora_rank=q_lora,
                n_groups=n_groups,
                heads_per_group=hpg,
                head_dim=hdim,
                o_lora_rank=o_lora,
                moe_inter=moe_inter,
                tp_rank=0,
                tp_size=1,
            )
            rt.bind_to_model(mock_model, tp_rank=0, tp_size=1)

            # 20 rows spanning 2 BLOCK_M=16 tiles, mixing Stock (0) + Pico (1) + Nano (2) + Tiny (3) + Deep (4)
            row_ids = torch.tensor(
                [0, 1, 3, 0, 4, 2, 0, 1, 4, 3, 2, 0, 1, 4, 0, 3, 0, 4, 1, 2],
                dtype=torch.int32,
            )
            m = int(row_ids.shape[0])
            gen = torch.Generator().manual_seed(888)
            x = torch.randn((m, hidden), generator=gen, dtype=torch.bfloat16)
            # Inject NaN into a Stock/padding row inside tile 0 to verify tile sanitization!
            x_poisoned = x.clone()
            x_poisoned[6, :] = float("nan")

            qr = torch.randn((m, q_lora), generator=gen, dtype=torch.bfloat16)
            o_in = torch.randn(
                (m, n_groups * o_lora), generator=gen, dtype=torch.bfloat16
            )
            act_in = torch.randn((m, moe_inter), generator=gen, dtype=torch.bfloat16)
            oq, os_ = encode_mxfp8_cpu(o_in)
            aq, as_ = encode_mxfp8_cpu(act_in)

            base_qr_kv = torch.randn(
                (m, q_lora + kv_w), generator=gen, dtype=torch.bfloat16
            )
            base_q = torch.randn(
                (m, n_groups * hpg * hdim), generator=gen, dtype=torch.bfloat16
            )
            base_wo = torch.randn((m, hidden), generator=gen, dtype=torch.bfloat16)
            base_w2 = torch.randn((m, hidden), generator=gen, dtype=torch.bfloat16)

            # 1. Stock-only batch (step_active_ids == ()) launches ZERO kernels!
            rt.step_active_ids = ()
            rt.rows[:m].zero_()
            disp32 = rt.layer_dispatchers[32]
            self.assertFalse(disp32.is_active())
            self.assertFalse(disp32.should_launch_wqa_wkv())
            self.assertFalse(disp32.has_active_wq_b())
            self.assertFalse(disp32.has_active_wo_b())
            self.assertFalse(disp32.has_active_w2())

            # 2. Compute standalone homogeneous outputs for each adapter k in 1..4 on L25 and L32
            standalone_L25: dict[int, tuple[torch.Tensor, ...]] = {}
            standalone_L32: dict[int, tuple[torch.Tensor, ...]] = {}
            for aid in (1, 2, 3, 4):
                rt.rows[:m].fill_(aid)
                rt.step_active_ids = (aid,)
                for lid, store in ((25, standalone_L25), (32, standalone_L32)):
                    disp = rt.layer_dispatchers[lid]
                    c_qr_kv = base_qr_kv.clone()
                    c_q = base_q.clone()
                    c_wo = base_wo.clone()
                    c_w2 = base_w2.clone()
                    disp.apply_wqa_wkv(x, c_qr_kv, q_lora)
                    disp.apply_wq_b(qr, c_q)
                    disp.apply_wo_b_mxfp8(oq, os_, m, c_wo)
                    disp.apply_w2_mxfp8(aq, as_, m, c_w2)
                    store[aid] = (c_qr_kv, c_q, c_wo, c_w2)

            # 3. Mixed batch across all 5 classes (0..4) simultaneously!
            rt.rows[:m].copy_(row_ids)
            rt.step_active_ids = (1, 2, 3, 4)

            for lid, store in ((25, standalone_L25), (32, standalone_L32)):
                disp = rt.layer_dispatchers[lid]
                mix_qr_kv = base_qr_kv.clone()
                mix_q = base_q.clone()
                mix_wo = base_wo.clone()
                mix_w2 = base_w2.clone()

                disp.apply_wqa_wkv(x_poisoned, mix_qr_kv, q_lora)
                disp.apply_wq_b(qr, mix_q)
                disp.apply_wo_b_mxfp8(oq, os_, m, mix_wo)
                disp.apply_w2_mxfp8(aq, as_, m, mix_w2)

                for r in range(m):
                    aid = int(row_ids[r].item())
                    # On L25, only Deep (aid == 4) covers the layer; Pico/Nano/Tiny (1..3) and Stock (0) must stay untouched!
                    if aid == 0 or (lid == 25 and aid != 4):
                        exp_qr_kv, exp_q, exp_wo, exp_w2 = (
                            base_qr_kv[r],
                            base_q[r],
                            base_wo[r],
                            base_w2[r],
                        )
                    else:
                        exp_qr_kv, exp_q, exp_wo, exp_w2 = (
                            t[r] for t in store[aid]
                        )
                        # Confirm adapter actually changed the row from stock!
                        self.assertFalse(
                            torch.equal(
                                mix_wo[r].view(torch.uint16),
                                base_wo[r].view(torch.uint16),
                            )
                        )

                    for actual, expected, site in (
                        (mix_qr_kv[r], exp_qr_kv, "wqakv"),
                        (mix_q[r], exp_q, "wq_b"),
                        (mix_wo[r], exp_wo, "wo_b"),
                        (mix_w2[r], exp_w2, "w2"),
                    ):
                        self.assertTrue(
                            torch.isfinite(actual).all(),
                            f"Non-finite value leaked into row {r} (aid={aid}) on L{lid}.{site}",
                        )
                        self.assertTrue(
                            torch.equal(
                                actual.view(torch.uint16),
                                expected.view(torch.uint16),
                            ),
                            f"0-ULP mismatch on L{lid}.{site} row {r} (aid={aid})",
                        )


class TestLoRA1PassCudaGraphsAndEndpoint(unittest.TestCase):
    def setUp(self) -> None:
        cluster_features._ACTIVE_ADDITIONAL_CONFIG = None

    def test_0024_cudagraph_cases_hooks_and_dispatch_transitions(self) -> None:
        # 1. Stock only -> [0]
        ms_stock = _FakeModelStateHost(lora_1pass=None)
        self.assertEqual(ms_stock.cudagraph_capture_cases, [0])
        self.assertEqual(
            ms_stock.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r1"])), 0
        )

        # Build a 4-adapter runtime
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = []
            loaded = []
            for idx, name in enumerate(("pico", "nano", "tiny", "deep"), start=1):
                d = _write_manifest_checkpoint(
                    root / name,
                    layer_ids=[30, 31],
                    rank=8 if idx == 1 else 16,
                    seed=idx,
                )
                specs.append(cluster_features.LoRA1PassAdapterSpec(name, str(d)))
                loaded.append(load_lora_1pass_adapter(d))

            # 2. Single-adapter case -> [0, 1]
            rt1 = LoRA1PassRuntime(
                (specs[0],),
                (loaded[0],),
                num_layers=40,
                hidden_size=512,
                hc_mult=4,
                max_tokens=64,
            )
            ms1 = _FakeModelStateHost(lora_1pass=rt1)
            self.assertEqual(ms1.cudagraph_capture_cases, [0, 1])
            ms1._lora_req_adapter_ids = {"req_pico": 1}
            self.assertEqual(
                ms1.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req_stock"])), 0
            )
            self.assertEqual(
                ms1.cudagraph_dispatch_case(SimpleNamespace(req_ids=["req_pico"])), 1
            )
            # {Stock, Pico} mixed batch still uses Case 1 (Pico single-adapter graph)!
            self.assertEqual(
                ms1.cudagraph_dispatch_case(
                    SimpleNamespace(req_ids=["req_stock", "req_pico"])
                ),
                1,
            )

            # 3. 4-adapter runtime -> [0, 1, 2, 3, 4, 5] (5 = multi-adapter mixed batch)
            rt4 = LoRA1PassRuntime(
                tuple(specs),
                tuple(loaded),
                num_layers=40,
                hidden_size=512,
                hc_mult=4,
                max_tokens=64,
            )
            ms4 = _FakeModelStateHost(lora_1pass=rt4)
            self.assertEqual(ms4.cudagraph_capture_cases, [0, 1, 2, 3, 4, 5])

            # Secondary graph ladder filtering: case 0 keeps all sizes, case >= 1 filters
            full_ladder = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 40, 48]
            self.assertEqual(
                ms4.filter_secondary_cudagraph_sizes(full_ladder, 0), full_ladder
            )
            filtered = ms4.filter_secondary_cudagraph_sizes(full_ladder, 3)
            self.assertEqual(filtered, [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48])

            # Capture hook transitions
            ms4.cudagraph_capture_hook(0, 1, 6)
            self.assertEqual(rt4.capture_active_ids, ())
            self.assertFalse(rt4.is_step_active())

            ms4.cudagraph_capture_hook(3, 1, 6)
            self.assertEqual(rt4.capture_active_ids, (3,))
            self.assertEqual(rt4.effective_active_ids(), (3,))

            ms4.cudagraph_capture_hook(5, 2, 12)
            self.assertEqual(rt4.capture_active_ids, (1, 2, 3, 4))
            self.assertEqual(rt4.effective_active_ids(), (1, 2, 3, 4))

            ms4.reset_cudagraph_capture_hook()
            self.assertIsNone(rt4.capture_active_ids)

            # Dispatch transitions
            ms4._lora_req_adapter_ids = {
                "r_pico": 1,
                "r_nano": 2,
                "r_tiny": 3,
                "r_deep": 4,
            }
            self.assertEqual(
                ms4.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r_stock1", "r_stock2"])),
                0,
            )
            for expected_case, rid in (
                (1, "r_pico"),
                (2, "r_nano"),
                (3, "r_tiny"),
                (4, "r_deep"),
            ):
                self.assertEqual(
                    ms4.cudagraph_dispatch_case(SimpleNamespace(req_ids=[rid])),
                    expected_case,
                )
                self.assertEqual(
                    ms4.cudagraph_dispatch_case(
                        SimpleNamespace(req_ids=["r_stock1", rid])
                    ),
                    expected_case,
                )
            # Multi-adapter mixed batches -> case 5
            self.assertEqual(
                ms4.cudagraph_dispatch_case(
                    SimpleNamespace(req_ids=["r_pico", "r_tiny"])
                ),
                5,
            )
            self.assertEqual(
                ms4.cudagraph_dispatch_case(
                    SimpleNamespace(req_ids=["r_stock1", "r_nano", "r_deep"])
                ),
                5,
            )

            # Single-request 4096-token prefill graph must NOT replay on adapted requests
            self.assertTrue(
                ms4.can_use_single_request_prefill_graph(1, 4096, ["r_stock1"])
            )
            self.assertFalse(
                ms4.can_use_single_request_prefill_graph(1, 4096, ["r_pico"])
            )

            # PP Stage 0 (L0..19) with _lora_has_local_layers=False -> [0] only!
            ms_pp0 = _FakeModelStateHost(lora_1pass=rt4, lora_has_local_layers=False)
            self.assertEqual(ms_pp0.cudagraph_capture_cases, [0])
            ms_pp0._lora_req_adapter_ids = {"r_pico": 1}
            self.assertEqual(
                ms_pp0.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r_pico"])),
                0,
            )

            # 4. Coexistence with GLP steering -> 2 * 6 = 12 cases [0..11]
            fake_steer = SimpleNamespace(capture_enabled=None)
            ms_both = _FakeModelStateHost(lora_1pass=rt4, steering=fake_steer)
            ms_both._lora_req_adapter_ids = {"r_pico": 1, "r_tiny": 3}
            ms_both._steered_req_ids = {"r_glp"}
            self.assertEqual(ms_both.cudagraph_capture_cases, list(range(12)))
            self.assertEqual(
                ms_both.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r_stock"])),
                0,
            )
            self.assertEqual(
                ms_both.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r_pico"])),
                1,
            )
            self.assertEqual(
                ms_both.cudagraph_dispatch_case(SimpleNamespace(req_ids=["r_glp"])),
                6,
            )
            self.assertEqual(
                ms_both.cudagraph_dispatch_case(
                    SimpleNamespace(req_ids=["r_glp", "r_pico", "r_tiny"])
                ),
                11,
            )

    def test_endpoint_marking_spoof_clearing_and_distinct_block_hash_keys(self) -> None:
        vllm_cfg = SimpleNamespace(
            additional_config={
                "lora_1pass": {
                    "adapters": [
                        {
                            "served_model_name": "deepseek-v4.1-flash-erc1-pico",
                            "path": "/lora/pico",
                            "generation_defaults": {"temperature": 0.6, "top_p": 0.95},
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-erc1-nano",
                            "path": "/lora/nano",
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-erc1-tiny",
                            "path": "/lora/tiny",
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-erc1-deep",
                            "path": "/lora/deep",
                        },
                    ]
                }
            }
        )
        self.assertEqual(
            lora_endpoint.adapter_models(vllm_cfg),
            {
                "deepseek-v4.1-flash-erc1-pico": 1,
                "deepseek-v4.1-flash-erc1-nano": 2,
                "deepseek-v4.1-flash-erc1-tiny": 3,
                "deepseek-v4.1-flash-erc1-deep": 4,
            },
        )

        # Caller-forged mark on stock request must be stripped!
        spoofed = {
            lora_endpoint.EXTRA_ARGS_KEY: "deepseek-v4.1-flash-erc1-pico",
            "user_tag": "keep",
        }
        cleaned = lora_endpoint.mark(spoofed, "deepseek-v4.1-flash", vllm_cfg)
        self.assertEqual(cleaned, {"user_tag": "keep"})
        sp_stock = SimpleNamespace(extra_args=cleaned)
        self.assertFalse(lora_endpoint.is_marked(sp_stock))
        self.assertEqual(lora_endpoint.marked_adapter_id(sp_stock, vllm_cfg), 0)
        self.assertIsNone(lora_endpoint.block_hash_key(sp_stock))

        # Distinct block_hash_key across all 4 ERC1 aliases, GLP weightless, and stock
        seen_keys: set[object] = {
            None,
            ("weightless_steer",),
            "string_cache_salt",
            "deepseek-v4.1-flash-erc1-pico",
        }
        for expected_id, alias in enumerate(
            (
                "deepseek-v4.1-flash-erc1-pico",
                "deepseek-v4.1-flash-erc1-nano",
                "deepseek-v4.1-flash-erc1-tiny",
                "deepseek-v4.1-flash-erc1-deep",
            ),
            start=1,
        ):
            stamped = lora_endpoint.mark({"weightless_steer": True}, alias, vllm_cfg)
            self.assertIsNotNone(stamped)
            assert stamped is not None
            self.assertTrue(stamped["weightless_steer"])
            sp = SimpleNamespace(extra_args=stamped)
            self.assertTrue(lora_endpoint.is_marked(sp))
            self.assertEqual(
                lora_endpoint.marked_adapter_id(sp, vllm_cfg), expected_id
            )
            bh_key = lora_endpoint.block_hash_key(sp)
            self.assertEqual(bh_key, ("ds41_lora_1pass", alias))
            self.assertNotIn(bh_key, seen_keys)
            seen_keys.add(bh_key)

        # Per-adapter sampling defaults merge over base defaults only for matching alias
        base_defs = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
        self.assertEqual(
            lora_endpoint.sampling_defaults(
                "deepseek-v4.1-flash-erc1-pico", base_defs, vllm_cfg
            ),
            {"temperature": 0.6, "top_p": 0.95, "top_k": -1},
        )
        self.assertEqual(
            lora_endpoint.sampling_defaults(
                "deepseek-v4.1-flash-erc1-nano", base_defs, vllm_cfg
            ),
            base_defs,
        )
        self.assertEqual(
            lora_endpoint.sampling_defaults(
                "deepseek-v4.1-flash", base_defs, vllm_cfg
            ),
            base_defs,
        )


if __name__ == "__main__":
    unittest.main()
