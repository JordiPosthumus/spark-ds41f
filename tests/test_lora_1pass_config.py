# SPDX-License-Identifier: Apache-2.0
"""Configuration, recipe resolution, doctor check, and 0025 patch tests for lora_1pass."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PKG_SRC = ROOT / "packages" / "spark_ds41"
for entry in (str(ROOT), str(SCRIPTS), str(PKG_SRC)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import recipe as cluster_recipe
from spark_ds41 import cluster_features
from spark_ds41f import config as ds41f_config


def _read_cluster_recipe() -> dict:
    return json.loads((ROOT / "config" / "cluster.json").read_text(encoding="utf-8"))


class TestLoRA1PassRecipeAndDoctor(unittest.TestCase):
    def test_4adapter_erc1_overlay_resolution_and_zero_env_leakage(self) -> None:
        raw_recipe = _read_cluster_recipe()
        base_tp3 = cluster_recipe.resolve(raw_recipe, "tp3-triangle")
        self.assertNotIn("lora_1pass", base_tp3)

        rev = "a" * 40
        sha_pico = "1" * 64
        sha_nano = "2" * 64
        sha_tiny = "3" * 64
        sha_deep = "4" * 64

        arm = {
            "extends": "config/cluster.json",
            "set": {
                "lora_1pass": {
                    "adapters": [
                        {
                            "served_model_name": "deepseek-v4.1-flash-erc1-pico",
                            "repo": "jposthumus/erc1-adapters",
                            "revision": rev,
                            "subdir": "erc1-pico-r8",
                            "sha256": sha_pico,
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-erc1-nano",
                            "repo": "jposthumus/erc1-adapters",
                            "revision": rev,
                            "subdir": "erc1-nano-r16",
                            "sha256": sha_nano,
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-erc1-tiny",
                            "repo": "jposthumus/erc1-adapters",
                            "revision": rev,
                            "subdir": "erc1-tiny-r32",
                            "files": {"lora.safetensors": sha_tiny},
                            "scale": 2.0,
                            "generation_defaults": {"temperature": 0.6, "top_p": 0.95},
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-erc1-deep",
                            "host_path": "{home}/erc1/erc1-deep-l24-37",
                            "sha256": sha_deep,
                        },
                    ]
                }
            },
            "notes": "Single-boot 4-arm ERC1 interleaved benchmark profile.",
        }

        resolved = cluster_recipe.overlay(arm, base_tp3)

        # 1. Zero VLLM_DS41_* env vars emitted!
        leaked_env = [
            k for k in resolved["environment"] if k.startswith("VLLM_DS41_")
        ]
        self.assertEqual(leaked_env, [])

        # 2. Served model names ordered: stock first, then Pico, Nano, Tiny, Deep
        served = ds41f_config.served_model_names(resolved)
        self.assertEqual(
            served,
            [
                "deepseek-v4.1-flash",
                "deepseek-v4.1-flash-erc1-pico",
                "deepseek-v4.1-flash-erc1-nano",
                "deepseek-v4.1-flash-erc1-tiny",
                "deepseek-v4.1-flash-erc1-deep",
            ],
        )

        # 3. Container mounts: reuses existing /hub for repo adapters, adds 1 ro mount for host_path
        mounts = resolved["container"]["mounts"]
        self.assertFalse(any(m[1] == "/lora-hub" for m in mounts))
        host_mounts = [m for m in mounts if str(m[1]).startswith("/lora_1pass/")]
        self.assertEqual(
            host_mounts,
            [
                [
                    "{home}/erc1/erc1-deep-l24-37",
                    "/lora_1pass/3-deepseek-v4.1-flash-erc1-deep",
                    "ro",
                ]
            ],
        )

        # 4. --additional-config round-trips through cluster_features.get_lora_1pass_adapters
        args = resolved["serve_args"]
        self.assertIn("--additional-config", args)
        add_cfg = json.loads(args[args.index("--additional-config") + 1])
        specs = cluster_features.get_lora_1pass_adapters(
            SimpleNamespace(additional_config=add_cfg)
        )
        self.assertEqual(len(specs), 4)
        self.assertEqual(
            specs[0].path,
            f"/hub/models--jposthumus--erc1-adapters/snapshots/{rev}/erc1-pico-r8",
        )
        self.assertEqual(specs[2].scale_override, 2.0)
        self.assertEqual(
            specs[2].generation_defaults, {"temperature": 0.6, "top_p": 0.95}
        )
        self.assertEqual(
            specs[3].path, "/lora_1pass/3-deepseek-v4.1-flash-erc1-deep"
        )

        # 5. Doctor config validator reports 0 problems
        self.assertEqual(ds41f_config.lora_1pass_problems(resolved), [])

        # 6. without_lora_1pass and overlay unset return cleanly to stock
        stripped = cluster_recipe.without_lora_1pass(resolved)
        self.assertNotIn("lora_1pass", stripped)
        self.assertEqual(
            ds41f_config.served_model_names(stripped), ["deepseek-v4.1-flash"]
        )
        self.assertFalse(
            any(str(m[1]).startswith("/lora_1pass/") for m in stripped["container"]["mounts"])
        )
        stripped_add = json.loads(
            stripped["serve_args"][
                stripped["serve_args"].index("--additional-config") + 1
            ]
        )
        self.assertNotIn("lora_1pass", stripped_add)

        unset_arm = cluster_recipe.overlay(
            {"extends": "arm", "unset": ["lora_1pass"]}, resolved
        )
        self.assertEqual(
            ds41f_config.served_model_names(unset_arm), ["deepseek-v4.1-flash"]
        )

    def test_non_hub_model_mounts_lora_hub_and_rejects_collisions_and_raw_env(self) -> None:
        raw_recipe = _read_cluster_recipe()
        base_tp3 = cluster_recipe.resolve(raw_recipe, "tp3-triangle")

        # Switch to "v41-flash" (mounts /models + /blobs, NOT /hub) -> must mount /lora-hub ro!
        arm_v41 = cluster_recipe.overlay(
            {
                "extends": "config/cluster.json",
                "set": {
                    "model": "v41-flash",
                    "lora_1pass": [
                        {
                            "served_model_name": "deepseek-v4.1-flash-erc1-pico",
                            "repo": "jposthumus/erc1-adapters",
                            "revision": "b" * 40,
                        }
                    ],
                },
            },
            base_tp3,
        )
        self.assertIn(
            ["{home}/.cache/huggingface/hub", "/lora-hub", "ro"],
            arm_v41["container"]["mounts"],
        )

        # Collision with stock served_model_name must fail closed
        with self.assertRaisesRegex(SystemExit, "collides"):
            cluster_recipe.overlay(
                {
                    "extends": "config/cluster.json",
                    "set": {
                        "lora_1pass": [
                            {
                                "served_model_name": "deepseek-v4.1-flash",
                                "container_path": "/models/pico",
                            }
                        ]
                    },
                },
                base_tp3,
            )

        # Raw VLLM_DS41_LORA_1PASS env var conflicts with typed feature config
        with self.assertRaisesRegex(SystemExit, "VLLM_DS41_LORA_1PASS"):
            cluster_recipe.overlay(
                {
                    "extends": "config/cluster.json",
                    "set": {
                        "environment": {"VLLM_DS41_LORA_1PASS": "[]"},
                        "lora_1pass": [
                            {
                                "served_model_name": "deepseek-v4.1-flash-erc1-pico",
                                "container_path": "/models/pico",
                            }
                        ],
                    },
                },
                base_tp3,
            )

        # Doctor catches manual VLLM_DS41_LORA_1PASS or tampered served_model_name
        tampered = copy.deepcopy(arm_v41)
        tampered["environment"]["VLLM_DS41_LORA_1PASS"] = "[]"
        tampered["serve_args"].remove("deepseek-v4.1-flash-erc1-pico")
        probs = ds41f_config.lora_1pass_problems(tampered)
        self.assertEqual(len(probs), 2)

    def test_0025_vllm_patch_headers_hunks_and_candidate83_context(self) -> None:
        patch_path = (
            ROOT
            / "experiments"
            / "2026-12-14-erc1-1pass-lora"
            / "vllm"
            / "0025-Wire-1-pass-adapter-aliases-in-BaseServing.patch"
        )
        self.assertTrue(patch_path.is_file())
        text = patch_path.read_text(encoding="utf-8")

        for trailer in (
            "Upstream base:",
            "Rationale:",
            "Quality impact:",
            "Tests:",
            "Upstream status:",
        ):
            self.assertIn(trailer, text)

        # Verify every unified-diff hunk header @@ -old_s,old_n +new_s,new_n @@ has exact line counts!
        lines = text.splitlines()
        hunk_re = re.compile(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@")
        i = 0
        hunk_count = 0
        while i < len(lines):
            m = hunk_re.match(lines[i])
            if not m:
                i += 1
                continue
            hunk_count += 1
            want_old, want_new = int(m.group(2)), int(m.group(4))
            got_old = got_new = 0
            i += 1
            while i < len(lines) and not lines[i].startswith(("@@ ", "diff --git ", "-- ")):
                line = lines[i]
                if line.startswith("-"):
                    got_old += 1
                elif line.startswith("+"):
                    got_new += 1
                else:
                    got_old += 1
                    got_new += 1
                i += 1
            self.assertEqual(
                (got_old, got_new),
                (want_old, want_new),
                f"Hunk #{hunk_count} line-count mismatch: got {(got_old, got_new)} != {(want_old, want_new)}",
            )
        self.assertEqual(hunk_count, 5)


if __name__ == "__main__":
    unittest.main()
