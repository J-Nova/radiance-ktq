#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Host unit tests for tools/ktq_recipe_check.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
CHECKER = TOOLS_DIR / "ktq_recipe_check.py"
RECIPES_DIR = REPO_ROOT / "plugins" / "ktquant" / "recipes"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ktq_recipe_check  # noqa: E402


def _roles(base):
    return [base + r for r in (".trellis", ".suh", ".svh")]


def _write_pair(root, level_tensors, ckpt_tensors):
    level_dir = Path(root) / "level"
    ckpt_dir = Path(root) / "ckpt"
    level_dir.mkdir()
    ckpt_dir.mkdir()
    (level_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors" for name in level_tensors}}),
        encoding="utf-8",
    )
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors" for name in ckpt_tensors}}),
        encoding="utf-8",
    )
    return str(level_dir), str(ckpt_dir)


def _run_cli(*args, cwd=None):
    return subprocess.run(
        [sys.executable, "-B", "-I", str(CHECKER), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _nemotronh_radio_ckpt():
    pg = "vision_model.radio_model.model.patch_generator."
    blk = "vision_model.radio_model.model.blocks.0."
    return [
        pg + "video_embedder.weight",
        pg + "embedder.weight",
        pg + "pos_embed",
        pg + "cls_token.token",
        blk + "norm1.weight",
        blk + "norm1.bias",
        blk + "attn.qkv.weight",
        blk + "attn.qkv.bias",
        blk + "attn.proj.weight",
        blk + "attn.proj.bias",
        blk + "norm2.weight",
        blk + "norm2.bias",
        blk + "mlp.fc1.weight",
        blk + "mlp.fc1.bias",
        blk + "mlp.fc2.weight",
        blk + "mlp.fc2.bias",
        "mlp1.0.weight",
        "mlp1.1.weight",
        "mlp1.3.weight",
    ]


def _nemotronh_trunk_ckpt(prefix="language_model.backbone", head="language_model.lm_head.weight",
                          split_dt=False):
    layers = prefix + ".layers"
    tensors = [
        prefix + ".embeddings.weight",
        prefix + ".norm_f.weight",
        # Layer 0: Mamba-2
        layers + ".0.norm.weight",
        layers + ".0.mixer." + ("in_proj_dt.weight" if split_dt else "in_proj.weight"),
        layers + ".0.mixer.conv1d.weight",
        layers + ".0.mixer.conv1d.bias",
        layers + ".0.mixer.A_log",
        layers + ".0.mixer.dt_bias",
        layers + ".0.mixer.D",
        layers + ".0.mixer.norm.weight",
        # Layer 1: Attention
        layers + ".1.norm.weight",
        # Layer 2: Latent MoE
        layers + ".2.norm.weight",
        layers + ".2.mixer.gate.weight",
        layers + ".2.mixer.gate.e_score_correction_bias",
    ]
    if head:
        tensors.append(head)
    return tensors


def _nemotronh_level(prefix="language_model.backbone.layers", head="language_model.lm_head",
                     fused_in_proj=False):
    bases = [
        # Layer 0: Mamba-2
        prefix + ".0.mixer.out_proj",
        # Layer 1: Attention
        prefix + ".1.mixer.q_proj",
        prefix + ".1.mixer.k_proj",
        prefix + ".1.mixer.v_proj",
        prefix + ".1.mixer.o_proj",
        # Layer 2: Latent MoE + shared expert + routed experts
        prefix + ".2.mixer.fc1_latent_proj",
        prefix + ".2.mixer.fc2_latent_proj",
        prefix + ".2.mixer.shared_experts.up_proj",
        prefix + ".2.mixer.shared_experts.down_proj",
        prefix + ".2.mixer.experts.0.up_proj",
        prefix + ".2.mixer.experts.0.down_proj",
        prefix + ".2.mixer.experts.1.up_proj",
        prefix + ".2.mixer.experts.1.down_proj",
    ]
    if fused_in_proj:
        bases.append(prefix + ".0.mixer.in_proj")
    else:
        bases.extend([
            prefix + ".0.mixer.in_proj_z",
            prefix + ".0.mixer.in_proj_xbc",
        ])
    if head:
        bases.append(head)
    return [t for b in bases for t in _roles(b)]


def _nemotronh_recipe_draft_ckpt():
    return [
        "draft.fc.weight",
        "draft.hidden_norm.weight",
        "draft.norm.weight",
        "draft.layers.0.input_layernorm.weight",
        "draft.layers.0.post_attention_layernorm.weight",
        "draft.layers.0.self_attn.q_norm.weight",
        "draft.layers.0.self_attn.k_norm.weight",
        "draft.layers.0.self_attn.q_proj.weight",
        "draft.layers.0.self_attn.k_proj.weight",
        "draft.layers.0.self_attn.v_proj.weight",
        "draft.layers.0.self_attn.o_proj.weight",
        "draft.layers.0.mlp.gate_proj.weight",
        "draft.layers.0.mlp.up_proj.weight",
        "draft.layers.0.mlp.down_proj.weight",
        "draft.layers.0.attention_conv.kernel_projection.weight",
        "draft.layers.0.attention_conv.base_kernel",
        "draft.layers.0.mlp_conv.kernel_projection.weight",
        "draft.layers.0.mlp_conv.base_kernel",
        "draft.layers.0.self_attn.attention_sink_bias",
        "draft.lilicorr.token_proj.weight",
        "draft.lilicorr.token_proj.bias",
        "draft.lilicorr.pass_hidden_proj.weight",
        "draft.lilicorr.pass_hidden_proj.bias",
        "draft.lilicorr.context_proj.weight",
        "draft.lilicorr.context_proj.bias",
        "draft.lilicorr.feature_norm.weight",
        "draft.lilicorr.feature_norm.bias",
        "draft.lilicorr.feature_mlp.up_proj.weight",
        "draft.lilicorr.feature_mlp.up_proj.bias",
        "draft.lilicorr.feature_mlp.down_proj.weight",
        "draft.lilicorr.feature_mlp.down_proj.bias",
        "draft.lilicorr.slot_embedding",
        "draft.lilicorr.rank_embedding",
        "draft.lilicorr.relative_slot_bias",
        "draft.lilicorr.same_slot_bias",
        "draft.lilicorr.layers.0.attn_norm.weight",
        "draft.lilicorr.layers.0.attn.in_proj_weight",
        "draft.lilicorr.layers.0.attn.in_proj_bias",
        "draft.lilicorr.layers.0.attn.out_proj.weight",
        "draft.lilicorr.layers.0.attn.out_proj.bias",
        "draft.lilicorr.layers.0.mlp_norm.weight",
        "draft.lilicorr.layers.0.mlp.up_proj.weight",
        "draft.lilicorr.layers.0.mlp.up_proj.bias",
        "draft.lilicorr.layers.0.mlp.down_proj.weight",
        "draft.lilicorr.layers.0.mlp.down_proj.bias",
        "draft.lilicorr.output_norm.weight",
        "draft.lilicorr.anchor_norm.weight",
        "draft.lilicorr.factor_input_proj.weight",
        "draft.lilicorr.factor_input_proj.bias",
        "draft.lilicorr.out_head.weight",
        "draft.lilicorr.in_head.weight",
        "draft.lilicorr.out_head.bias",
        "draft.lilicorr.in_head.bias",
        "draft.lilicorr.anchor_out_head.weight",
        "draft.lilicorr.anchor_out_head.bias",
    ]


class KtqRecipeCheckTest(unittest.TestCase):
    def test_default_recipe_path_exists(self):
        recipe, arch, lvl, ckpt = ktq_recipe_check.parse_args(
            ["ktq_recipe_check.py", "lvl_dir", "ckpt_dir"]
        )
        self.assertEqual(arch, "auto")
        self.assertEqual(lvl, "lvl_dir")
        self.assertEqual(ckpt, "ckpt_dir")
        resolved = Path(recipe).resolve()
        self.assertEqual(
            resolved,
            (RECIPES_DIR / "ornith-15-35b-a3b-ktq-k4.recipe").resolve(),
        )
        self.assertTrue(resolved.is_file(), f"missing default recipe: {resolved}")

    def test_detect_layout_and_arch_cli(self):
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                [], ["language_model.backbone.layers.0.norm.weight"]
            ),
            ("nemotronh", None),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                ["backbone.layers.0.mixer.q_proj.trellis"], []
            ),
            ("nemotronh", None),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout([], ["language_model.lm_head.weight"]),
            ("nemotronh", None),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                ["model.layers.47.eh_proj.trellis"],
                ["model.layers.0.input_layernorm.weight"],
            ),
            ("ling", 47),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                [],
                ["model.layers.0.input_layernorm.weight", "model.layers.40.enorm.weight"],
            ),
            ("ling", 40),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                [], ["model.language_model.layers.0.input_layernorm.weight"]
            ),
            ("qwen35", None),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout([], [], arch="nemotronh"),
            ("nemotronh", None),
        )

        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(
                tmp,
                ["custom.layers.0.trellis"],
                ["custom.layers.0.weight"],
            )
            recipe = Path(tmp) / "min.recipe"
            recipe.write_text("token_embd.weight cast dtype=bf16\n", encoding="utf-8")

            res = _run_cli("--arch=nemotronh", "--recipe", str(recipe), lvl, ckpt, cwd=tmp)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("layout:     nemotronh", res.stdout)

            bad = _run_cli("--arch", "bogus", "--recipe", str(recipe), lvl, ckpt)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("invalid --arch", bad.stderr)

        help_res = _run_cli("--help")
        self.assertNotEqual(help_res.returncode, 0)
        self.assertIn("auto|qwen35|ling|nemotronh", help_res.stderr)

    def test_nemotronh_omni_full_recipe_split_mamba(self):
        recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-ktq.recipe"
        level_tensors = _nemotronh_level()
        ckpt_tensors = (
            _nemotronh_trunk_ckpt(head=None)
            + _nemotronh_radio_ckpt()
            + _nemotronh_recipe_draft_ckpt()
        )
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)
            res = _run_cli("--recipe", str(recipe), lvl, ckpt, cwd=tmp)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("layout:     nemotronh\n", res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)
        self.assertIn("v.patch.weight                    cast   ->   2 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.attn_norm.weight            cast   ->   3 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.ffn_norm.weight             cast   ->   0 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.ssm_norm.weight             cast   ->   1 tensor(s) from the checkpoint", res.stdout)

    def test_nemotronh_fused_in_proj_level_and_split_dt_ckpt(self):
        recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-ktq.recipe"
        level_tensors = _nemotronh_level(fused_in_proj=True)
        ckpt_tensors = _nemotronh_trunk_ckpt(head=None, split_dt=True)
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)
            res = _run_cli("--recipe", str(recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("blk.*.ssm_in_z.weight             ktqi   ->   3 tensor(s) from the level", res.stdout)
        self.assertIn("blk.*.ssm_in_xbc.weight           ktqi   ->   0 tensor(s) from the level", res.stdout)
        self.assertIn("blk.*.ssm_dt.weight               cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

        dt_globs = ktq_recipe_check.ktq_globs("blk.*.ssm_dt.weight", layout="nemotronh")
        self.assertIn("language_model.backbone.layers.*.mixer.in_proj_dt.trellis", dt_globs)
        self.assertIn("backbone.layers.*.mixer.in_proj.trellis", dt_globs)

    def test_nemotronh_text_only_puzzle_layout(self):
        full_recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-ktq.recipe"
        level_tensors = _nemotronh_level(prefix="backbone.layers", head="lm_head")
        ckpt_tensors = _nemotronh_trunk_ckpt(prefix="backbone", head=None)
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)
            # With optional v.* rules present, text-only checkpoint still has 0 untaken tensors.
            res_with_v = _run_cli("--recipe", str(full_recipe), lvl, ckpt)
            self.assertEqual(res_with_v.returncode, 0, res_with_v.stderr + res_with_v.stdout)
            self.assertIn("layout:     nemotronh\n", res_with_v.stdout)
            self.assertIn("nothing takes 0 of the level's tensors:", res_with_v.stdout)
            self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_with_v.stdout)

            # With v.* and dflash.* omitted, text-only puzzle check also succeeds cleanly.
            text_lines = [
                line
                for line in full_recipe.read_text(encoding="utf-8").splitlines()
                if not line.lstrip().startswith(("v.", "dflash."))
            ]
            text_recipe = Path(tmp) / "text-only.recipe"
            text_recipe.write_text("\n".join(text_lines) + "\n", encoding="utf-8")
            res_text = _run_cli("--recipe", str(text_recipe), lvl, ckpt)
            self.assertEqual(res_text.returncode, 0, res_text.stderr + res_text.stdout)
            self.assertIn("nothing takes 0 of the level's tensors:", res_text.stdout)
            self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_text.stdout)

    def test_nemotronh_bf16_head_and_shared_experts(self):
        base_recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-ktq.recipe"
        replaced = []
        for line in base_recipe.read_text(encoding="utf-8").splitlines():
            if line.startswith("output.weight "):
                replaced.append("output.weight                     cast   dtype=bf16")
            elif line.startswith("blk.*.ffn_up_shexp.weight "):
                replaced.append("blk.*.ffn_up_shexp.weight         cast   dtype=bf16")
            elif line.startswith("blk.*.ffn_down_shexp.weight "):
                replaced.append("blk.*.ffn_down_shexp.weight       cast   dtype=bf16")
            else:
                replaced.append(line)

        level_tensors = [
            t for t in _nemotronh_level(head=None)
            if ".shared_experts." not in t
        ]
        ckpt_tensors = _nemotronh_trunk_ckpt() + [
            "language_model.backbone.layers.2.mixer.shared_experts.up_proj.weight",
            "language_model.backbone.layers.2.mixer.shared_experts.down_proj.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            bf16_recipe = Path(tmp) / "bf16-head-shexp.recipe"
            bf16_recipe.write_text("\n".join(replaced) + "\n", encoding="utf-8")
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)
            res = _run_cli("--recipe", str(bf16_recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("output.weight                     cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.ffn_up_shexp.weight         cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.ffn_down_shexp.weight       cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

        for pat in ("dflash.draft_head.weight", "dflash.rerank_head.weight"):
            globs = ktq_recipe_check.ckpt_globs(pat, layout="nemotronh")
            self.assertEqual(globs, ["language_model.lm_head.weight", "lm_head.weight"])

    def test_lilicorr_complete_tensor_map(self):
        # All 24 top-level keys + 10 per-layer keys from rad_block_lilicorr_ktq.h.
        self.assertEqual(len(ktq_recipe_check.CKPT_MAP_LILICORR), 24)
        self.assertEqual(len(ktq_recipe_check.CKPT_MAP_LILICORR_BLK), 10)
        self.assertEqual(len(ktq_recipe_check.CKPT_MAP_RADIO), 6)
        self.assertEqual(len(ktq_recipe_check.CKPT_MAP_RADIO_BLK), 12)

        rule_patterns = list(ktq_recipe_check.CKPT_MAP_LILICORR.keys()) + [
            "dflash.lili.blk.*." + k for k in ktq_recipe_check.CKPT_MAP_LILICORR_BLK
        ]
        ckpt_tensors = []
        for pat in rule_patterns:
            for g in ktq_recipe_check.ckpt_globs(pat, layout="nemotronh"):
                ckpt_tensors.append(g.replace("*", "0"))

        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "lili.recipe"
            recipe.write_text(
                "\n".join(f"{p} cast dtype=bf16" for p in rule_patterns) + "\n",
                encoding="utf-8",
            )
            lvl, ckpt = _write_pair(tmp, [], ckpt_tensors)
            res = _run_cli("--arch", "nemotronh", "--recipe", str(recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

    def test_cross_arch_expert_refusals_and_missing_radio(self):
        with self.assertRaises(SystemExit):
            ktq_recipe_check.ktq_globs("blk.*.ffn_gate_up_exps.*.weight", layout="nemotronh")
        with self.assertRaises(SystemExit):
            ktq_recipe_check.ktq_globs("blk.*.ffn_up_exps.*.weight", layout="qwen35")
        with self.assertRaises(SystemExit):
            ktq_recipe_check.ktq_globs("blk.*.ffn_up_exps.*.weight", layout="ling")
        with self.assertRaises(SystemExit):
            ktq_recipe_check.ckpt_globs("v.prefix.weight", layout="qwen35")

        self.assertEqual(
            ktq_recipe_check.ckpt_globs("v.blk.*.fc1.weight", layout="qwen35"),
            ["model.visual.blocks.*.mlp.linear_fc1.weight"],
        )
        self.assertEqual(
            ktq_recipe_check.ckpt_globs("v.blk.*.fc1.weight", layout="nemotronh"),
            ["vision_model.radio_model.model.blocks.*.mlp.fc1.weight"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            bad_recipe = Path(tmp) / "bad-exp.recipe"
            bad_recipe.write_text(
                "blk.*.ffn_gate_up_exps.*.weight ktqi src=<level> codebook=mad\n",
                encoding="utf-8",
            )
            lvl, ckpt = _write_pair(
                tmp,
                _nemotronh_level(),
                _nemotronh_trunk_ckpt(),
            )
            bad = _run_cli("--recipe", str(bad_recipe), lvl, ckpt)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("ffn_gate_up_exps", bad.stderr)

            # Omitting v.* on an omni checkpoint leaves C-RADIO and mlp1 tensors untaken.
            full_recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-ktq.recipe"
            no_v_lines = [
                line
                for line in full_recipe.read_text(encoding="utf-8").splitlines()
                if not line.lstrip().startswith("v.")
            ]
            no_v_recipe = Path(tmp) / "no-v.recipe"
            no_v_recipe.write_text("\n".join(no_v_lines) + "\n", encoding="utf-8")
            omni_root = Path(tmp) / "omni"
            omni_root.mkdir()
            lvl2, ckpt2 = _write_pair(
                omni_root,
                _nemotronh_level(),
                _nemotronh_trunk_ckpt(head=None) + _nemotronh_radio_ckpt(),
            )
            res = _run_cli("--recipe", str(no_v_recipe), lvl2, ckpt2)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("nothing takes 19 of the checkpoint's tensors:", res.stdout)
            self.assertIn("vision_model.radio_model.model.blocks.0.mlp.fc1.weight", res.stdout)
            self.assertIn("mlp1.0.weight", res.stdout)

    def test_qwen35_and_ling_regressions(self):
        qwen_recipe = RECIPES_DIR / "ornith-15-35b-a3b-ktq-k4.recipe"
        qwen_level_bases = [
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.self_attn.k_proj",
            "model.language_model.layers.0.self_attn.v_proj",
            "model.language_model.layers.0.self_attn.o_proj",
            "model.language_model.layers.1.linear_attn.in_proj_qkv",
            "model.language_model.layers.1.linear_attn.in_proj_z",
            "model.language_model.layers.1.linear_attn.out_proj",
            "model.language_model.layers.1.mlp.experts.0.gate_proj",
            "model.language_model.layers.1.mlp.experts.0.up_proj",
            "model.language_model.layers.1.mlp.experts.0.down_proj",
            "mtp.layers.0.self_attn.q_proj",
            "mtp.layers.0.mlp.experts.0.gate_proj",
            "mtp.layers.0.mlp.experts.0.up_proj",
            "mtp.layers.0.mlp.experts.0.down_proj",
            "mtp.fc",
            "lm_head",
        ]
        qwen_level = [t for b in qwen_level_bases for t in _roles(b)]
        qwen_ckpt = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.1.linear_attn.norm.weight",
            "model.language_model.layers.1.linear_attn.conv1d.weight",
            "model.language_model.layers.1.linear_attn.A_log",
            "model.language_model.layers.1.linear_attn.dt_bias",
            "model.language_model.layers.1.linear_attn.in_proj_a.weight",
            "model.language_model.layers.1.linear_attn.in_proj_b.weight",
            "model.language_model.layers.1.mlp.gate.weight",
            "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight",
            "model.language_model.layers.1.mlp.shared_expert.up_proj.weight",
            "model.language_model.layers.1.mlp.shared_expert.down_proj.weight",
            "model.language_model.layers.1.mlp.shared_expert_gate.weight",
            "mtp.norm.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.layers.0.input_layernorm.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, qwen_level, qwen_ckpt)
            res_q = _run_cli("--recipe", str(qwen_recipe), lvl, ckpt)
        self.assertEqual(res_q.returncode, 0, res_q.stderr + res_q.stdout)
        self.assertIn("layout:     qwen35\n", res_q.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_q.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_q.stdout)

        ling_recipe = RECIPES_DIR / "ling-31-air-vl-ktq-v.recipe"
        ling_level_bases = [
            "model.layers.0.attention.qkv_proj",
            "model.layers.0.attention.f_proj",
            "model.layers.0.attention.g_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.attention.q_proj",
            "model.layers.1.attention.dense",
            "model.layers.1.mlp.experts.0.gate_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.0.down_proj",
            "lm_head",
        ]
        ling_level = [t for b in ling_level_bases for t in _roles(b)]
        ling_ckpt = [
            "model.word_embeddings.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.attention.b_proj.weight",
            "model.layers.0.attention.q_conv1d.weight",
            "model.layers.0.attention.k_conv1d.weight",
            "model.layers.0.attention.v_conv1d.weight",
            "model.layers.0.attention.A_log",
            "model.layers.0.attention.dt_bias",
            "model.layers.0.attention.o_norm.weight",
            "model.layers.1.attention.kv_a_proj_with_mqa.weight",
            "model.layers.1.attention.kv_a_layernorm.weight",
            "model.layers.1.attention.kv_b_proj.weight",
            "model.layers.1.attention.g_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.expert_bias",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.blocks.0.norm1.bias",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.attn.qkv.bias",
            "model.visual.blocks.0.attn.proj.weight",
            "model.visual.blocks.0.attn.proj.bias",
            "model.visual.blocks.0.norm2.weight",
            "model.visual.blocks.0.norm2.bias",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.linear_fc1.bias",
            "model.visual.blocks.0.mlp.linear_fc2.weight",
            "model.visual.blocks.0.mlp.linear_fc2.bias",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "linear_proj.0.weight",
            "linear_proj.0.bias",
            "linear_proj.2.weight",
            "linear_proj.2.bias",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, ling_level, ling_ckpt)
            res_l = _run_cli("--recipe", str(ling_recipe), lvl, ckpt)
        self.assertEqual(res_l.returncode, 0, res_l.stderr + res_l.stdout)
        self.assertIn("layout:     ling\n", res_l.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_l.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_l.stdout)

    def test_ling_ktq_shared_experts_and_kda_fusion(self):
        base_recipe = RECIPES_DIR / "ling-30-flash-sante-ktq.recipe"

        # 1. Replace shared experts cast rules with ktqi and fuse KDA with attn_qkv + attn_fg.
        fg_lines = []
        for line in base_recipe.read_text(encoding="utf-8").splitlines():
            if line.startswith("blk.*.attn_forget.weight "):
                fg_lines.append("blk.*.attn_fg.weight             ktqi  src=<level> codebook=mad")
            elif line.startswith("blk.*.attn_gate.weight "):
                continue
            elif line.startswith("blk.*.ffn_gate_up_shexp.weight "):
                fg_lines.append("blk.*.ffn_gate_up_shexp.weight   ktqi  src=<level> codebook=mad")
            elif line.startswith("blk.*.ffn_down_shexp.weight "):
                fg_lines.append("blk.*.ffn_down_shexp.weight      ktqi  src=<level> codebook=mad")
            else:
                fg_lines.append(line)

        fg_level_bases = [
            "model.layers.0.attention.qkv_proj",
            "model.layers.0.attention.f_proj",
            "model.layers.0.attention.g_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.attention.q_proj",
            "model.layers.1.attention.dense",
            "model.layers.1.mlp.shared_experts.gate_proj",
            "model.layers.1.mlp.shared_experts.up_proj",
            "model.layers.1.mlp.shared_experts.down_proj",
            "model.layers.1.mlp.experts.0.gate_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.0.down_proj",
            "model.layers.2.eh_proj",
            "lm_head",
        ]
        fg_level = [t for b in fg_level_bases for t in _roles(b)]
        ling_ckpt = [
            "model.word_embeddings.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.attention.b_proj.weight",
            "model.layers.0.attention.q_conv1d.weight",
            "model.layers.0.attention.k_conv1d.weight",
            "model.layers.0.attention.v_conv1d.weight",
            "model.layers.0.attention.A_log",
            "model.layers.0.attention.dt_bias",
            "model.layers.0.attention.o_norm.weight",
            "model.layers.1.attention.kv_a_proj_with_mqa.weight",
            "model.layers.1.attention.kv_a_layernorm.weight",
            "model.layers.1.attention.kv_b_proj.weight",
            "model.layers.1.attention.g_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.expert_bias",
            "model.layers.2.enorm.weight",
            "model.layers.2.hnorm.weight",
            "model.layers.2.final_layernorm.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            fg_recipe = Path(tmp) / "ling-fg-shexp.recipe"
            fg_recipe.write_text("\n".join(fg_lines) + "\n", encoding="utf-8")
            lvl, ckpt = _write_pair(tmp, fg_level, ling_ckpt)
            res_fg = _run_cli("--recipe", str(fg_recipe), lvl, ckpt)
        self.assertEqual(res_fg.returncode, 0, res_fg.stderr + res_fg.stdout)
        self.assertIn("layout:     ling (mtp layer 2)\n", res_fg.stdout)
        self.assertIn("blk.*.attn_fg.weight              ktqi   ->   6 tensor(s) from the level", res_fg.stdout)
        self.assertIn("blk.*.ffn_gate_up_shexp.weight    ktqi   ->   6 tensor(s) from the level", res_fg.stdout)
        self.assertIn("blk.*.ffn_down_shexp.weight       ktqi   ->   3 tensor(s) from the level", res_fg.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_fg.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_fg.stdout)

        # 2. Test 3-way attn_qkvfg (both direct qkvfg_proj and split qkv_proj+f_proj+g_proj),
        #    singular shared_expert fallback, and KDA g_proj skipping in attn_head_gate.
        qkvfg_lines = []
        for line in fg_lines:
            if line.startswith("blk.*.attn_qkv.weight "):
                qkvfg_lines.append("blk.*.attn_qkvfg.weight          ktqi  src=<level> codebook=mad")
            elif line.startswith("blk.*.attn_fg.weight "):
                continue
            else:
                qkvfg_lines.append(line)

        direct_bases = [
            "model.layers.0.attention.qkvfg_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.attention.q_proj",
            "model.layers.1.attention.dense",
            "model.layers.1.mlp.shared_expert.gate_proj",
            "model.layers.1.mlp.shared_expert.up_proj",
            "model.layers.1.mlp.shared_expert.down_proj",
            "model.layers.1.mlp.experts.0.gate_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.0.down_proj",
            "model.layers.2.eh_proj",
            "lm_head",
        ]
        direct_level = [t for b in direct_bases for t in _roles(b)]
        ckpt_with_kda_g = ling_ckpt + ["model.layers.0.attention.g_proj.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            qkvfg_recipe = Path(tmp) / "ling-qkvfg.recipe"
            qkvfg_recipe.write_text("\n".join(qkvfg_lines) + "\n", encoding="utf-8")
            d1 = Path(tmp) / "direct"
            d1.mkdir()
            lvl1, ckpt1 = _write_pair(d1, direct_level, ckpt_with_kda_g)
            res_direct = _run_cli("--recipe", str(qkvfg_recipe), lvl1, ckpt1)

            d2 = Path(tmp) / "split"
            d2.mkdir()
            lvl2, ckpt2 = _write_pair(d2, fg_level, ling_ckpt)
            res_split = _run_cli("--recipe", str(qkvfg_recipe), lvl2, ckpt2)

        self.assertEqual(res_direct.returncode, 0, res_direct.stderr + res_direct.stdout)
        self.assertIn("blk.*.attn_qkvfg.weight           ktqi   ->   3 tensor(s) from the level", res_direct.stdout)
        self.assertIn("blk.*.attn_head_gate.weight       cast   ->   1 tensor(s) from the checkpoint", res_direct.stdout)
        self.assertIn("blk.*.ffn_gate_up_shexp.weight    ktqi   ->   6 tensor(s) from the level", res_direct.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_direct.stdout)
        self.assertIn("nothing takes 1 of the checkpoint's tensors:\n  model.layers.0.attention.g_proj.weight", res_direct.stdout)

        self.assertEqual(res_split.returncode, 0, res_split.stderr + res_split.stdout)
        self.assertIn("blk.*.attn_qkvfg.weight           ktqi   ->   9 tensor(s) from the level", res_split.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_split.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_split.stdout)

    def test_qwen35_ktq_shared_experts_and_ling_singular_ckpt_shared_expert(self):
        # 1. Qwen3.5 ktqi shared experts (main layers and MTP layer 0).
        self.assertEqual(
            ktq_recipe_check.ktq_globs("blk.*.ffn_gate_up_shexp.weight", layout="qwen35"),
            [
                "model.language_model.layers.*.mlp.shared_expert.gate_proj.trellis",
                "model.language_model.layers.*.mlp.shared_expert.gate_proj.suh",
                "model.language_model.layers.*.mlp.shared_expert.gate_proj.svh",
                "model.language_model.layers.*.mlp.shared_expert.up_proj.trellis",
                "model.language_model.layers.*.mlp.shared_expert.up_proj.suh",
                "model.language_model.layers.*.mlp.shared_expert.up_proj.svh",
                "mtp.layers.0.mlp.shared_expert.gate_proj.trellis",
                "mtp.layers.0.mlp.shared_expert.gate_proj.suh",
                "mtp.layers.0.mlp.shared_expert.gate_proj.svh",
                "mtp.layers.0.mlp.shared_expert.up_proj.trellis",
                "mtp.layers.0.mlp.shared_expert.up_proj.suh",
                "mtp.layers.0.mlp.shared_expert.up_proj.svh",
            ],
        )
        self.assertEqual(
            ktq_recipe_check.ktq_globs("blk.*.ffn_down_shexp.weight", layout="qwen35"),
            [
                "model.language_model.layers.*.mlp.shared_expert.down_proj.trellis",
                "model.language_model.layers.*.mlp.shared_expert.down_proj.suh",
                "model.language_model.layers.*.mlp.shared_expert.down_proj.svh",
                "mtp.layers.0.mlp.shared_expert.down_proj.trellis",
                "mtp.layers.0.mlp.shared_expert.down_proj.suh",
                "mtp.layers.0.mlp.shared_expert.down_proj.svh",
            ],
        )

        qwen_recipe = RECIPES_DIR / "ornith-15-35b-a3b-ktq-k4.recipe"
        qwen_shexp_lines = []
        for line in qwen_recipe.read_text(encoding="utf-8").splitlines():
            if line.startswith("blk.*.ffn_gate_up_shexp.weight "):
                qwen_shexp_lines.append(
                    "blk.*.ffn_gate_up_shexp.weight   ktqi  src=<level> codebook=mad"
                )
            elif line.startswith("blk.*.ffn_down_shexp.weight "):
                qwen_shexp_lines.append(
                    "blk.*.ffn_down_shexp.weight      ktqi  src=<level> codebook=mad"
                )
            else:
                qwen_shexp_lines.append(line)

        qwen_level_bases = [
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.self_attn.k_proj",
            "model.language_model.layers.0.self_attn.v_proj",
            "model.language_model.layers.0.self_attn.o_proj",
            "model.language_model.layers.1.linear_attn.in_proj_qkv",
            "model.language_model.layers.1.linear_attn.in_proj_z",
            "model.language_model.layers.1.linear_attn.out_proj",
            "model.language_model.layers.1.mlp.shared_expert.gate_proj",
            "model.language_model.layers.1.mlp.shared_expert.up_proj",
            "model.language_model.layers.1.mlp.shared_expert.down_proj",
            "model.language_model.layers.1.mlp.experts.0.gate_proj",
            "model.language_model.layers.1.mlp.experts.0.up_proj",
            "model.language_model.layers.1.mlp.experts.0.down_proj",
            "mtp.layers.0.self_attn.q_proj",
            "mtp.layers.0.mlp.shared_expert.gate_proj",
            "mtp.layers.0.mlp.shared_expert.up_proj",
            "mtp.layers.0.mlp.shared_expert.down_proj",
            "mtp.layers.0.mlp.experts.0.gate_proj",
            "mtp.layers.0.mlp.experts.0.up_proj",
            "mtp.layers.0.mlp.experts.0.down_proj",
            "mtp.fc",
            "lm_head",
        ]
        qwen_level = [t for b in qwen_level_bases for t in _roles(b)]
        qwen_ckpt = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.1.linear_attn.norm.weight",
            "model.language_model.layers.1.linear_attn.conv1d.weight",
            "model.language_model.layers.1.linear_attn.A_log",
            "model.language_model.layers.1.linear_attn.dt_bias",
            "model.language_model.layers.1.linear_attn.in_proj_a.weight",
            "model.language_model.layers.1.linear_attn.in_proj_b.weight",
            "model.language_model.layers.1.mlp.gate.weight",
            "model.language_model.layers.1.mlp.shared_expert_gate.weight",
            "mtp.norm.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.layers.0.input_layernorm.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mod_recipe = Path(tmp) / "qwen-ktq-shexp.recipe"
            mod_recipe.write_text("\n".join(qwen_shexp_lines) + "\n", encoding="utf-8")
            lvl, ckpt = _write_pair(tmp, qwen_level, qwen_ckpt)
            res_q = _run_cli("--recipe", str(mod_recipe), lvl, ckpt)
        self.assertEqual(res_q.returncode, 0, res_q.stderr + res_q.stdout)
        self.assertIn("layout:     qwen35\n", res_q.stdout)
        self.assertIn("blk.*.ffn_gate_up_shexp.weight    ktqi   ->  12 tensor(s) from the level", res_q.stdout)
        self.assertIn("blk.*.ffn_down_shexp.weight       ktqi   ->   6 tensor(s) from the level", res_q.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_q.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_q.stdout)

        # 2. Ling BF16 cast with singular mlp.shared_expert.* in CKPT_MAP_LING.
        self.assertIn(
            "model.layers.*.mlp.shared_expert.gate_proj.weight",
            ktq_recipe_check.ckpt_globs("blk.*.ffn_gate_up_shexp.weight", layout="ling"),
        )
        self.assertIn(
            "model.layers.*.mlp.shared_expert.up_proj.weight",
            ktq_recipe_check.ckpt_globs("blk.*.ffn_gate_up_shexp.weight", layout="ling"),
        )
        self.assertIn(
            "model.layers.*.mlp.shared_expert.down_proj.weight",
            ktq_recipe_check.ckpt_globs("blk.*.ffn_down_shexp.weight", layout="ling"),
        )

        ling_recipe = RECIPES_DIR / "ling-30-flash-sante-ktq.recipe"
        ling_level_bases = [
            "model.layers.0.attention.qkv_proj",
            "model.layers.0.attention.f_proj",
            "model.layers.0.attention.g_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.attention.q_proj",
            "model.layers.1.attention.dense",
            "model.layers.1.mlp.experts.0.gate_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.0.down_proj",
            "model.layers.2.eh_proj",
            "lm_head",
        ]
        ling_level = [t for b in ling_level_bases for t in _roles(b)]
        ling_ckpt_singular = [
            "model.word_embeddings.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.attention.b_proj.weight",
            "model.layers.0.attention.q_conv1d.weight",
            "model.layers.0.attention.k_conv1d.weight",
            "model.layers.0.attention.v_conv1d.weight",
            "model.layers.0.attention.A_log",
            "model.layers.0.attention.dt_bias",
            "model.layers.0.attention.o_norm.weight",
            "model.layers.1.attention.kv_a_proj_with_mqa.weight",
            "model.layers.1.attention.kv_a_layernorm.weight",
            "model.layers.1.attention.kv_b_proj.weight",
            "model.layers.1.attention.g_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.expert_bias",
            "model.layers.1.mlp.shared_expert.gate_proj.weight",
            "model.layers.1.mlp.shared_expert.up_proj.weight",
            "model.layers.1.mlp.shared_expert.down_proj.weight",
            "model.layers.2.enorm.weight",
            "model.layers.2.hnorm.weight",
            "model.layers.2.final_layernorm.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, ling_level, ling_ckpt_singular)
            res_l = _run_cli("--recipe", str(ling_recipe), lvl, ckpt)
        self.assertEqual(res_l.returncode, 0, res_l.stderr + res_l.stdout)
        self.assertIn("layout:     ling (mtp layer 2)\n", res_l.stdout)
        self.assertIn("blk.*.ffn_gate_up_shexp.weight    cast   ->   2 tensor(s) from the checkpoint", res_l.stdout)
        self.assertIn("blk.*.ffn_down_shexp.weight       cast   ->   1 tensor(s) from the checkpoint", res_l.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_l.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_l.stdout)

    def test_qwen4_35b_a3b_recipe(self):
        q4_recipe = RECIPES_DIR / "qwen4-35b-a3b-ktq.recipe"
        self.assertTrue(q4_recipe.is_file(), f"missing {q4_recipe}")
        level_bases = [
            "model.language_model.layers.0.linear_attn.in_proj_qkv",
            "model.language_model.layers.0.linear_attn.in_proj_z",
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.language_model.layers.3.self_attn.q_proj",
            "model.language_model.layers.3.self_attn.k_proj",
            "model.language_model.layers.3.self_attn.v_proj",
            "model.language_model.layers.3.self_attn.o_proj",
            "model.language_model.layers.0.mlp.experts.0.gate_proj",
            "model.language_model.layers.0.mlp.experts.0.up_proj",
            "model.language_model.layers.0.mlp.experts.0.down_proj",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj",
            "model.language_model.layers.0.mlp.shared_expert.up_proj",
            "model.language_model.layers.0.mlp.shared_expert.down_proj",
            "mtp.layers.0.self_attn.q_proj",
            "mtp.layers.0.mlp.experts.0.gate_proj",
            "mtp.layers.0.mlp.experts.0.up_proj",
            "mtp.layers.0.mlp.experts.0.down_proj",
            "mtp.layers.0.mlp.shared_expert.gate_proj",
            "mtp.layers.0.mlp.shared_expert.up_proj",
            "mtp.layers.0.mlp.shared_expert.down_proj",
            "lm_head",
        ]
        q4_level = [t for b in level_bases for t in _roles(b)]
        q4_ckpt = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight",
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
            "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
            "model.language_model.layers.0.linear_attn.norm.weight",
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.0.linear_attn.dt_bias",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.value_proj.weight",
            "model.language_model.layers.1.ple.norm_key.weight",
            "model.language_model.layers.1.ple.norm_query.weight",
            "model.language_model.layers.1.ple.norm_conv.weight",
            "model.language_model.layers.1.ple.conv1d.weight",
            "model.language_model.layers.3.self_attn.q_norm.weight",
            "model.language_model.layers.3.self_attn.k_norm.weight",
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
            "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight",
            "mtp.fc_hidden.weight",
            "mtp.fc_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.hyper_connection_mixer.hc_norm.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
            "mtp.layers.0.mlp.gate.weight",
            "mtp.layers.0.mlp.shared_expert_gate.weight",
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.blocks.0.norm1.bias",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.attn.qkv.bias",
            "model.visual.blocks.0.attn.proj.weight",
            "model.visual.blocks.0.attn.proj.bias",
            "model.visual.blocks.0.norm2.weight",
            "model.visual.blocks.0.norm2.bias",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.linear_fc1.bias",
            "model.visual.blocks.0.mlp.linear_fc2.weight",
            "model.visual.blocks.0.mlp.linear_fc2.bias",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc1.bias",
            "model.visual.merger.linear_fc2.weight",
            "model.visual.merger.linear_fc2.bias",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, q4_level, q4_ckpt)
            res = _run_cli("--arch", "qwen4moe", "--recipe", str(q4_recipe), lvl, ckpt)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
            self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

            # Also test mtp_bits=0 (explicit blk.4.* cast dtype=bf16 rules on a 4-layer synthetic model).
            k2_level = [n for n in q4_level if not n.startswith("mtp.")]
            k2_ckpt = q4_ckpt + [
                "mtp.layers.0.self_attn.q_proj.weight",
                "mtp.layers.0.self_attn.k_proj.weight",
                "mtp.layers.0.self_attn.v_proj.weight",
                "mtp.layers.0.self_attn.o_proj.weight",
                "mtp.layers.0.mlp.experts.gate_up_proj",
                "mtp.layers.0.mlp.experts.down_proj",
                "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                "mtp.layers.0.mlp.shared_expert.up_proj.weight",
                "mtp.layers.0.mlp.shared_expert.down_proj.weight",
            ]
            k2_recipe_path = Path(tmp) / "q4-mtp-bf16.recipe"
            mtp_override = "\n".join([
                "blk.4.attn_qg.weight             cast   dtype=bf16",
                "blk.4.attn_k.weight              cast   dtype=bf16",
                "blk.4.attn_v.weight              cast   dtype=bf16",
                "blk.4.attn_output.weight         cast   dtype=bf16",
                "blk.4.ffn_gate_up_exps.*.weight  cast   dtype=bf16",
                "blk.4.ffn_down_exps.*.weight     cast   dtype=bf16",
                "blk.4.ffn_gate_up_shexp.weight   cast   dtype=bf16",
                "blk.4.ffn_down_shexp.weight      cast   dtype=bf16",
            ]) + "\n"
            k2_recipe_path.write_text(mtp_override + q4_recipe.read_text(encoding="utf-8"), encoding="utf-8")
            k2_dir = Path(tmp) / "k2"
            k2_dir.mkdir()
            lvl2, ckpt2 = _write_pair(str(k2_dir), k2_level, k2_ckpt)
            res2 = _run_cli("--arch", "qwen4moe", "--recipe", str(k2_recipe_path), lvl2, ckpt2)
        self.assertEqual(res2.returncode, 0, res2.stderr + res2.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res2.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res2.stdout)


    def test_nemotronh_complete_lilicorr_recipe(self):
        recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-ktq.recipe"
        ckpt_tensors = _nemotronh_trunk_ckpt(head=None) + _nemotronh_recipe_draft_ckpt()
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, _nemotronh_level(), ckpt_tensors)
            res = _run_cli("--recipe", str(recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("layout:     nemotronh\n", res.stdout)
        self.assertIn("dflash.hidden_norm.weight         cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("dflash.blk.*.attn_sinks           cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("dflash.lili.edge.weight           cast   ->   2 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

    def test_single_shard_safetensors_and_ktqi_option_checks(self):
        def write_single_shard(path, tensor_names):
            hdr = {"__metadata__": {"format": "pt"}}
            for name in tensor_names:
                hdr[name] = {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}
            hdr_bytes = json.dumps(hdr).encode("utf-8")
            Path(path).write_bytes(len(hdr_bytes).to_bytes(8, "little") + hdr_bytes)

        with tempfile.TemporaryDirectory() as tmp:
            lvl_dir = Path(tmp) / "level"
            ckpt_dir = Path(tmp) / "ckpt"
            lvl_dir.mkdir()
            ckpt_dir.mkdir()
            write_single_shard(
                lvl_dir / "model.safetensors",
                _roles("model.layers.0.self_attn.q_proj") + _roles("lm_head"),
            )
            write_single_shard(
                ckpt_dir / "model.safetensors",
                [
                    "model.embed_tokens.weight",
                    "model.norm.weight",
                    "model.layers.0.input_layernorm.weight",
                ],
            )
            recipe = Path(tmp) / "ric.recipe"
            recipe.write_text(
                "\n".join(
                    [
                        "blk.*.attn_q.weight ktqi src=<level> codebook=mad rate=4 rows=natural strict_stamp=0",
                        "output.weight ktqi src=<level> codebook=mad",
                        "blk.*.attn_norm.weight cast dtype=f32",
                        "token_embd.weight cast dtype=bf16",
                        "output_norm.weight cast dtype=f32",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            res = _run_cli("--recipe", str(recipe), str(lvl_dir), str(ckpt_dir))
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("layout:     ricursive\n", res.stdout)
            self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
            self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

            bad_cb = Path(tmp) / "bad_cb.recipe"
            bad_cb.write_text("output.weight ktqi src=<level>\n", encoding="utf-8")
            res_cb = _run_cli("--recipe", str(bad_cb), str(lvl_dir), str(ckpt_dir))
            self.assertNotEqual(res_cb.returncode, 0)
            self.assertIn("codebook=mad", res_cb.stderr)

            bad_cb2 = Path(tmp) / "bad_cb2.recipe"
            bad_cb2.write_text("output.weight ktqi src=<level> codebook=other\n", encoding="utf-8")
            res_cb2 = _run_cli("--recipe", str(bad_cb2), str(lvl_dir), str(ckpt_dir))
            self.assertNotEqual(res_cb2.returncode, 0)
            self.assertIn("codebook=mad", res_cb2.stderr)

            bad_opt = Path(tmp) / "bad_opt.recipe"
            bad_opt.write_text(
                "output.weight ktqi src=<level> codebook=mad bogus=1\n",
                encoding="utf-8",
            )
            res_opt = _run_cli("--recipe", str(bad_opt), str(lvl_dir), str(ckpt_dir))
            self.assertNotEqual(res_opt.returncode, 0)
            self.assertIn("unknown ktqi option", res_opt.stderr)

            bad_empty_src = Path(tmp) / "bad_empty_src.recipe"
            bad_empty_src.write_text(
                "output.weight ktqi src= codebook=mad\n",
                encoding="utf-8",
            )
            res_empty_src = _run_cli("--recipe", str(bad_empty_src), str(lvl_dir), str(ckpt_dir))
            self.assertNotEqual(res_empty_src.returncode, 0)
            self.assertIn("src=", res_empty_src.stderr)

    def test_ricursive_stems_and_numeric_layer_ckpt_globs(self):
        # ricursive_ktq declares attn_output and stacked ffn_gate_up, not attn_o / ffn_gate / ffn_up.
        self.assertEqual(
            ktq_recipe_check.ktq_globs("blk.*.attn_output.weight", layout="ricursive"),
            _roles("model.layers.*.self_attn.o_proj"),
        )
        self.assertEqual(
            ktq_recipe_check.ktq_globs("blk.*.ffn_gate_up.weight", layout="ricursive"),
            _roles("model.layers.*.mlp.gate_proj") + _roles("model.layers.*.mlp.up_proj"),
        )
        for bad_pat in (
            "blk.*.attn_o.weight",
            "blk.*.attn_g.weight",
            "blk.*.ffn_gate.weight",
            "blk.*.ffn_up.weight",
        ):
            with self.assertRaises(SystemExit, msg=f"expected refusal for {bad_pat}"):
                ktq_recipe_check.ktq_globs(bad_pat, layout="ricursive")

        # Numeric per-layer cast/rtn rules must map to the specific layer index.
        self.assertEqual(
            ktq_recipe_check.ckpt_globs("blk.0.attn_valres_lambda", layout="ricursive"),
            ["model.layers.0.self_attn.value_res_lambda"],
        )
        self.assertEqual(
            ktq_recipe_check.ckpt_globs("blk.79.attn_norm.weight", layout="ricursive"),
            ["model.layers.79.input_layernorm.weight"],
        )
        self.assertEqual(
            ktq_recipe_check.ckpt_globs("blk.0.ffn_gate_up.weight", layout="ricursive"),
            ["model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight"],
        )
        self.assertEqual(
            ktq_recipe_check.ckpt_globs("blk.*.attn_valres_lambda", layout="ricursive"),
            ["model.layers.*.self_attn.value_res_lambda"],
        )


    def test_gemma4_detect_arch_and_26b_recipe(self):
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                ["model.language_model.layers.0.experts.0.gate_proj.trellis"],
                ["model.language_model.layers.0.input_layernorm.weight"],
            ),
            ("gemma4", None),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                [],
                [
                    "model.language_model.layers.0.input_layernorm.weight",
                    "model.language_model.layers.0.layer_scalar",
                ],
            ),
            ("gemma4", None),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout([], [], arch="gemma4"),
            ("gemma4", None),
        )
        # Qwen3.5 with model.language_model.layers.* and mlp.experts.* stays qwen35.
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                ["model.language_model.layers.0.mlp.experts.0.gate_proj.trellis"],
                ["model.language_model.layers.0.input_layernorm.weight"],
            ),
            ("qwen35", None),
        )

        self.assertEqual(
            ktq_recipe_check.ktq_globs("blk.*.ffn_gate_up_exps.*.weight", layout="gemma4"),
            [
                "model.language_model.layers.*.experts.*.gate_proj.trellis",
                "model.language_model.layers.*.experts.*.gate_proj.suh",
                "model.language_model.layers.*.experts.*.gate_proj.svh",
                "model.language_model.layers.*.experts.*.up_proj.trellis",
                "model.language_model.layers.*.experts.*.up_proj.suh",
                "model.language_model.layers.*.experts.*.up_proj.svh",
            ],
        )
        self.assertEqual(
            ktq_recipe_check.ktq_globs("ple_token_embd.weight", layout="gemma4"),
            _roles("model.language_model.embed_tokens_per_layer"),
        )
        self.assertEqual(
            ktq_recipe_check.ckpt_globs("v.blk.*.qkv", layout="gemma4"),
            [
                "model.vision_tower.encoder.layers.*.self_attn.q_proj.linear.weight",
                "model.vision_tower.encoder.layers.*.self_attn.k_proj.linear.weight",
                "model.vision_tower.encoder.layers.*.self_attn.v_proj.linear.weight",
            ],
        )

        g4_recipe = RECIPES_DIR / "gemma4-26b-a4b-ktq.recipe"
        g4_level_bases = [
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.self_attn.k_proj",
            "model.language_model.layers.0.self_attn.v_proj",
            "model.language_model.layers.0.self_attn.o_proj",
            "model.language_model.layers.0.mlp.gate_proj",
            "model.language_model.layers.0.mlp.up_proj",
            "model.language_model.layers.0.mlp.down_proj",
            "model.language_model.layers.0.experts.0.gate_proj",
            "model.language_model.layers.0.experts.0.up_proj",
            "model.language_model.layers.0.experts.0.down_proj",
        ]
        g4_level = [t for b in g4_level_bases for t in _roles(b)]
        g4_ckpt = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.pre_feedforward_layernorm.weight",
            "model.language_model.layers.0.post_feedforward_layernorm.weight",
            "model.language_model.layers.0.pre_feedforward_layernorm_2.weight",
            "model.language_model.layers.0.post_feedforward_layernorm_1.weight",
            "model.language_model.layers.0.post_feedforward_layernorm_2.weight",
            "model.language_model.layers.0.router.scale",
            "model.language_model.layers.0.router.proj.weight",
            "model.language_model.layers.0.router.per_expert_scale",
            "model.language_model.layers.0.layer_scalar",
            "model.vision_tower.patch_embedder.input_proj.weight",
            "model.vision_tower.patch_embedder.position_embedding_table",
            "model.embed_vision.embedding_projection.weight",
            "model.vision_tower.std_bias",
            "model.vision_tower.std_scale",
            "model.vision_tower.encoder.layers.0.input_layernorm.weight",
            "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
            "model.vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight",
            "model.vision_tower.encoder.layers.0.self_attn.v_proj.linear.weight",
            "model.vision_tower.encoder.layers.0.self_attn.q_norm.weight",
            "model.vision_tower.encoder.layers.0.self_attn.k_norm.weight",
            "model.vision_tower.encoder.layers.0.self_attn.o_proj.linear.weight",
            "model.vision_tower.encoder.layers.0.post_attention_layernorm.weight",
            "model.vision_tower.encoder.layers.0.pre_feedforward_layernorm.weight",
            "model.vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight",
            "model.vision_tower.encoder.layers.0.mlp.up_proj.linear.weight",
            "model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight",
            "model.vision_tower.encoder.layers.0.post_feedforward_layernorm.weight",
            "draft.fc.weight",
            "draft.hidden_norm.weight",
            "draft.norm.weight",
            "draft.layers.0.input_layernorm.weight",
            "draft.layers.0.post_attention_layernorm.weight",
            "draft.layers.0.self_attn.q_norm.weight",
            "draft.layers.0.self_attn.k_norm.weight",
            "draft.layers.0.self_attn.q_proj.weight",
            "draft.layers.0.self_attn.k_proj.weight",
            "draft.layers.0.self_attn.v_proj.weight",
            "draft.layers.0.self_attn.o_proj.weight",
            "draft.layers.0.mlp.gate_proj.weight",
            "draft.layers.0.mlp.up_proj.weight",
            "draft.layers.0.mlp.down_proj.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, g4_level, g4_ckpt)
            res = _run_cli("--recipe", str(g4_recipe), lvl, ckpt)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("layout:     gemma4\n", res.stdout)
            self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
            self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

            res_arch = _run_cli("--arch", "gemma4", "--recipe", str(g4_recipe), lvl, ckpt)
            self.assertEqual(res_arch.returncode, 0, res_arch.stderr + res_arch.stdout)
            self.assertIn("layout:     gemma4\n", res_arch.stdout)

    def test_ling32_air_vl_mtp_recipe(self):
        recipe = RECIPES_DIR / "ling-32-air-ktq-v-mtp.recipe"
        self.assertTrue(recipe.is_file(), f"missing recipe: {recipe}")
        level_bases = [
            "model.layers.0.attention.qkv_proj",
            "model.layers.0.attention.f_proj",
            "model.layers.0.attention.g_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.attention.q_proj",
            "model.layers.1.attention.dense",
            "model.layers.1.mlp.experts.0.gate_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.0.down_proj",
            "model.layers.42.attention.q_proj",
            "model.layers.42.attention.dense",
            "model.layers.42.mlp.experts.0.gate_proj",
            "model.layers.42.mlp.experts.0.up_proj",
            "model.layers.42.mlp.experts.0.down_proj",
            "model.layers.42.eh_proj",
            "lm_head",
        ]
        level_tensors = [t for b in level_bases for t in _roles(b)]
        ckpt_tensors = [
            "model.word_embeddings.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.attention.b_proj.weight",
            "model.layers.0.attention.q_conv1d.weight",
            "model.layers.0.attention.k_conv1d.weight",
            "model.layers.0.attention.v_conv1d.weight",
            "model.layers.0.attention.A_log",
            "model.layers.0.attention.dt_bias",
            "model.layers.0.attention.o_norm.weight",
            "model.layers.1.input_layernorm.weight",
            "model.layers.1.post_attention_layernorm.weight",
            "model.layers.1.attention.kv_a_proj_with_mqa.weight",
            "model.layers.1.attention.kv_a_layernorm.weight",
            "model.layers.1.attention.kv_b_proj.weight",
            "model.layers.1.attention.g_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.expert_bias",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
            "model.layers.42.input_layernorm.weight",
            "model.layers.42.post_attention_layernorm.weight",
            "model.layers.42.attention.kv_a_proj_with_mqa.weight",
            "model.layers.42.attention.kv_a_layernorm.weight",
            "model.layers.42.attention.kv_b_proj.weight",
            "model.layers.42.attention.g_proj.weight",
            "model.layers.42.mlp.gate.weight",
            "model.layers.42.mlp.gate.expert_bias",
            "model.layers.42.mlp.shared_experts.gate_proj.weight",
            "model.layers.42.mlp.shared_experts.up_proj.weight",
            "model.layers.42.mlp.shared_experts.down_proj.weight",
            "model.layers.42.enorm.weight",
            "model.layers.42.hnorm.weight",
            "model.layers.42.final_layernorm.weight",
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.blocks.0.norm1.bias",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.attn.qkv.bias",
            "model.visual.blocks.0.attn.proj.weight",
            "model.visual.blocks.0.attn.proj.bias",
            "model.visual.blocks.0.norm2.weight",
            "model.visual.blocks.0.norm2.bias",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.linear_fc1.bias",
            "model.visual.blocks.0.mlp.linear_fc2.weight",
            "model.visual.blocks.0.mlp.linear_fc2.bias",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "linear_proj.0.weight",
            "linear_proj.0.bias",
            "linear_proj.2.weight",
            "linear_proj.2.bias",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)
            res = _run_cli("--recipe", str(recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("layout:     ling (mtp layer 42)\n", res.stdout)
        self.assertIn("mtp.eh_proj.weight                ktqi   ->   3 tensor(s) from the level", res.stdout)
        self.assertIn("v.linear_proj.0.weight            cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

    def test_ornith_dflash_vision_recipes(self):
        level_bases = [
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.self_attn.k_proj",
            "model.language_model.layers.0.self_attn.v_proj",
            "model.language_model.layers.0.self_attn.o_proj",
            "model.language_model.layers.1.linear_attn.in_proj_qkv",
            "model.language_model.layers.1.linear_attn.in_proj_z",
            "model.language_model.layers.1.linear_attn.out_proj",
            "model.language_model.layers.1.mlp.experts.0.gate_proj",
            "model.language_model.layers.1.mlp.experts.0.up_proj",
            "model.language_model.layers.1.mlp.experts.0.down_proj",
            "lm_head",
        ]
        level_tensors = [t for b in level_bases for t in _roles(b)]
        trunk_and_vit_ckpt = [
            "lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.1.linear_attn.norm.weight",
            "model.language_model.layers.1.linear_attn.conv1d.weight",
            "model.language_model.layers.1.linear_attn.A_log",
            "model.language_model.layers.1.linear_attn.dt_bias",
            "model.language_model.layers.1.linear_attn.in_proj_a.weight",
            "model.language_model.layers.1.linear_attn.in_proj_b.weight",
            "model.language_model.layers.1.mlp.gate.weight",
            "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight",
            "model.language_model.layers.1.mlp.shared_expert.up_proj.weight",
            "model.language_model.layers.1.mlp.shared_expert.down_proj.weight",
            "model.language_model.layers.1.mlp.shared_expert_gate.weight",
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.blocks.0.norm1.bias",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.attn.qkv.bias",
            "model.visual.blocks.0.attn.proj.weight",
            "model.visual.blocks.0.attn.proj.bias",
            "model.visual.blocks.0.norm2.weight",
            "model.visual.blocks.0.norm2.bias",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.linear_fc1.bias",
            "model.visual.blocks.0.mlp.linear_fc2.weight",
            "model.visual.blocks.0.mlp.linear_fc2.bias",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc1.bias",
            "model.visual.merger.linear_fc2.weight",
            "model.visual.merger.linear_fc2.bias",
            "draft.fc.weight",
            "draft.layers.0.self_attn.q_proj.weight",
            "draft.layers.0.self_attn.k_proj.weight",
            "draft.layers.0.self_attn.v_proj.weight",
            "draft.layers.0.self_attn.o_proj.weight",
            "draft.layers.0.mlp.gate_proj.weight",
            "draft.layers.0.mlp.up_proj.weight",
            "draft.layers.0.mlp.down_proj.weight",
        ]
        vision_rules = [
            "v.patch.weight", "v.patch.bias", "v.pos.weight",
            "v.blk.*.norm1.weight", "v.blk.*.norm1.bias",
            "v.blk.*.qkv.weight", "v.blk.*.qkv.bias",
            "v.blk.*.proj.weight", "v.blk.*.proj.bias",
            "v.blk.*.norm2.weight", "v.blk.*.norm2.bias",
            "v.blk.*.fc1.weight", "v.blk.*.fc1.bias",
            "v.blk.*.fc2.weight", "v.blk.*.fc2.bias",
            "v.merger.norm.weight", "v.merger.norm.bias",
            "v.merger.fc1.weight", "v.merger.fc1.bias",
            "v.merger.fc2.weight", "v.merger.fc2.bias",
        ]
        cases = [
            ("ornith-15-35b-a3b-ktq-k4-df.recipe", False),
            ("ornith-15-35b-a3b-ktq-k4-df2.recipe", True),
            ("ornith-15-122b-ktq-k4-df2.recipe", True),
        ]
        for fname, is_df2 in cases:
            recipe = RECIPES_DIR / fname
            text = recipe.read_text(encoding="utf-8")
            self.assertNotIn("data/", text, fname)
            self.assertNotIn("plugin/", text, fname)
            for vr in vision_rules:
                self.assertIn(vr, text, f"{fname} missing {vr}")
            if is_df2:
                self.assertFalse(
                    any(line.lstrip().startswith("dflash.rerank_head.weight") for line in text.splitlines()),
                    f"{fname} should not carry dflash.rerank_head.weight",
                )
            with tempfile.TemporaryDirectory() as tmp:
                lvl, ckpt = _write_pair(tmp, level_tensors, trunk_and_vit_ckpt)
                res = _run_cli("--recipe", str(recipe), lvl, ckpt)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("layout:     qwen35\n", res.stdout)
            self.assertIn("v.patch.weight                    cast   ->   1 tensor(s) from the checkpoint", res.stdout)
            self.assertIn("v.merger.fc2.bias                 cast   ->   1 tensor(s) from the checkpoint", res.stdout)
            self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
            self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

    def test_qwen4_35b_a3b_df2_recipe(self):
        df2_recipe = RECIPES_DIR / "qwen4-35b-a3b-ktq-df2.recipe"
        self.assertTrue(df2_recipe.is_file(), f"missing {df2_recipe}")
        text = df2_recipe.read_text(encoding="utf-8")
        self.assertFalse(
            any(line.lstrip().startswith("dflash.rerank_head.weight") for line in text.splitlines()),
            "qwen4-35b-a3b-ktq-df2.recipe should use ktqi_rerank instead of dflash.rerank_head.weight",
        )
        level_bases = [
            "model.language_model.layers.0.linear_attn.in_proj_qkv",
            "model.language_model.layers.0.linear_attn.in_proj_z",
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.language_model.layers.3.self_attn.q_proj",
            "model.language_model.layers.3.self_attn.k_proj",
            "model.language_model.layers.3.self_attn.v_proj",
            "model.language_model.layers.3.self_attn.o_proj",
            "model.language_model.layers.0.mlp.experts.0.gate_proj",
            "model.language_model.layers.0.mlp.experts.0.up_proj",
            "model.language_model.layers.0.mlp.experts.0.down_proj",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj",
            "model.language_model.layers.0.mlp.shared_expert.up_proj",
            "model.language_model.layers.0.mlp.shared_expert.down_proj",
            "lm_head",
        ]
        q4_level = [t for b in level_bases for t in _roles(b)]
        q4_ckpt = [
            "lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight",
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
            "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
            "model.language_model.layers.0.linear_attn.norm.weight",
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.0.linear_attn.dt_bias",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.value_proj.weight",
            "model.language_model.layers.1.ple.norm_key.weight",
            "model.language_model.layers.1.ple.norm_query.weight",
            "model.language_model.layers.1.ple.norm_conv.weight",
            "model.language_model.layers.1.ple.conv1d.weight",
            "model.language_model.layers.3.self_attn.q_norm.weight",
            "model.language_model.layers.3.self_attn.k_norm.weight",
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
            "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight",
            "draft.fc.weight",
            "draft.layers.0.self_attn.q_proj.weight",
            "draft.layers.0.self_attn.k_proj.weight",
            "draft.layers.0.self_attn.v_proj.weight",
            "draft.layers.0.self_attn.o_proj.weight",
            "draft.layers.0.mlp.gate_proj.weight",
            "draft.layers.0.mlp.up_proj.weight",
            "draft.layers.0.mlp.down_proj.weight",
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.blocks.0.norm1.bias",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.attn.qkv.bias",
            "model.visual.blocks.0.attn.proj.weight",
            "model.visual.blocks.0.attn.proj.bias",
            "model.visual.blocks.0.norm2.weight",
            "model.visual.blocks.0.norm2.bias",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.linear_fc1.bias",
            "model.visual.blocks.0.mlp.linear_fc2.weight",
            "model.visual.blocks.0.mlp.linear_fc2.bias",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc1.bias",
            "model.visual.merger.linear_fc2.weight",
            "model.visual.merger.linear_fc2.bias",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, q4_level, q4_ckpt)
            res = _run_cli("--arch", "qwen4moe", "--recipe", str(df2_recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

    def test_qwen4_35b_a3b_hybrid_df2_recipe(self):
        hybrid_recipe = RECIPES_DIR / "qwen4-35b-a3b-ktq-hybrid-df2.recipe"
        self.assertTrue(hybrid_recipe.is_file(), f"missing {hybrid_recipe}")
        text = hybrid_recipe.read_text(encoding="utf-8")
        self.assertFalse(
            any(line.lstrip().startswith("dflash.rerank_head.weight") for line in text.splitlines()),
            "hybrid recipe should share unrotated i8 output.weight directly with logit_rerank",
        )
        self.assertTrue(
            any(line.lstrip().startswith("blk.*.ssm_inz.weight") and "transform=fwht128" in line
                for line in text.splitlines()),
            "hybrid recipe should fuse GDN in_proj_qkv + in_proj_z into rotated i8 ssm_inz",
        )
        self.assertTrue(
            any(line.lstrip().startswith("output.weight") and "codes=i8" in line and "transform=" not in line
                for line in text.splitlines()),
            "hybrid recipe output.weight must be unrotated i8 for stock logit_rerank",
        )
        level_bases = [
            "model.language_model.layers.0.mlp.experts.0.gate_proj",
            "model.language_model.layers.0.mlp.experts.0.up_proj",
            "model.language_model.layers.0.mlp.experts.0.down_proj",
        ]
        q4_level = [t for b in level_bases for t in _roles(b)]
        q4_ckpt = [
            "lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight",
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
            "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "model.language_model.layers.0.linear_attn.norm.weight",
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.0.linear_attn.dt_bias",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.value_proj.weight",
            "model.language_model.layers.1.ple.norm_key.weight",
            "model.language_model.layers.1.ple.norm_query.weight",
            "model.language_model.layers.1.ple.norm_conv.weight",
            "model.language_model.layers.1.ple.conv1d.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.k_proj.weight",
            "model.language_model.layers.3.self_attn.v_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.layers.3.self_attn.q_norm.weight",
            "model.language_model.layers.3.self_attn.k_norm.weight",
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
            "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight",
            "draft.fc.weight",
            "draft.layers.0.self_attn.q_proj.weight",
            "draft.layers.0.self_attn.k_proj.weight",
            "draft.layers.0.self_attn.v_proj.weight",
            "draft.layers.0.self_attn.o_proj.weight",
            "draft.layers.0.mlp.gate_proj.weight",
            "draft.layers.0.mlp.up_proj.weight",
            "draft.layers.0.mlp.down_proj.weight",
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.blocks.0.norm1.bias",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.attn.qkv.bias",
            "model.visual.blocks.0.attn.proj.weight",
            "model.visual.blocks.0.attn.proj.bias",
            "model.visual.blocks.0.norm2.weight",
            "model.visual.blocks.0.norm2.bias",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.linear_fc1.bias",
            "model.visual.blocks.0.mlp.linear_fc2.weight",
            "model.visual.blocks.0.mlp.linear_fc2.bias",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc1.bias",
            "model.visual.merger.linear_fc2.weight",
            "model.visual.merger.linear_fc2.bias",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, q4_level, q4_ckpt)
            res = _run_cli("--arch", "qwen4moe", "--recipe", str(hybrid_recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

    def test_hy4_layout_auto_and_strict_json(self):
        hy4_recipe = REPO_ROOT / "plugins" / "ktquant" / "recipes" / "hy4-flash-ktq.recipe"
        hy4_level = [
            "model.layers.1.mlp.experts.0.gate_proj.trellis",
            "model.layers.1.mlp.experts.0.gate_proj.suh",
            "model.layers.1.mlp.experts.0.gate_proj.svh",
            "model.layers.1.mlp.experts.0.up_proj.trellis",
            "model.layers.1.mlp.experts.0.up_proj.suh",
            "model.layers.1.mlp.experts.0.up_proj.svh",
            "model.layers.1.mlp.experts.0.down_proj.trellis",
            "model.layers.1.mlp.experts.0.down_proj.suh",
            "model.layers.1.mlp.experts.0.down_proj.svh",
        ]
        hy4_ckpt = [
            "model.layers.0.self_attn.q_a_proj.weight",
            "model.layers.0.self_attn.q_b_proj.weight",
            "model.layers.0.self_attn.linear_gate.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
            "model.layers.1.mlp.routed_expert_down_proj.weight",
            "model.layers.1.mlp.routed_expert_up_proj.weight",
            "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
            "lm_head.weight",
            "model.dfly_layers.0.self_attn.q_a_proj.weight",
            "model.dfly_layers.0.self_attn.q_b_proj.weight",
            "model.dfly_layers.0.self_attn.linear_gate.weight",
            "model.dfly_layers.0.self_attn.o_proj.weight",
            "model.dfly_layers.0.mlp.gate_proj.weight",
            "model.dfly_layers.0.mlp.up_proj.weight",
            "model.dfly_layers.0.mlp.down_proj.weight",
            "model.dfly_layers.mtp_fusion.eh_proj.weight",
            "model.dfly_layers.hidden_correction.gate_proj.weight",
            "model.dfly_layers.hidden_correction.up_proj.weight",
            "model.dfly_layers.hidden_correction.down_proj.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, hy4_level, hy4_ckpt)
            res_auto = _run_cli("--strict", "--json", "--recipe", str(hy4_recipe), lvl, ckpt)
            res_exp = _run_cli("--arch", "hy4", "--strict", "--json", "--recipe", str(hy4_recipe), lvl, ckpt)
        for res in (res_auto, res_exp):
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            data = json.loads(res.stdout)
            self.assertEqual(data["layout"], "hy4")
            self.assertTrue(data["ok"])
            self.assertEqual(data["untaken_level"], [])
            self.assertEqual(data["untaken_ckpt"], [])
            self.assertEqual(data["skipped_rules"], [])

    def test_hy41_dfly21_recipe_strict_json(self):
        hy41_recipe = REPO_ROOT / "plugins" / "ktquant" / "recipes" / "hy41-flash-ktq.recipe"
        hy41_level = [
            "model.layers.1.mlp.experts.0.gate_proj.trellis",
            "model.layers.1.mlp.experts.0.gate_proj.suh",
            "model.layers.1.mlp.experts.0.gate_proj.svh",
            "model.layers.1.mlp.experts.0.up_proj.trellis",
            "model.layers.1.mlp.experts.0.up_proj.suh",
            "model.layers.1.mlp.experts.0.up_proj.svh",
            "model.layers.1.mlp.experts.0.down_proj.trellis",
            "model.layers.1.mlp.experts.0.down_proj.suh",
            "model.layers.1.mlp.experts.0.down_proj.svh",
        ]
        hy41_ckpt = [
            "model.layers.0.self_attn.q_a_proj.weight",
            "model.layers.0.self_attn.q_b_proj.weight",
            "model.layers.0.self_attn.linear_gate.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
            "model.layers.1.mlp.routed_expert_down_proj.weight",
            "model.layers.1.mlp.routed_expert_up_proj.weight",
            "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
            "lm_head.weight",
            "model.dfly_layers.0.self_attn.q_a_proj.weight",
            "model.dfly_layers.0.self_attn.q_b_proj.weight",
            "model.dfly_layers.0.self_attn.linear_gate.weight",
            "model.dfly_layers.0.self_attn.o_proj.weight",
            "model.dfly_layers.0.mlp.gate_proj.weight",
            "model.dfly_layers.0.mlp.up_proj.weight",
            "model.dfly_layers.0.mlp.down_proj.weight",
            "model.dfly_layers.mtp_fusion.eh_proj.weight",
            "model.dfly_layers.logit_correction.gate_proj.weight",
            "model.dfly_layers.logit_correction.up_proj.weight",
            "model.dfly_layers.logit_correction.down_proj.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, hy41_level, hy41_ckpt)
            res = _run_cli("--strict", "--json", "--recipe", str(hy41_recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        data = json.loads(res.stdout)
        self.assertEqual(data["layout"], "hy4")
        self.assertTrue(data["ok"])
        self.assertEqual(data["untaken_level"], [])
        self.assertEqual(data["untaken_ckpt"], [])
        self.assertEqual(data["skipped_rules"], [])

    def test_qwen35_dense_mlp_mtp_stems_strict_and_option_validation(self):
        recipe_text = "\n".join([
            "blk.*.ffn_gate_up.weight ktqi src=lvl codebook=mad rate=4",
            "blk.*.ffn_down.weight    ktqi src=lvl codebook=mad rate=4.25",
            "mtp.mlp_gate.weight      ktqi src=lvl codebook=mad rate=0.5",
            "mtp.mlp_up.weight        ktqi src=lvl codebook=mad rate=0.125",
            "mtp.mlp_down.weight      ktqi src=lvl codebook=mad rate=8",
            "mtp.fc.weight            ktqi src=lvl codebook=mad rate=0.875",
            "output_norm.weight       cast  dtype=f32",
        ]) + "\n"
        level = [
            "model.language_model.layers.0.mlp.gate_proj.trellis",
            "model.language_model.layers.0.mlp.gate_proj.suh",
            "model.language_model.layers.0.mlp.gate_proj.svh",
            "model.language_model.layers.0.mlp.up_proj.trellis",
            "model.language_model.layers.0.mlp.up_proj.suh",
            "model.language_model.layers.0.mlp.up_proj.svh",
            "model.language_model.layers.0.mlp.down_proj.trellis",
            "model.language_model.layers.0.mlp.down_proj.suh",
            "model.language_model.layers.0.mlp.down_proj.svh",
            "mtp.layers.0.mlp.gate_proj.trellis",
            "mtp.layers.0.mlp.gate_proj.suh",
            "mtp.layers.0.mlp.gate_proj.svh",
            "mtp.layers.0.mlp.up_proj.trellis",
            "mtp.layers.0.mlp.up_proj.suh",
            "mtp.layers.0.mlp.up_proj.svh",
            "mtp.layers.0.mlp.down_proj.trellis",
            "mtp.layers.0.mlp.down_proj.suh",
            "mtp.layers.0.mlp.down_proj.svh",
            "mtp.fc.trellis",
            "mtp.fc.suh",
            "mtp.fc.svh",
        ]
        ckpt = ["model.language_model.norm.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            rec = Path(tmp) / "dense.recipe"
            rec.write_text(recipe_text, encoding="utf-8")
            lvl, ckpt_dir = _write_pair(tmp, level, ckpt)

            res_ok = _run_cli("--arch", "qwen35", "--strict", "--json", "--recipe", str(rec), lvl, ckpt_dir)
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr + res_ok.stdout)
            data = json.loads(res_ok.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["untaken_level"], [])
            self.assertEqual(data["untaken_ckpt"], [])

            # Untaken checkpoint tensor must fail under --strict.
            strict_dir = Path(tmp) / "strict_fail"
            strict_dir.mkdir()
            lvl2, ckpt_dir2 = _write_pair(str(strict_dir), level, ckpt + ["extra.unmapped.weight"])
            res_strict = _run_cli("--arch", "qwen35", "--strict", "--json", "--recipe", str(rec), lvl2, ckpt_dir2)
            self.assertEqual(res_strict.returncode, 1)
            fail_data = json.loads(res_strict.stdout)
            self.assertFalse(fail_data["ok"])
            self.assertEqual(fail_data["untaken_ckpt"], ["extra.unmapped.weight"])

            # Invalid rate (non-canonical spelling, out of range, or not a 1/8 step),
            # invalid rows, and invalid strict_stamp are refused.
            for bad_line in (
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad rate=4.0\n",
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad rate=1.0\n",
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad rate=8.0\n",
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad rate=4.250\n",
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad rate=0\n",
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad rate=0.0625\n",
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad rate=8.125\n",
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad rate=4.1\n",
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad rows=bad\n",
                "blk.*.ffn_down.weight ktqi src=lvl codebook=mad strict_stamp=2\n",
            ):
                bad_rec = Path(tmp) / "bad.recipe"
                bad_rec.write_text(bad_line, encoding="utf-8")
                res_bad = _run_cli("--validate-only", str(bad_rec))
                self.assertNotEqual(res_bad.returncode, 0, f"expected refusal for {bad_line!r}")

    def test_qwen4exp_arch_hy4_ktq_stems_and_gemma4_ple_model_proj(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. --arch qwen4exp resolves to qwen35 layout.
            q4_rec = Path(tmp) / "q4exp.recipe"
            q4_rec.write_text("blk.*.ffn_down.weight ktqi src=lvl codebook=mad rate=0.5\n", encoding="utf-8")
            lvl, ckpt = _write_pair(
                tmp,
                [
                    "model.language_model.layers.0.mlp.down_proj.trellis",
                    "model.language_model.layers.0.mlp.down_proj.suh",
                    "model.language_model.layers.0.mlp.down_proj.svh",
                ],
                [],
            )
            res_q4 = _run_cli("--arch", "qwen4exp", "--strict", "--json", "--recipe", str(q4_rec), lvl, ckpt)
            self.assertEqual(res_q4.returncode, 0, res_q4.stderr + res_q4.stdout)
            self.assertEqual(json.loads(res_q4.stdout)["layout"], "qwen35")

            # 2. hy4 accepts trunk + dfly ktqi stems (cub/mad) and refuses unknown bogus stems.
            hy4_good = Path(tmp) / "hy4_good_ktqi.recipe"
            hy4_good.write_text(
                "blk.*.attn_q_a.weight            ktqi src=lvl codebook=cub rate=5\n"
                "blk.*.attn_gate.weight           ktqi src=lvl codebook=cub rate=5\n"
                "blk.*.ffn_latent_in.weight       ktqi src=lvl codebook=cub rate=5.5\n"
                "blk.*.ffn_gate_up_exps.*.weight  ktqi src=lvl codebook=cub rate=4.5\n"
                "blk.*.ffn_down_exps.*.weight     ktqi src=lvl codebook=cub rate=4.5\n"
                "dfly.blk.*.attn_q_b.weight       ktqi src=lvl codebook=cub rate=5\n"
                "dfly.fusion.weight               ktqi src=lvl codebook=cub rate=6\n"
                "dfly.correct_out.weight          ktqi src=lvl codebook=cub rate=6\n",
                encoding="utf-8",
            )
            hy4_dir = Path(tmp) / "hy4_case"
            hy4_dir.mkdir()
            hy4_lvl_bases = [
                "model.layers.0.self_attn.q_a_proj",
                "model.layers.0.self_attn.linear_gate",
                "model.layers.0.mlp.routed_expert_down_proj",
                "model.layers.0.mlp.experts.0.gate_proj",
                "model.layers.0.mlp.experts.0.up_proj",
                "model.layers.0.mlp.experts.0.down_proj",
                "model.dfly_layers.0.self_attn.q_b_proj",
                "model.dfly_layers.mtp_fusion.eh_proj",
                "model.dfly_layers.logit_correction.out_proj",
            ]
            h_lvl, h_ckpt = _write_pair(
                str(hy4_dir),
                [t for b in hy4_lvl_bases for t in _roles(b)],
                [],
            )
            res_hy4_ok = _run_cli(
                "--arch", "hy4", "--strict", "--json",
                "--act-set", "ktq.act.*=i8g128",
                "--act-set", "ktq.act.dfly.blk.0.attn_q_b.weight=f16",
                "--recipe", str(hy4_good), h_lvl, h_ckpt,
            )
            self.assertEqual(res_hy4_ok.returncode, 0, res_hy4_ok.stderr + res_hy4_ok.stdout)
            self.assertTrue(json.loads(res_hy4_ok.stdout)["ok"])

            hy4_bad = Path(tmp) / "hy4_bad_ktqi.recipe"
            hy4_bad.write_text("blk.*.bogus_proj.weight ktqi src=lvl codebook=mad\n", encoding="utf-8")
            res_hy4 = _run_cli("--arch", "hy4", "--recipe", str(hy4_bad), h_lvl, h_ckpt)
            self.assertNotEqual(res_hy4.returncode, 0)
            self.assertIn("not one the mapping knows", res_hy4.stderr)

            # 2b. nemochonk / mistrallarge5 mtp.blk.*.ffn_*_exps.*.weight ktqi codebook=cub globs resolve cleanly.
            mtp_exp_globs = ktq_recipe_check.ktq_globs("mtp.blk.92.ffn_up_exps.*.weight", layout="nemochonk")
            self.assertIn("mtp_layers.0.experts.*.w1.trellis", mtp_exp_globs)
            self.assertIn("mtp.layers.0.mlp.experts.*.up_proj.trellis", mtp_exp_globs)
            self.assertEqual(
                ktq_recipe_check.detect_layout(["layers.0.experts.0.w1.trellis"], []),
                ("nemochonk", None),
            )

            # 3. gemma4 accepts ple_gate, ple_proj, and ple_model_proj under ktqi.
            g4_rec = Path(tmp) / "g4_ple.recipe"
            g4_rec.write_text(
                "blk.*.ple_gate.weight   ktqi src=lvl codebook=mad rate=0.75\n"
                "blk.*.ple_proj.weight   ktqi src=lvl codebook=mad rate=0.75\n"
                "ple_model_proj.weight   ktqi src=lvl codebook=mad rate=4\n",
                encoding="utf-8",
            )
            g4_dir = Path(tmp) / "g4_case"
            g4_dir.mkdir()
            g_lvl, g_ckpt = _write_pair(
                str(g4_dir),
                [
                    "model.language_model.layers.0.per_layer_input_gate.trellis",
                    "model.language_model.layers.0.per_layer_input_gate.suh",
                    "model.language_model.layers.0.per_layer_input_gate.svh",
                    "model.language_model.layers.0.per_layer_projection.trellis",
                    "model.language_model.layers.0.per_layer_projection.suh",
                    "model.language_model.layers.0.per_layer_projection.svh",
                    "model.language_model.per_layer_model_projection.trellis",
                    "model.language_model.per_layer_model_projection.suh",
                    "model.language_model.per_layer_model_projection.svh",
                ],
                [],
            )
            res_g4 = _run_cli("--arch", "gemma4", "--strict", "--json", "--recipe", str(g4_rec), g_lvl, g_ckpt)
            self.assertEqual(res_g4.returncode, 0, res_g4.stderr + res_g4.stdout)
            self.assertTrue(json.loads(res_g4.stdout)["ok"])

    def test_stable_dense_gemma4_and_qwen35_recipes_strict(self):
        recipes_dir = REPO_ROOT / "plugins" / "ktquant" / "recipes"
        g4_dense_level = [
            f"model.language_model.layers.0.{p}{r}"
            for p in (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            )
            for r in (".trellis", ".suh", ".svh")
        ]
        g4_dense_ckpt = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.pre_feedforward_layernorm.weight",
            "model.language_model.layers.0.post_feedforward_layernorm.weight",
            "model.language_model.layers.0.layer_scalar",
            "model.vision_tower.patch_embedder.input_proj.weight",
        ]
        g4_e4b_ckpt = g4_dense_ckpt + [
            "model.language_model.embed_tokens_per_layer.weight",
            "model.language_model.per_layer_model_projection.weight",
            "model.language_model.per_layer_projection_norm.weight",
            "model.language_model.layers.0.per_layer_input_gate.weight",
            "model.language_model.layers.0.per_layer_projection.weight",
            "model.language_model.layers.0.post_per_layer_input_norm.weight",
        ]
        q35_dense_level = [
            f"model.language_model.layers.0.{p}{r}"
            for p in (
                "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            )
            for r in (".trellis", ".suh", ".svh")
        ] + [
            f"model.language_model.layers.3.{p}{r}"
            for p in (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            )
            for r in (".trellis", ".suh", ".svh")
        ] + [
            f"mtp.layers.0.{p}{r}"
            for p in (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            )
            for r in (".trellis", ".suh", ".svh")
        ] + [
            f"{base}{r}" for base in ("lm_head", "mtp.fc") for r in (".trellis", ".suh", ".svh")
        ]
        q35_dense_ckpt = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.linear_attn.norm.weight",
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.0.linear_attn.dt_bias",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "model.language_model.layers.3.self_attn.q_norm.weight",
            "model.language_model.layers.3.self_attn.k_norm.weight",
            "mtp.norm.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "model.visual.patch_embed.proj.weight",
        ]

        cases = [
            ("gemma4-31b-ktq.recipe", "gemma4", g4_dense_level, g4_dense_ckpt),
            ("gemma4-12b-ktq.recipe", "gemma4", g4_dense_level, g4_dense_ckpt),
            ("gemma4-e4b-ktq.recipe", "gemma4", g4_dense_level, g4_e4b_ckpt),
            ("qwen35-27b-ktq.recipe", "qwen35", q35_dense_level, q35_dense_ckpt),
            ("qwen35-9b-ktq.recipe", "qwen35", q35_dense_level, q35_dense_ckpt),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for rname, arch, lvl_names, ckpt_names in cases:
                case_dir = Path(tmp) / rname
                case_dir.mkdir()
                lvl, ckpt = _write_pair(str(case_dir), lvl_names, ckpt_names)
                res = _run_cli(
                    "--arch", arch, "--strict", "--json",
                    "--recipe", str(recipes_dir / rname), lvl, ckpt,
                )
                self.assertEqual(res.returncode, 0, f"{rname}: {res.stderr}\n{res.stdout}")
                data = json.loads(res.stdout)
                self.assertTrue(data["ok"], f"{rname}: {data}")
                self.assertEqual(data["untaken_level"], [], rname)
                self.assertEqual(data["untaken_ckpt"], [], rname)

    def test_all_checked_in_recipes_validate_cleanly(self):
        recipes = sorted((REPO_ROOT / "plugins" / "ktquant" / "recipes").glob("*.recipe"))
        self.assertGreaterEqual(len(recipes), 10)
        res = _run_cli("--validate-only", "--json", *[str(p) for p in recipes])
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        data = json.loads(res.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["recipes"]), len(recipes))
        for item in data["recipes"]:
            self.assertGreater(item["rules"], 0)
            self.assertGreater(item["ktqi_rules"], 0)

    def test_legacy_exl3i_recipe_alias_dual_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = Path(tmp) / "legacy.recipe"
            rec.write_text(
                "blk.*.ffn_down.weight exl3i src=lvl codebook=mad rate=4.25\n"
                "output_norm.weight    cast  dtype=f32\n",
                encoding="utf-8",
            )
            res = _run_cli("--validate-only", "--json", str(rec))
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            data = json.loads(res.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["recipes"][0]["ktqi_rules"], 1)

    def test_ktq_hpack_recipe_validation_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "hpack_good.recipe"
            good.write_text(
                "token_embd.weight        ktq_hpack payload=i8 scale=bf16 group=0 ratio=0.80\n"
                "blk.*.ple_ngram.weight   ktq_hpack payload=fp8_e4m3 scale=bf16 group=-1\n"
                "blk.*.engram_table.weight ktq_hpack payload=bf16 ratio=0.75\n"
                "blk.*.ffn_down.weight    ktqi src=lvl codebook=mad rate=4\n",
                encoding="utf-8",
            )
            res = _run_cli("--validate-only", "--json", str(good))
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            data = json.loads(res.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["recipes"][0]["rules"], 4)

            for idx, line in enumerate((
                "token_embd.weight ktq_hpack payload=bad\n",
                "token_embd.weight ktq_hpack payload=i8 scale=f16\n",
                "token_embd.weight ktq_hpack payload=i8 group=-1\n",
                "token_embd.weight ktq_hpack payload=bf16 group=32\n",
                "token_embd.weight ktq_hpack payload=i8 ratio=1.2\n",
                "token_embd.weight ktq_hpack foo=bar\n",
            )):
                bad = Path(tmp) / f"hpack_bad_{idx}.recipe"
                bad.write_text(line, encoding="utf-8")
                res_b = _run_cli("--validate-only", str(bad))
                self.assertNotEqual(res_b.returncode, 0, f"expected refusal for: {line}")

    def test_ktq_eblock_recipe_validation_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "eblock_good.recipe"
            good.write_text(
                "blk.*.engram_table.weight ktq_eblock\n"
                "blk.*.ple_ngram.weight    ktq_eblock exc=0.01\n",
                encoding="utf-8",
            )
            res = _run_cli("--validate-only", "--json", str(good))
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertEqual(json.loads(res.stdout)["recipes"][0]["rules"], 2)
            for idx, opt in enumerate(("exc=1.5", "exc=-1", "exc=x", "payload=bf16")):
                bad = Path(tmp) / f"eblock_bad_{idx}.recipe"
                bad.write_text(f"blk.*.engram_table.weight ktq_eblock {opt}\n", encoding="utf-8")
                res_b = _run_cli("--validate-only", str(bad))
                self.assertNotEqual(res_b.returncode, 0, f"expected refusal for: {opt}")

    def test_heph_recipe_validation_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "heph_good.recipe"
            good.write_text("blk.*.ffn_*_exps.*.weight heph src=/tmp/encode\n", encoding="utf-8")
            res = _run_cli("--validate-only", "--json", str(good))
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            for idx, opt in enumerate(("", "src=", "src=/tmp/encode rate=3")):
                bad = Path(tmp) / f"heph_bad_{idx}.recipe"
                bad.write_text(f"blk.*.ffn_*_exps.*.weight heph {opt}\n", encoding="utf-8")
                res_b = _run_cli("--validate-only", str(bad))
                self.assertNotEqual(res_b.returncode, 0, f"expected refusal for: {opt}")

    def test_museglimmer_base_and_selective_a8_recipes_and_act_overrides(self):
        base_recipe = RECIPES_DIR / "muse-glimmer-1.5-30b-ktq.recipe"
        s1_recipe = RECIPES_DIR / "muse-glimmer-1.5-30b-ktq-selective-a8-s1.recipe"
        s2_recipe = RECIPES_DIR / "muse-glimmer-1.5-30b-ktq-selective-a8-s2.recipe"
        for p in (base_recipe, s1_recipe, s2_recipe):
            self.assertTrue(p.is_file(), f"missing recipe: {p}")

        # Build a realistic 52-layer Muse Glimmer 1.5 level + checkpoint inventory (vision + DFlash-2).
        level_bases = []
        ckpt_tensors = [
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
            "model.language_model.norm.weight",
            "model.vision_tower.patch_embedder.patch_embedding.weight",
            "model.vision_tower.patch_embedder.position_embedding_table.weight",
            "model.vision_tower.ln_pre.weight",
            "model.vision_tower.ln_pre.bias",
            "model.vision_tower.layers.0.norm1.weight",
            "model.vision_tower.layers.0.norm1.bias",
            "model.vision_tower.layers.0.attn.q_proj.weight",
            "model.vision_tower.layers.0.attn.k_proj.weight",
            "model.vision_tower.layers.0.attn.v_proj.weight",
            "model.vision_tower.layers.0.attn.q_proj.bias",
            "model.vision_tower.layers.0.attn.k_proj.bias",
            "model.vision_tower.layers.0.attn.v_proj.bias",
            "model.vision_tower.layers.0.attn.proj.weight",
            "model.vision_tower.layers.0.attn.proj.bias",
            "model.vision_tower.layers.0.norm2.weight",
            "model.vision_tower.layers.0.norm2.bias",
            "model.vision_tower.layers.0.mlp.fc1.weight",
            "model.vision_tower.layers.0.mlp.fc1.bias",
            "model.vision_tower.layers.0.mlp.fc2.weight",
            "model.vision_tower.layers.0.mlp.fc2.bias",
            "model.vision_tower.ln_post.weight",
            "model.vision_tower.ln_post.bias",
            "model.vision_adapter.fc1.weight",
            "model.vision_adapter.fc2.weight",
            "model.vision_projection.weight",
            "draft.fc.weight",
            "draft.hidden_norm.weight",
            "draft.norm.weight",
            "draft.candidate_selector.hidden_projection.weight",
            "draft.candidate_selector.predecessor_codebook",
            "draft.candidate_selector.successor_codebook",
            "draft.layers.0.input_layernorm.weight",
            "draft.layers.0.post_attention_layernorm.weight",
            "draft.layers.0.self_attn.q_norm.weight",
            "draft.layers.0.self_attn.k_norm.weight",
            "draft.layers.0.self_attn.q_proj.weight",
            "draft.layers.0.self_attn.k_proj.weight",
            "draft.layers.0.self_attn.v_proj.weight",
            "draft.layers.0.self_attn.o_proj.weight",
            "draft.layers.0.mlp.gate_proj.weight",
            "draft.layers.0.mlp.up_proj.weight",
            "draft.layers.0.mlp.down_proj.weight",
            "draft.layers.0.attention_conv.kernel_projection.weight",
            "draft.layers.0.attention_conv.base_kernel",
            "draft.layers.0.mlp_conv.kernel_projection.weight",
            "draft.layers.0.mlp_conv.base_kernel",
        ]
        for li in range(52):
            pre = f"model.language_model.layers.{li}"
            level_bases.extend([
                f"{pre}.self_attn.q_proj",
                f"{pre}.self_attn.gate_proj",
                f"{pre}.self_attn.k_proj",
                f"{pre}.self_attn.v_proj",
                f"{pre}.self_attn.o_proj",
                f"{pre}.mlp.gate_proj",
                f"{pre}.mlp.up_proj",
                f"{pre}.mlp.down_proj",
            ])
            ckpt_tensors.extend([
                f"{pre}.input_layernorm.weight",
                f"{pre}.post_attention_layernorm.weight",
                f"{pre}.pre_feedforward_layernorm.weight",
                f"{pre}.post_feedforward_layernorm.weight",
            ])
        level_tensors = [t for b in level_bases for t in _roles(b)]

        self.assertEqual(
            ktq_recipe_check.detect_layout(level_tensors, ckpt_tensors),
            ("museglimmer", None),
        )
        # Gemma 4 vision_tower without Muse markers must still detect as gemma4.
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                [],
                [
                    "model.vision_tower.patch_embedder.input_proj.weight",
                    "model.language_model.layers.0.pre_feedforward_layernorm.weight",
                ],
            ),
            ("gemma4", None),
        )

        s1_f16 = [f"blk.{li}.ffn_down.weight" for li in range(8)]
        s2_f16 = [
            "blk.5.attn_output.weight",
            "blk.48.attn_output.weight",
            *[
                f"blk.{li}.ffn_down.weight"
                for li in (0, 1, 2, 3, 4, 5, 6, 7, 11, 19, 22, 23, 24, 26, 30, 33, 34, 40, 41, 42, 43, 44, 45, 47)
            ],
        ]
        s1_flags = ["--act-set", "ktq.act.*=a8g128"]
        for w in s1_f16:
            s1_flags.extend(["--act-set", f"ktq.act.{w}=f16"])
        s2_flags = ["--act-set", "ktq.act.*=a8g128"]
        for w in s2_f16:
            s2_flags.extend(["--act-set", f"ktq.act.{w}=f16"])

        # Precedence unit check matching ktq_act_of() in ktq_dense_op.h.
        act_map = {"ktq.act.*": "a8g128", "ktq.act.blk.0.ffn_down.weight": "f16"}
        self.assertEqual(ktq_recipe_check.resolve_ktq_act("blk.0.ffn_down.weight", act_map), "f16")
        self.assertEqual(ktq_recipe_check.resolve_ktq_act("blk.8.ffn_down.weight", act_map), "a8g128")
        self.assertEqual(ktq_recipe_check.resolve_ktq_act("blk.0.attn_q.weight", act_map), "a8g128")

        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)

            res_base = _run_cli("--strict", "--json", "--recipe", str(base_recipe), lvl, ckpt)
            self.assertEqual(res_base.returncode, 0, res_base.stderr + res_base.stdout)
            d_base = json.loads(res_base.stdout)
            self.assertEqual(d_base["layout"], "museglimmer")
            self.assertTrue(d_base["ok"])
            self.assertEqual(d_base["untaken_level"], [])
            self.assertEqual(d_base["untaken_ckpt"], [])

            res_s1 = _run_cli("--strict", "--json", "--recipe", str(s1_recipe), *s1_flags, lvl, ckpt)
            self.assertEqual(res_s1.returncode, 0, res_s1.stderr + res_s1.stdout)
            d_s1 = json.loads(res_s1.stdout)
            self.assertTrue(d_s1["ok"])
            self.assertEqual(d_s1["act_overrides"]["wildcard"], "a8g128")
            self.assertEqual(len(d_s1["act_overrides"]["f16_overrides"]), 8)

            res_s2 = _run_cli("--strict", "--json", "--recipe", str(s2_recipe), *s2_flags, lvl, ckpt)
            self.assertEqual(res_s2.returncode, 0, res_s2.stderr + res_s2.stdout)
            d_s2 = json.loads(res_s2.stdout)
            self.assertTrue(d_s2["ok"])
            self.assertEqual(d_s2["act_overrides"]["wildcard"], "a8g128")
            self.assertEqual(len(d_s2["act_overrides"]["f16_overrides"]), 26)

            # Valid full shared-input group override passes.
            res_grp = _run_cli(
                "--strict", "--recipe", str(base_recipe),
                "--act-set", "ktq.act.*=a8g128",
                "--act-set", "ktq.act.blk.0.attn_q.weight=f16",
                "--act-set", "ktq.act.blk.0.attn_gate.weight=f16",
                "--act-set", "ktq.act.blk.0.attn_k.weight=f16",
                "--act-set", "ktq.act.blk.0.attn_v.weight=f16",
                lvl, ckpt,
            )
            self.assertEqual(res_grp.returncode, 0, res_grp.stderr + res_grp.stdout)

            # Split shared-input group (q=f16 while gate/k/v=a8g128) MUST be refused.
            res_split = _run_cli(
                "--strict", "--recipe", str(base_recipe),
                "--act-set", "ktq.act.*=a8g128",
                "--act-set", "ktq.act.blk.0.attn_q.weight=f16",
                lvl, ckpt,
            )
            self.assertNotEqual(res_split.returncode, 0)
            self.assertIn("shared-input activation mismatch on blk.0 attn", res_split.stderr)

            # Valid FP8 and INT8 two-pass activation modes MUST pass validation.
            for good_kv in ("ktq.act.*=fp8g128", "ktq.act.*=fp8t", "ktq.act.*=i8g128", "ktq.act.*=i8t"):
                res_fp8 = _run_cli(
                    "--validate-only", "--arch", "museglimmer",
                    "--act-set", good_kv, str(base_recipe),
                )
                self.assertEqual(res_fp8.returncode, 0, f"expected acceptance for --act-set {good_kv}: {res_fp8.stderr}")

            # Malformed activation modes, embedded wildcards, and unknown stems MUST be refused.
            for bad_kv in (
                "ktq.act.*=a8g0128",
                "ktq.act.*=a8g64",
                "ktq.act.*=A8G128",
                "ktq.act.*=int8",
                "ktq.act.*=fp8g0128",
                "ktq.act.*=fp8g100",
                "ktq.act.*=FP8T",
                "ktq.act.*=i8g0128",
                "ktq.act.*=i8g100",
                "ktq.act.*=I8T",
                "ktq.act.blk.*.ffn_down.weight=f16",
                "ktq.act.blk.0.ffn_dwon.weight=f16",
                "bad.prefix.blk.0.ffn_down.weight=f16",
            ):
                res_bad = _run_cli(
                    "--validate-only", "--arch", "museglimmer",
                    "--act-set", bad_kv, str(base_recipe),
                )
                self.assertNotEqual(res_bad.returncode, 0, f"expected refusal for --act-set {bad_kv}")

    def test_cub_codebook_gemma4_mtp_and_ministral3_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. codebook=cub accepted for 4.5..8 and refused below 4.5 (e.g. 4.25).
            good_cub = Path(tmp) / "good-cub.recipe"
            good_cub.write_text(
                "blk.*.attn_q.weight       ktqi src=<level> codebook=cub rate=5.5\n"
                "blk.*.attn_k.weight       ktqi src=<level> codebook=cub rate=6\n"
                "blk.*.attn_v.weight       ktqi src=<level> codebook=cub rate=6\n"
                "blk.*.attn_o.weight       ktqi src=<level> codebook=cub rate=5.5\n"
                "blk.*.ffn_gate_up.weight  ktqi src=<level> codebook=cub rate=4.5\n"
                "blk.*.ffn_down.weight     ktqi src=<level> codebook=cub rate=5.25\n"
                "mtp.blk.*.attn_q.weight   ktqi src=<level> codebook=cub\n"
                "mtp.blk.*.attn_o.weight   ktqi src=<level> codebook=cub\n"
                "mtp.blk.*.ffn_gate_up.weight ktqi src=<level> codebook=cub\n"
                "mtp.blk.*.ffn_down.weight ktqi src=<level> codebook=cub\n"
                "mtp.pre_proj.weight       ktqi src=<level> codebook=cub\n"
                "mtp.post_proj.weight      ktqi src=<level> codebook=cub\n"
                "mtp.output.weight         ktqi src=<level> codebook=cub rate=7\n"
                "mtp.output_norm.weight    cast dtype=bf16\n"
                "mtp.blk.*.attn_norm.weight cast dtype=bf16\n"
                "output.weight             ktqi src=<level> codebook=cub rate=7\n"
                "token_embd.weight         cast dtype=bf16\n"
                "output_norm.weight        cast dtype=bf16\n"
                "blk.*.attn_norm.weight    cast dtype=bf16\n"
                "blk.*.layer_scalar        cast dtype=bf16\n",
                encoding="utf-8",
            )
            res_ok = _run_cli(
                "--validate-only", "--arch", "gemma4",
                "--act-set", "ktq.act.*=fp8g128",
                "--act-set", "ktq.act.mtp.blk.0.attn_q.weight=f16",
                str(good_cub),
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr + res_ok.stdout)

            g4_lvl_bases = [
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.0.self_attn.k_proj",
                "model.language_model.layers.0.self_attn.v_proj",
                "model.language_model.layers.0.self_attn.o_proj",
                "model.language_model.layers.0.mlp.gate_proj",
                "model.language_model.layers.0.mlp.up_proj",
                "model.language_model.layers.0.mlp.down_proj",
                "draft.model.layers.0.self_attn.q_proj",
                "draft.model.layers.0.self_attn.o_proj",
                "draft.model.layers.0.mlp.gate_proj",
                "draft.model.layers.0.mlp.up_proj",
                "draft.model.layers.0.mlp.down_proj",
                "draft.pre_projection",
                "draft.post_projection",
                "draft.lm_head",
                "lm_head",
            ]
            g4_lvl = [t for b in g4_lvl_bases for t in _roles(b)]
            g4_ckpt = [
                "model.language_model.embed_tokens.weight",
                "model.language_model.norm.weight",
                "model.language_model.layers.0.input_layernorm.weight",
                "model.language_model.layers.0.layer_scalar",
                "draft.model.norm.weight",
                "draft.model.layers.0.input_layernorm.weight",
            ]
            d_g4 = Path(tmp) / "g4"
            d_g4.mkdir()
            lvl_g4, ckpt_g4 = _write_pair(d_g4, g4_lvl, g4_ckpt)
            res_g4 = _run_cli("--strict", "--recipe", str(good_cub), lvl_g4, ckpt_g4)
            self.assertEqual(res_g4.returncode, 0, res_g4.stderr + res_g4.stdout)
            self.assertIn("layout:     gemma4\n", res_g4.stdout)

            bad_cub = Path(tmp) / "bad-cub.recipe"
            bad_cub.write_text("blk.*.ffn_down.weight ktqi src=<level> codebook=cub rate=4.25\n", encoding="utf-8")
            res_bad_cub = _run_cli("--validate-only", "--arch", "gemma4", str(bad_cub))
            self.assertNotEqual(res_bad_cub.returncode, 0)
            self.assertIn("codebook=cub supports 4.5..8", res_bad_cub.stderr)

            # 2. mistral3 / ministral3 (Nemotron-3.5-Embed/Rerank/Decision) layout + Pixtral + score.weight.
            m3_recipe = Path(tmp) / "ministral3.recipe"
            m3_recipe.write_text(
                "blk.*.attn_q.weight       ktqi src=<level> codebook=cub rate=6\n"
                "blk.*.attn_k.weight       ktqi src=<level> codebook=cub rate=6\n"
                "blk.*.attn_v.weight       ktqi src=<level> codebook=cub rate=6\n"
                "blk.*.attn_o.weight       ktqi src=<level> codebook=cub rate=6\n"
                "blk.*.ffn_gate_up.weight  ktqi src=<level> codebook=cub rate=5.5\n"
                "blk.*.ffn_down.weight     ktqi src=<level> codebook=cub rate=5.5\n"
                "token_embd.weight         cast dtype=bf16\n"
                "output_norm.weight        cast dtype=bf16\n"
                "score.weight              cast dtype=bf16\n"
                "blk.*.attn_norm.weight    cast dtype=bf16\n"
                "blk.*.ffn_norm.weight     cast dtype=bf16\n"
                "v.patch.weight            cast dtype=bf16\n"
                "v.pre.weight              cast dtype=bf16\n"
                "v.post.weight             cast dtype=bf16\n"
                "v.merger.weight           cast dtype=bf16\n"
                "v.linear1.weight          cast dtype=bf16\n"
                "v.linear2.weight          cast dtype=bf16\n"
                "v.blk.*.n1.weight         cast dtype=bf16\n"
                "v.blk.*.n2.weight         cast dtype=bf16\n"
                "v.blk.*.qkv.weight        cast dtype=bf16\n"
                "v.blk.*.out.weight        cast dtype=bf16\n"
                "v.blk.*.gate_up.weight    cast dtype=bf16\n"
                "v.blk.*.down.weight       cast dtype=bf16\n",
                encoding="utf-8",
            )
            m3_lvl_bases = [
                "language_model.layers.0.self_attn.q_proj",
                "language_model.layers.0.self_attn.k_proj",
                "language_model.layers.0.self_attn.v_proj",
                "language_model.layers.0.self_attn.o_proj",
                "language_model.layers.0.mlp.gate_proj",
                "language_model.layers.0.mlp.up_proj",
                "language_model.layers.0.mlp.down_proj",
            ]
            m3_lvl = [t for b in m3_lvl_bases for t in _roles(b)]
            m3_ckpt = [
                "language_model.embed_tokens.weight",
                "language_model.norm.weight",
                "language_model.score.weight",
                "language_model.layers.0.input_layernorm.weight",
                "language_model.layers.0.post_attention_layernorm.weight",
                "vision_tower.patch_conv.weight",
                "vision_tower.ln_pre.weight",
                "multi_modal_projector.norm.weight",
                "multi_modal_projector.patch_merger.merging_layer.weight",
                "multi_modal_projector.linear_1.weight",
                "multi_modal_projector.linear_2.weight",
                "vision_tower.transformer.layers.0.attention_norm.weight",
                "vision_tower.transformer.layers.0.ffn_norm.weight",
                "vision_tower.transformer.layers.0.attention.q_proj.weight",
                "vision_tower.transformer.layers.0.attention.k_proj.weight",
                "vision_tower.transformer.layers.0.attention.v_proj.weight",
                "vision_tower.transformer.layers.0.attention.o_proj.weight",
                "vision_tower.transformer.layers.0.feed_forward.gate_proj.weight",
                "vision_tower.transformer.layers.0.feed_forward.up_proj.weight",
                "vision_tower.transformer.layers.0.feed_forward.down_proj.weight",
            ]
            d_m3 = Path(tmp) / "m3"
            d_m3.mkdir()
            lvl_m3, ckpt_m3 = _write_pair(d_m3, m3_lvl, m3_ckpt)
            res_m3 = _run_cli(
                "--strict", "--arch", "mistral3",
                "--act-set", "ktq.act.*=fp8g128",
                "--recipe", str(m3_recipe), lvl_m3, ckpt_m3,
            )
            self.assertEqual(res_m3.returncode, 0, res_m3.stderr + res_m3.stdout)
            self.assertIn("layout:     ministral3\n", res_m3.stdout)

    def test_deepseek41_layout_and_recipe_strict(self):
        ds41_recipe = RECIPES_DIR / "deepseek-v4.1-flash-ktq.recipe"
        self.assertTrue(ds41_recipe.is_file(), f"missing recipe: {ds41_recipe}")

        self.assertEqual(
            ktq_recipe_check.detect_layout(
                [], ["layers.0.hc_attn_fn", "layers.39.attn.wo_a.weight", "mtp.0.main_proj.weight"]
            ),
            ("deepseek41", 40),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout(
                [], ["blk.0.hc_attn_base.weight", "dspark.fc.weight", "per_layer_token_embd.weight"]
            ),
            ("deepseek41", None),
        )
        self.assertEqual(
            ktq_recipe_check.detect_layout([], [], arch="deepseek41"),
            ("deepseek41", None),
        )

        # 1. Release checkpoint + release-named level directory (40 trunk + 3 DSpark stages).
        rel_level_bases = [
            f"layers.{li}.ffn.experts.0.{p}"
            for li in range(40)
            for p in ("w1", "w3", "w2")
        ]
        rel_level = [t for b in rel_level_bases for t in _roles(b)]
        rel_ckpt = [
            "embed.weight",
            "head.weight",
            "norm.weight",
            "vision.blocks.0.norm1.weight",
            "vision.blocks.0.norm2.weight",
            "vision.norm.weight",
            "mtp.0.main_norm.weight",
            "mtp.0.main_proj.weight",
            "mtp.2.norm.weight",
            "mtp.2.markov_head.embed.weight",
            "mtp.2.markov_head.head.weight",
        ]
        for li in range(40):
            pre = f"layers.{li}"
            rel_ckpt.extend([
                f"{pre}.attn_norm.weight",
                f"{pre}.ffn_norm.weight",
                f"{pre}.hc_attn_base",
                f"{pre}.hc_attn_fn",
                f"{pre}.hc_attn_scale",
                f"{pre}.hc_ffn_base",
                f"{pre}.hc_ffn_fn",
                f"{pre}.hc_ffn_scale",
                f"{pre}.attn.attn_sink",
                f"{pre}.attn.wq_a.weight",
                f"{pre}.attn.q_norm.weight",
                f"{pre}.attn.wq_b.weight",
                f"{pre}.attn.wkv.weight",
                f"{pre}.attn.kv_norm.weight",
                f"{pre}.attn.wo_a.weight",
                f"{pre}.attn.wo_b.weight",
                f"{pre}.ffn.gate.weight",
                f"{pre}.ffn.gate.bias",
                f"{pre}.ffn.gate.bias_vl",
                f"{pre}.ffn.shared_experts.w1.weight",
                f"{pre}.ffn.shared_experts.w3.weight",
                f"{pre}.ffn.shared_experts.w2.weight",
            ])
        for li in (0, 2):
            pre = f"layers.{li}"
            rel_ckpt.extend([
                f"{pre}.attn.compressor.wkv.weight",
                f"{pre}.attn.compressor.wgate.weight",
                f"{pre}.attn.compressor.norm.weight",
                f"{pre}.attn.indexer.wk.weight",
                f"{pre}.attn.indexer.k_norm.weight",
                f"{pre}.attn.indexer.wq_b.weight",
                f"{pre}.attn.indexer.weights_proj.weight",
                f"{pre}.engram.embed.weight",
                f"{pre}.engram.q_weight",
                f"{pre}.engram.k_weight",
                f"{pre}.engram.wkv.weight",
            ])
        for st in range(3):
            pre = f"mtp.{st}"
            rel_ckpt.extend([
                f"{pre}.attn_norm.weight",
                f"{pre}.ffn_norm.weight",
                f"{pre}.attn.wkv.weight",
                f"{pre}.attn.wo_a.weight",
                f"{pre}.attn.wo_b.weight",
                f"{pre}.attn.wq_a.weight",
                f"{pre}.attn.wq_b.weight",
                f"{pre}.ffn.shared_experts.w1.weight",
                f"{pre}.ffn.shared_experts.w3.weight",
                f"{pre}.ffn.shared_experts.w2.weight",
            ])

        # 2. GGUF checkpoint + GGUF-named level directory.
        gguf_level_bases = [
            f"blk.{li}.{p}.0"
            for li in range(40)
            for p in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
        ]
        gguf_level = [t for b in gguf_level_bases for t in _roles(b)]
        gguf_ckpt = [
            "per_layer_token_embd.weight",
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "v.blk.0.n1.weight",
            "v.blk.0.n2.weight",
            "v.post.weight",
            "dspark.enc.output_norm.weight",
            "dspark.output_norm.weight",
            "dspark.fc.weight",
            "dspark.markov_w1.weight",
            "dspark.markov_w2.weight",
            "blk.0.attn_kv.weight",
            "blk.0.attn_output_a.g0.weight",
            "blk.0.attn_output_b.weight",
            "blk.0.attn_q_a.weight",
            "blk.0.attn_q_b.weight",
            "blk.0.ffn_down_shexp.weight",
            "blk.0.ffn_gate_shexp.weight",
            "blk.0.ffn_up_shexp.weight",
            "blk.0.attn_compressor_kv.weight",
            "blk.0.attn_compressor_gate.weight",
            "blk.0.attn_compressor_norm.weight",
            "blk.0.indexer.attn_k.weight",
            "blk.0.indexer.attn_q_b.weight",
            "blk.0.indexer.proj.weight",
            "blk.0.indexer.k_norm.weight",
            "blk.0.engram_gate.weight",
            "blk.0.engram_kv.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.attn_sinks.weight",
            "blk.0.glm_router.weight",
            "blk.0.glm_router.correction",
            "blk.40.attn_kv.weight",
            "blk.40.attn_output_a.g0.weight",
            "blk.40.attn_output_b.weight",
            "blk.40.attn_q_a.weight",
            "blk.40.attn_q_b.weight",
            "blk.40.ffn_down_shexp.weight",
            "blk.40.ffn_gate_shexp.weight",
            "blk.40.ffn_up_shexp.weight",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            d_rel = Path(tmp) / "rel"
            d_rel.mkdir()
            lvl_rel, ckpt_rel = _write_pair(d_rel, rel_level, rel_ckpt)
            res_rel = _run_cli("--strict", "--json", "--recipe", str(ds41_recipe), lvl_rel, ckpt_rel)
            self.assertEqual(res_rel.returncode, 0, res_rel.stderr + res_rel.stdout)
            data_rel = json.loads(res_rel.stdout)
            self.assertEqual(data_rel["layout"], "deepseek41")
            self.assertEqual(data_rel["mtp_layer"], 40)
            self.assertTrue(data_rel["ok"], data_rel)
            self.assertEqual(data_rel["untaken_level"], [])
            self.assertEqual(data_rel["untaken_ckpt"], [])

            d_gguf = Path(tmp) / "gguf"
            d_gguf.mkdir()
            lvl_gguf, ckpt_gguf = _write_pair(d_gguf, gguf_level, gguf_ckpt)
            res_gguf = _run_cli("--strict", "--json", "--recipe", str(ds41_recipe), lvl_gguf, ckpt_gguf)
            self.assertEqual(res_gguf.returncode, 0, res_gguf.stderr + res_gguf.stdout)
            data_gguf = json.loads(res_gguf.stdout)
            self.assertEqual(data_gguf["layout"], "deepseek41")
            self.assertIsNone(data_gguf["mtp_layer"])
            self.assertTrue(data_gguf["ok"], data_gguf)
            self.assertEqual(data_gguf["untaken_level"], [])
            self.assertEqual(data_gguf["untaken_ckpt"], [])


if __name__ == "__main__":
    unittest.main()
