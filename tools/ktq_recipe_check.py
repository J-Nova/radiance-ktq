#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Hero422
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""ktq_recipe_check.py - check a KTQ recipe against a level directory and a checkpoint.

Reads the level and checkpoint model.safetensors.index.json files. Expands each recipe rule to
the source tensor names, prints matched tensor counts, and lists unmatched tensors.
CPU only, standard library only. Run with `python3 -B -I`.

Supports all eight layouts:
- qwen35 (Ornith / Qwen3.5 / Qwen4): model.language_model.layers.<L>, mtp.layers.0, draft.*, and
  model.visual.* (including deepstack_merger_list.*), both dense MLP and routed MoE.
- gemma4 (Gemma 4 26B-A4B / 31B / 12B / E4B / E2B): model.language_model.layers.<L>.*
  (experts.<E>.* without .mlp., layer_scalar, router.*), model.vision_tower.*, and draft.*.
- museglimmer (Meta Muse Glimmer 1.0 / 1.5 30B): model.language_model.layers.<L>.*
  (self_attn.gate_proj, Gemma-2 double norms), model.vision_tower.layers.*,
  model.vision_adapter.*, model.vision_projection.weight, and draft.* (DFlash2).
- ling (Ling-3.0 / LingSante): model.layers.<L>, model.word_embeddings.weight,
  model.layers.<n_layers>.* MTP weights, model.visual.*, and linear_proj.*.
- nemotronh (Nemotron-H / Bolt 74B-A9B): language_model.backbone.layers.<L>.mixer.*
  (or backbone.layers.<L>.mixer.*), language_model.lm_head / lm_head,
  vision_model.radio_model.* + mlp1.*, and draft.lilicorr.*.
- ricursive (Ripple-65B-Preview): model.layers.<L>.self_attn.*, model.embed_tokens.weight,
  model.norm.weight, lm_head.weight, and optional draft.*.
- hy4 (Tencent Hy4-flash): model.layers.<L> (MLA, iHC, Engram, latent MoE) and
  model.dfly_layers.* (Dragonfly-2 drafter).
- deepseek41 (DeepSeek-V4.1): release layers.<L>.* / mtp.<S>.* / vision.* / aligner.* /
  engram.* / embed.weight / head.weight and GGUF blk.<L>.* / v.* / dspark.* names.
"""
import json
import os
import re
import sys

PRE = "model.language_model.layers"
LING_PRE = "model.layers"
HY4_PRE = "model.layers"
HY4_DFLY_PRE = "model.dfly_layers"
NH_PRES = ("language_model.backbone.layers", "backbone.layers")
NH_BASE_PRES = ("language_model.backbone", "backbone")
NH_HEADS = ("language_model.lm_head", "lm_head")
RICURSIVE_PRE = "model.layers"

# ktqi stems -> level projection names (plugins/ktquant/ktq_quant.cpp).
KTQ_STEMS = {
    "attn_qg":           ["self_attn.q_proj"],
    "attn_k":            ["self_attn.k_proj"],
    "attn_v":            ["self_attn.v_proj"],
    "attn_output":       ["self_attn.o_proj"],
    "ffn_gate_up":       ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_gate":          ["mlp.gate_proj"],
    "ffn_up":            ["mlp.up_proj"],
    "ffn_down":          ["mlp.down_proj"],
    "ffn_gate_up_shexp": ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
    "ffn_down_shexp":    ["mlp.shared_expert.down_proj"],
    "ssm_qkv":           ["linear_attn.in_proj_qkv"],
    "ssm_z":             ["linear_attn.in_proj_z"],
    "ssm_out":           ["linear_attn.out_proj"],
    "ssm_ab":            ["linear_attn.in_proj_ab"],
}
KTQ_STEMS_MTP = ("attn_qg", "attn_k", "attn_v", "attn_output",
                  "ffn_gate_up", "ffn_gate", "ffn_up", "ffn_down",
                  "ffn_gate_up_shexp", "ffn_down_shexp")
MTP_MLP_PROJS = {
    "mtp.mlp_gate_up.weight": ["mtp.layers.0.mlp.gate_proj", "mtp.layers.0.mlp.up_proj"],
    "mtp.mlp_gate.weight":    ["mtp.layers.0.mlp.gate_proj"],
    "mtp.mlp_up.weight":      ["mtp.layers.0.mlp.up_proj"],
    "mtp.mlp_down.weight":    ["mtp.layers.0.mlp.down_proj"],
}

# hyv4flash serves ktqi (mad and cub 4.5..8) on routed experts, trunk dense linears,
# and DFly2 / DFly2.1 draft linears.
KTQ_STEMS_HY4 = {
    "attn_q_a":          ["self_attn.q_a_proj"],
    "attn_q_b":          ["self_attn.q_b_proj"],
    "attn_q_nope":       ["self_attn.q_nope_proj"],
    "attn_q_rope":       ["self_attn.q_rope_proj"],
    "attn_kv_a":         ["self_attn.kv_a_proj_with_mqa"],
    "attn_gate":         ["self_attn.linear_gate"],
    "attn_output":       ["self_attn.o_proj"],
    "index_key":         ["self_attn.compressed_indexer.token_key_projection"],
    "ffn_gate_up":       ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_gate":          ["mlp.gate_proj"],
    "ffn_up":            ["mlp.up_proj"],
    "ffn_down":          ["mlp.down_proj"],
    "ffn_gate_up_shexp": ["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"],
    "ffn_down_shexp":    ["mlp.shared_experts.down_proj"],
    "ffn_latent_in":     ["mlp.routed_expert_down_proj"],
    "ffn_latent_out":    ["mlp.routed_expert_up_proj"],
}

KTQ_HY4_DFLY = {
    "dfly.token_embd.weight":   [HY4_DFLY_PRE + ".embed_tokens"],
    "dfly.fusion.weight":       [HY4_DFLY_PRE + ".mtp_fusion.eh_proj"],
    "dfly.correct_gate.weight": [HY4_DFLY_PRE + ".hidden_correction.gate_proj",
                                 HY4_DFLY_PRE + ".logit_correction.gate_proj"],
    "dfly.correct_up.weight":   [HY4_DFLY_PRE + ".hidden_correction.up_proj",
                                 HY4_DFLY_PRE + ".logit_correction.up_proj"],
    "dfly.correct_down.weight": [HY4_DFLY_PRE + ".hidden_correction.down_proj",
                                 HY4_DFLY_PRE + ".logit_correction.down_proj"],
    "dfly.correct_out.weight":  [HY4_DFLY_PRE + ".logit_correction.out_proj"],
}

KTQ_STEMS_HY4_DFLY_BLK = {
    "attn_q_a":    ["self_attn.q_a_proj"],
    "attn_q_b":    ["self_attn.q_b_proj"],
    "attn_kv_a":   ["self_attn.kv_a_proj_with_mqa"],
    "attn_gate":   ["self_attn.linear_gate"],
    "attn_output": ["self_attn.o_proj"],
    "ffn_gate_up": ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_down":    ["mlp.down_proj"],
}

CKPT_STEMS_HY4 = {
    "attn_q_a":          ["self_attn.q_a_proj"],
    "attn_q_b":          ["self_attn.q_b_proj"],
    "attn_q_nope":       ["self_attn.q_b_proj"],
    "attn_q_rope":       ["self_attn.q_b_proj"],
    "attn_kv_a":         ["self_attn.kv_a_proj_with_mqa"],
    "attn_kv_b":         ["self_attn.kv_b_proj"],
    "attn_gate":         ["self_attn.linear_gate"],
    "attn_output":       ["self_attn.o_proj"],
    "ffn_gate_up":       ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_gate":          ["mlp.gate_proj"],
    "ffn_up":            ["mlp.up_proj"],
    "ffn_down":          ["mlp.down_proj"],
    "ffn_gate_up_shexp": ["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"],
    "ffn_down_shexp":    ["mlp.shared_experts.down_proj"],
    "ffn_latent_in":     ["mlp.routed_expert_down_proj"],
    "ffn_latent_out":    ["mlp.routed_expert_up_proj"],
}

KTQ_STEMS_LING = {
    "attn_qkvfg":        ["attention.qkvfg_proj", "attention.qkv_proj",
                          "attention.f_proj", "attention.g_proj"],
    "attn_qkv":          ["attention.qkv_proj"],
    "attn_fg":           ["attention.f_proj", "attention.g_proj"],
    "attn_q":            ["attention.q_proj"],
    "attn_q_a":          ["attention.q_a_proj"],
    "attn_q_b":          ["attention.q_b_proj"],
    "attn_forget":       ["attention.f_proj"],
    "attn_gate":         ["attention.g_proj"],
    "attn_output":       ["attention.o_proj", "attention.dense"],
    "ffn_gate_up":       ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_down":          ["mlp.down_proj"],
    "ffn_gate_up_shexp": ["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj",
                          "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
    "ffn_down_shexp":    ["mlp.shared_experts.down_proj", "mlp.shared_expert.down_proj"],
}

KTQ_STEMS_NEMOTRONH = {
    "ssm_in_z":       ["mixer.in_proj_z", "mixer.in_proj"],
    "ssm_in_xbc":     ["mixer.in_proj_xbc", "mixer.in_proj"],
    "ssm_dt":         ["mixer.in_proj_dt", "mixer.in_proj"],
    "ssm_out":        ["mixer.out_proj"],
    "attn_q":         ["mixer.q_proj"],
    "attn_k":         ["mixer.k_proj"],
    "attn_v":         ["mixer.v_proj"],
    "attn_output":    ["mixer.o_proj"],
    "attn_o":         ["mixer.o_proj"],
    "attn_out":       ["mixer.o_proj"],
    "ffn_latent_in":  ["mixer.fc1_latent_proj"],
    "ffn_latent_out": ["mixer.fc2_latent_proj"],
    "ffn_up_shexp":   ["mixer.shared_experts.up_proj"],
    "ffn_down_shexp": ["mixer.shared_experts.down_proj"],
}

KTQ_STEMS_RICURSIVE = {
    "attn_q":      ["self_attn.q_proj"],
    "attn_k":      ["self_attn.k_proj"],
    "attn_v":      ["self_attn.v_proj"],
    "attn_gate":   ["self_attn.g_proj"],
    "attn_output": ["self_attn.o_proj"],
    "ffn_gate_up": ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_down":    ["mlp.down_proj"],
}

KTQ_STEMS_GEMMA4 = {
    "attn_q":      ["self_attn.q_proj"],
    "attn_k":      ["self_attn.k_proj"],
    "attn_v":      ["self_attn.v_proj"],
    "attn_o":      ["self_attn.o_proj"],
    "attn_out":    ["self_attn.o_proj"],
    "attn_output": ["self_attn.o_proj"],
    "ffn_gate_up": ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_gate":    ["mlp.gate_proj"],
    "ffn_up":      ["mlp.up_proj"],
    "ffn_down":    ["mlp.down_proj"],
    "ple_gate":    ["per_layer_input_gate"],
    "ple_proj":    ["per_layer_projection"],
}

KTQ_STEMS_MUSEGLIMMER = {
    "attn_q":      ["self_attn.q_proj"],
    "attn_gate":   ["self_attn.gate_proj"],
    "attn_k":      ["self_attn.k_proj"],
    "attn_v":      ["self_attn.v_proj"],
    "attn_output": ["self_attn.o_proj"],
    "ffn_gate_up": ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_down":    ["mlp.down_proj"],
}

MINISTRAL3_PRES = ("language_model.layers", "language_model.model.layers", "model.layers")
KTQ_STEMS_MINISTRAL3 = {
    "attn_q":      ["self_attn.q_proj"],
    "attn_k":      ["self_attn.k_proj"],
    "attn_v":      ["self_attn.v_proj"],
    "attn_o":      ["self_attn.o_proj"],
    "attn_output": ["self_attn.o_proj"],
    "ffn_gate_up": ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_down":    ["mlp.down_proj"],
}

KTQ_EXPERTS = {
    "ffn_gate_up_exps": ["mlp.experts.*.gate_proj", "mlp.experts.*.up_proj"],
    "ffn_down_exps":    ["mlp.experts.*.down_proj"],
}

NEMOCHONK_PRES = ("model.layers", "layers")
KTQ_STEMS_NEMOCHONK = {
    "gdp_in":         ["attention.in_proj", "gdp_in", "self_attn.in_proj"],
    "gdp_out":        ["attention.wo", "gdp_out", "attention.out_proj"],
    "attn_qkv":       ["attention.qkv_proj", "self_attn.qkv_proj", "attn_qkv"],
    "attn_idx_wq_b":  ["attention.indexer.wq_b", "self_attn.indexer.wq_b", "indexer.wq_b"],
    "attn_output":    ["attention.wo", "self_attn.o_proj", "attention.o_proj"],
    "ffn_up":         ["mlp.up_proj", "ffn.ffn.w1"],
    "ffn_down":       ["mlp.down_proj", "ffn.ffn.w2"],
    "ffn_up_shexp":   ["shared_experts.up_proj", "mlp.shared_experts.up_proj", "shared_experts.w1"],
    "ffn_down_shexp": ["shared_experts.down_proj", "mlp.shared_experts.down_proj", "shared_experts.w2"],
    "ffn_latent_in":  ["routed_expert_down_proj", "mlp.routed_expert_down_proj", "fc1_latent_proj"],
    "ffn_latent_out": ["routed_expert_up_proj", "mlp.routed_expert_up_proj", "fc2_latent_proj"],
}
KTQ_EXPERTS_NEMOCHONK = {
    "ffn_up_exps":   ["mlp.experts.*.up_proj", "experts.*.w1"],
    "ffn_down_exps": ["mlp.experts.*.down_proj", "experts.*.w2"],
}

KTQ_EXPERTS_GEMMA4 = {
    "ffn_gate_up_exps": ["experts.*.gate_proj", "experts.*.up_proj"],
    "ffn_down_exps":    ["experts.*.down_proj"],
}

KTQ_EXPERTS_NEMOTRONH = {
    "ffn_up_exps":   ["mixer.experts.*.up_proj"],
    "ffn_down_exps": ["mixer.experts.*.down_proj"],
}

# rtn / cast mappings -> checkpoint tensor names (qwen35_ktq, bailing_ktq, nemotronh_ktq).
CKPT_MAP = {
    "token_embd.weight":         ["model.language_model.embed_tokens.weight"],
    "output_norm.weight":        ["model.language_model.norm.weight"],
    "output.weight":             ["lm_head.weight"],
    "attn_norm.weight":          [PRE + ".*.input_layernorm.weight"],
    "ffn_norm.weight":           [PRE + ".*.post_attention_layernorm.weight"],
    "ssm_norm.weight":           [PRE + ".*.linear_attn.norm.weight"],
    "attn_q_norm.weight":        [PRE + ".*.self_attn.q_norm.weight"],
    "attn_k_norm.weight":        [PRE + ".*.self_attn.k_norm.weight"],
    "ssm_conv1d.weight":         [PRE + ".*.linear_attn.conv1d.weight"],
    "ssm_a_log":                 [PRE + ".*.linear_attn.A_log"],
    "ssm_dt.bias":               [PRE + ".*.linear_attn.dt_bias"],
    "ssm_inz.weight":            [PRE + ".*.linear_attn.in_proj_qkv.weight",
                                  PRE + ".*.linear_attn.in_proj_z.weight"],
    "ssm_ab.weight":             [PRE + ".*.linear_attn.in_proj_a.weight",
                                  PRE + ".*.linear_attn.in_proj_b.weight"],
    "ssm_a.weight":              [PRE + ".*.linear_attn.in_proj_a.weight"],
    "ssm_b.weight":              [PRE + ".*.linear_attn.in_proj_b.weight"],
    "ffn_gate_inp.weight":       [PRE + ".*.mlp.gate.weight"],
    "ffn_gate_up_shexp.weight":  [PRE + ".*.mlp.shared_expert.gate_proj.weight",
                                  PRE + ".*.mlp.shared_expert.up_proj.weight"],
    "ffn_down_shexp.weight":     [PRE + ".*.mlp.shared_expert.down_proj.weight"],
    "ffn_gate_shexp.weight":     [PRE + ".*.mlp.shared_expert_gate.weight"],
    "qsa_qk.weight":             [PRE + ".*.self_attn.indexer.index_qk_proj.weight"],
    "qsa_q_norm.weight":         [PRE + ".*.self_attn.indexer.q_layernorm.weight"],
    "qsa_k_norm.weight":         [PRE + ".*.self_attn.indexer.k_layernorm.weight"],
    "ple_ngram.weight":          [PRE + ".*.ple.ple_embedding.ngram_embedding.shard_*.weight"],
    "ple_key.weight":            [PRE + ".*.ple.key_proj.weight"],
    "ple_value.weight":          [PRE + ".*.ple.value_proj.weight"],
    "ple_norm_key.weight":       [PRE + ".*.ple.norm_key.weight"],
    "ple_norm_query.weight":     [PRE + ".*.ple.norm_query.weight"],
    "ple_norm_conv.weight":      [PRE + ".*.ple.norm_conv.weight"],
    "ple_conv.weight":           [PRE + ".*.ple.conv1d.weight"],
    "*_hc_norm.weight":          [PRE + ".*.attn_hyper_connection.hc_norm.weight",
                                  PRE + ".*.mlp_hyper_connection.hc_norm.weight",
                                  "model.language_model.hyper_connection_mixer.hc_norm.weight",
                                  "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
                                  "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
                                  "mtp.hyper_connection_mixer.hc_norm.weight"],
    "*_hc_down.weight":          [PRE + ".*.attn_hyper_connection.input_mix_weight_down.weight",
                                  PRE + ".*.mlp_hyper_connection.input_mix_weight_down.weight",
                                  "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                                  "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                                  "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
                                  "mtp.hyper_connection_mixer.input_mix_weight_down.weight"],
    "*_hc_up.weight":            [PRE + ".*.attn_hyper_connection.input_mix_weight_up.weight",
                                  PRE + ".*.mlp_hyper_connection.input_mix_weight_up.weight",
                                  "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                                  "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                                  "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
                                  "mtp.hyper_connection_mixer.input_mix_weight_up.weight"],
    "*_hc_inject.weight":        [PRE + ".*.attn_hyper_connection.block_inject_weight.weight",
                                  PRE + ".*.mlp_hyper_connection.block_inject_weight.weight",
                                  "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
                                  "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"],
}

CKPT_MAP_LING = {
    "token_embd.weight":         ["model.word_embeddings.weight"],
    "output_norm.weight":        ["model.norm.weight"],
    "attn_norm.weight":          [LING_PRE + ".*.input_layernorm.weight"],
    "ffn_norm.weight":           [LING_PRE + ".*.post_attention_layernorm.weight"],
    "attn_beta.weight":          [LING_PRE + ".*.attention.b_proj.weight"],
    "ssm_conv.weight":           [LING_PRE + ".*.attention.q_conv1d.weight",
                                  LING_PRE + ".*.attention.k_conv1d.weight",
                                  LING_PRE + ".*.attention.v_conv1d.weight"],
    "ssm_a":                     [LING_PRE + ".*.attention.A_log"],
    "ssm_dt_bias":               [LING_PRE + ".*.attention.dt_bias"],
    "ssm_norm.weight":           [LING_PRE + ".*.attention.o_norm.weight"],
    "attn_q_a_norm.weight":      [LING_PRE + ".*.attention.q_a_layernorm.weight"],
    "attn_kv_a.weight":          [LING_PRE + ".*.attention.kv_a_proj_with_mqa.weight"],
    "attn_kv_a_norm.weight":     [LING_PRE + ".*.attention.kv_a_layernorm.weight"],
    "attn_kv_b.weight":          [LING_PRE + ".*.attention.kv_b_proj.weight"],
    "attn_head_gate.weight":     [LING_PRE + ".*.attention.g_proj.weight"],
    "glm_router.weight":         [LING_PRE + ".*.mlp.gate.weight"],
    "glm_router.correction":     [LING_PRE + ".*.mlp.gate.expert_bias"],
    "ffn_gate_up_shexp.weight":  [LING_PRE + ".*.mlp.shared_experts.gate_proj.weight",
                                  LING_PRE + ".*.mlp.shared_experts.up_proj.weight",
                                  LING_PRE + ".*.mlp.shared_expert.gate_proj.weight",
                                  LING_PRE + ".*.mlp.shared_expert.up_proj.weight"],
    "ffn_down_shexp.weight":     [LING_PRE + ".*.mlp.shared_experts.down_proj.weight",
                                  LING_PRE + ".*.mlp.shared_expert.down_proj.weight"],
}


def _nh_layer(tail):
    return ["%s.*.%s" % (p, tail) for p in NH_PRES]


CKPT_MAP_NEMOTRONH = {
    "token_embd.weight":     ["%s.embeddings.weight" % p for p in NH_BASE_PRES],
    "output_norm.weight":    ["%s.norm_f.weight" % p for p in NH_BASE_PRES],
    "output.weight":         ["%s.weight" % h for h in NH_HEADS],
    "attn_norm.weight":      _nh_layer("norm.weight"),
    "ffn_norm.weight":       _nh_layer("norm.weight"),
    "ssm_dt.weight":         [g for tail in ("mixer.in_proj.weight", "mixer.in_proj_dt.weight")
                              for g in _nh_layer(tail)],
    "ssm_conv1d.weight":     _nh_layer("mixer.conv1d.weight"),
    "ssm_conv1d.bias":       _nh_layer("mixer.conv1d.bias"),
    "ssm_a_log":             _nh_layer("mixer.A_log"),
    "ssm_dt.bias":           _nh_layer("mixer.dt_bias"),
    "ssm_d":                 _nh_layer("mixer.D"),
    "ssm_norm.weight":       _nh_layer("mixer.norm.weight"),
    "glm_router.weight":     _nh_layer("mixer.gate.weight"),
    "glm_router.correction": _nh_layer("mixer.gate.e_score_correction_bias"),
    "ffn_up_shexp.weight":   _nh_layer("mixer.shared_experts.up_proj.weight"),
    "ffn_down_shexp.weight": _nh_layer("mixer.shared_experts.down_proj.weight"),
}

CKPT_MAP_RICURSIVE = {
    "token_embd.weight":         ["model.embed_tokens.weight"],
    "output_norm.weight":        ["model.norm.weight"],
    "attn_norm.weight":          [RICURSIVE_PRE + ".*.input_layernorm.weight"],
    "attn_post_norm.weight":     [RICURSIVE_PRE + ".*.post_attention_layernorm.weight"],
    "ffn_norm.weight":           [RICURSIVE_PRE + ".*.pre_feedforward_layernorm.weight"],
    "ffn_post_norm.weight":      [RICURSIVE_PRE + ".*.post_feedforward_layernorm.weight"],
    "attn_q_norm.weight":        [RICURSIVE_PRE + ".*.self_attn.q_norm.weight"],
    "attn_k_norm.weight":        [RICURSIVE_PRE + ".*.self_attn.k_norm.weight"],
    "attn_valres_lambda":        [RICURSIVE_PRE + ".*.self_attn.value_res_lambda"],
}

CKPT_MAP_HY4 = {
    "token_embd.weight":         ["model.embed_tokens.weight"],
    "output_norm.weight":        ["model.norm.weight"],
    "output.weight":             ["lm_head.weight"],
    "attn_norm.weight":          [HY4_PRE + ".*.input_layernorm.weight"],
    "ffn_norm.weight":           [HY4_PRE + ".*.post_attention_layernorm.weight"],
    "attn_q_a_norm.weight":      [HY4_PRE + ".*.self_attn.q_a_layernorm.weight"],
    "attn_kv_a_norm.weight":     [HY4_PRE + ".*.self_attn.kv_a_layernorm.weight"],
    "attn_post_norm.weight":     [HY4_PRE + ".*.self_attn.post_proj_norm.weight"],
    "attn_sinks":                [HY4_PRE + ".*.self_attn.learnable_sink_param"],
    "engram_table.weight":       [HY4_PRE + ".*.engram_layer.multi_head_embedding.embedding.weight"],
    "engram_value.weight":       [HY4_PRE + ".*.engram_layer.value_proj.weight"],
    "engram_value.bias":         [HY4_PRE + ".*.engram_layer.value_proj.bias"],
    "glm_router.weight":         [HY4_PRE + ".*.mlp.gate.weight"],
    "glm_router.correction":     [HY4_PRE + ".*.mlp.gate.e_score_correction_bias"],
}

CKPT_MAP_HY4_DFLY = {
    "dfly.token_embd.weight":                [HY4_DFLY_PRE + ".embed_tokens.weight"],
    "dfly.fusion.weight":                    [HY4_DFLY_PRE + ".mtp_fusion.eh_proj.weight"],
    "dfly.fusion_embed_norm.weight":         [HY4_DFLY_PRE + ".mtp_fusion.enorm.weight"],
    "dfly.fusion_hidden_norm.weight":        [HY4_DFLY_PRE + ".mtp_fusion.hnorm.weight"],
    "dfly.fusion_gate":                      [HY4_DFLY_PRE + ".mtp_fusion.gate"],
    "dfly.fusion_gate1":                     [HY4_DFLY_PRE + ".mtp_fusion.gate1"],
    "dfly.fusion_gate2":                     [HY4_DFLY_PRE + ".mtp_fusion.gate2"],
    "dfly.correct_embed_norm.weight":        [HY4_DFLY_PRE + ".hidden_correction.embed_norm.weight",
                                              HY4_DFLY_PRE + ".logit_correction.embed_norm.weight"],
    "dfly.correct_hidden_norm.weight":       [HY4_DFLY_PRE + ".hidden_correction.hidden_norm.weight",
                                              HY4_DFLY_PRE + ".logit_correction.hidden_norm.weight"],
    "dfly.correct_gate.weight":              [HY4_DFLY_PRE + ".hidden_correction.gate_proj.weight",
                                              HY4_DFLY_PRE + ".logit_correction.gate_proj.weight"],
    "dfly.correct_up.weight":                [HY4_DFLY_PRE + ".hidden_correction.up_proj.weight",
                                              HY4_DFLY_PRE + ".logit_correction.up_proj.weight"],
    "dfly.correct_down.weight":              [HY4_DFLY_PRE + ".hidden_correction.down_proj.weight",
                                              HY4_DFLY_PRE + ".logit_correction.down_proj.weight"],
    "dfly.correct_out.weight":               [HY4_DFLY_PRE + ".logit_correction.out_proj.weight"],
    "dfly.correct_slot_scale":               [HY4_DFLY_PRE + ".logit_correction.slot_scale"],
    "dfly.output_norm.weight":               [HY4_DFLY_PRE + ".final_norm.weight"],
    "dfly.confidence.weight":                [HY4_DFLY_PRE + ".confidence_head.proj.weight"],
    "dfly.confidence.bias":                  [HY4_DFLY_PRE + ".confidence_head.proj.bias"],
}

CKPT_MAP_HY4_DFLY_BLK = {
    "attn_norm.weight":   [HY4_DFLY_PRE + ".*.input_layernorm.weight"],
    "ffn_norm.weight":    [HY4_DFLY_PRE + ".*.post_attention_layernorm.weight"],
    "attn_q_a.weight":    [HY4_DFLY_PRE + ".*.self_attn.q_a_proj.weight"],
    "attn_q_b.weight":    [HY4_DFLY_PRE + ".*.self_attn.q_b_proj.weight"],
    "attn_kv_a.weight":   [HY4_DFLY_PRE + ".*.self_attn.kv_a_proj_with_mqa.weight"],
    "attn_kv_b.weight":   [HY4_DFLY_PRE + ".*.self_attn.kv_b_proj.weight"],
    "attn_gate.weight":   [HY4_DFLY_PRE + ".*.self_attn.linear_gate.weight"],
    "attn_output.weight": [HY4_DFLY_PRE + ".*.self_attn.o_proj.weight"],
    "ffn_gate_up.weight": [HY4_DFLY_PRE + ".*.mlp.gate_proj.weight",
                           HY4_DFLY_PRE + ".*.mlp.up_proj.weight"],
    "ffn_down.weight":    [HY4_DFLY_PRE + ".*.mlp.down_proj.weight"],
}

CKPT_MAP_GEMMA4 = {
    "token_embd.weight":      ["model.language_model.embed_tokens.weight"],
    "output.weight":          ["lm_head.weight", "model.language_model.embed_tokens.weight"],
    "output_norm.weight":     ["model.language_model.norm.weight"],
    "ple_token_embd.weight":  ["model.language_model.embed_tokens_per_layer.weight"],
    "ple_proj_norm.weight":   ["model.language_model.per_layer_projection_norm.weight"],
    "ple_model_proj.weight":  ["model.language_model.per_layer_model_projection.weight"],
    "attn_norm.weight":       [PRE + ".*.input_layernorm.weight"],
    "attn_q_norm.weight":     [PRE + ".*.self_attn.q_norm.weight"],
    "attn_k_norm.weight":     [PRE + ".*.self_attn.k_norm.weight"],
    "attn_post_norm.weight":  [PRE + ".*.post_attention_layernorm.weight"],
    "ffn_norm.weight":        [PRE + ".*.pre_feedforward_layernorm.weight"],
    "ffn_post_norm.weight":   [PRE + ".*.post_feedforward_layernorm.weight"],
    "ffn_norm_exps.weight":   [PRE + ".*.pre_feedforward_layernorm_2.weight"],
    "ffn_post_norm1.weight":  [PRE + ".*.post_feedforward_layernorm_1.weight"],
    "ffn_post_norm2.weight":  [PRE + ".*.post_feedforward_layernorm_2.weight"],
    "ffn_gate_inp.scale":     [PRE + ".*.router.scale"],
    "ffn_gate_inp.weight":    [PRE + ".*.router.proj.weight"],
    "ffn_exp_scale":          [PRE + ".*.router.per_expert_scale"],
    "layer_scalar":           [PRE + ".*.layer_scalar"],
    "ple_gate.weight":        [PRE + ".*.per_layer_input_gate.weight"],
    "ple_proj.weight":        [PRE + ".*.per_layer_projection.weight"],
    "ple_post_norm.weight":   [PRE + ".*.post_per_layer_input_norm.weight"],
}

_G4_MTP_PRE = "draft.model.layers.*."
CKPT_MAP_G4_MTP = {
    "mtp.pre_proj.weight":    ["draft.pre_projection.weight"],
    "mtp.post_proj.weight":   ["draft.post_projection.weight"],
    "mtp.output_norm.weight": ["draft.model.norm.weight"],
    "mtp.output.weight":      ["draft.lm_head.weight", "lm_head.weight",
                               "draft.model.embed_tokens.weight",
                               "model.language_model.embed_tokens.weight"],
}
CKPT_MAP_G4_MTP_BLK = {
    "attn_norm.weight":      [_G4_MTP_PRE + "input_layernorm.weight"],
    "attn_q_norm.weight":    [_G4_MTP_PRE + "self_attn.q_norm.weight"],
    "attn_post_norm.weight": [_G4_MTP_PRE + "post_attention_layernorm.weight"],
    "ffn_norm.weight":       [_G4_MTP_PRE + "pre_feedforward_layernorm.weight"],
    "ffn_post_norm.weight":  [_G4_MTP_PRE + "post_feedforward_layernorm.weight"],
    "layer_scalar":          [_G4_MTP_PRE + "layer_scalar"],
    "attn_q.weight":         [_G4_MTP_PRE + "self_attn.q_proj.weight"],
    "attn_o.weight":         [_G4_MTP_PRE + "self_attn.o_proj.weight"],
    "attn_output.weight":    [_G4_MTP_PRE + "self_attn.o_proj.weight"],
    "ffn_gate_up.weight":    [_G4_MTP_PRE + "mlp.gate_proj.weight",
                              _G4_MTP_PRE + "mlp.up_proj.weight"],
    "ffn_down.weight":       [_G4_MTP_PRE + "mlp.down_proj.weight"],
}

CKPT_MAP_MINISTRAL3 = {
    "token_embd.weight":  ["language_model.embed_tokens.weight",
                           "language_model.model.embed_tokens.weight",
                           "model.embed_tokens.weight"],
    "output_norm.weight": ["language_model.norm.weight",
                           "language_model.model.norm.weight",
                           "model.norm.weight"],
    "output.weight":      ["lm_head.weight", "language_model.lm_head.weight"],
    "score.weight":       ["language_model.score.weight", "score.weight"],
    "attn_norm.weight":   [p + ".*.input_layernorm.weight" for p in MINISTRAL3_PRES],
    "ffn_norm.weight":    [p + ".*.post_attention_layernorm.weight" for p in MINISTRAL3_PRES],
}
CKPT_MAP_PIXTRAL = {
    "v.patch.weight":   ["vision_tower.patch_conv.weight"],
    "v.pre.weight":     ["vision_tower.ln_pre.weight"],
    "v.post.weight":    ["multi_modal_projector.norm.weight"],
    "v.merger.weight":  ["multi_modal_projector.patch_merger.merging_layer.weight"],
    "v.linear1.weight": ["multi_modal_projector.linear_1.weight"],
    "v.linear2.weight": ["multi_modal_projector.linear_2.weight"],
}
_PIXTRAL_BLK_PRE = "vision_tower.transformer.layers.*."
CKPT_MAP_PIXTRAL_BLK = {
    "n1.weight":      [_PIXTRAL_BLK_PRE + "attention_norm.weight"],
    "n2.weight":      [_PIXTRAL_BLK_PRE + "ffn_norm.weight"],
    "qkv.weight":     [_PIXTRAL_BLK_PRE + "attention.q_proj.weight",
                       _PIXTRAL_BLK_PRE + "attention.k_proj.weight",
                       _PIXTRAL_BLK_PRE + "attention.v_proj.weight"],
    "out.weight":     [_PIXTRAL_BLK_PRE + "attention.o_proj.weight"],
    "gate_up.weight": [_PIXTRAL_BLK_PRE + "feed_forward.gate_proj.weight",
                       _PIXTRAL_BLK_PRE + "feed_forward.up_proj.weight"],
    "down.weight":    [_PIXTRAL_BLK_PRE + "feed_forward.down_proj.weight"],
}

CKPT_MAP_G4_VIS = {
    "v.patch.weight": ["model.vision_tower.patch_embedder.input_proj.weight"],
    "v.pos_x.weight": ["model.vision_tower.patch_embedder.position_embedding_table"],
    "v.pos_y.weight": ["model.vision_tower.patch_embedder.position_embedding_table"],
    "v.embed.weight": ["model.embed_vision.embedding_projection.weight"],
    "v.std_bias":     ["model.vision_tower.std_bias"],
    "v.std_scale":    ["model.vision_tower.std_scale"],
}

_G4_VIS_PRE = "model.vision_tower.encoder.layers.*."
CKPT_MAP_G4_VIS_BLK = {
    "in_norm":   [_G4_VIS_PRE + "input_layernorm.weight"],
    "qkv":       [_G4_VIS_PRE + "self_attn.q_proj.linear.weight",
                  _G4_VIS_PRE + "self_attn.k_proj.linear.weight",
                  _G4_VIS_PRE + "self_attn.v_proj.linear.weight"],
    "q_norm":    [_G4_VIS_PRE + "self_attn.q_norm.weight"],
    "k_norm":    [_G4_VIS_PRE + "self_attn.k_norm.weight"],
    "o":         [_G4_VIS_PRE + "self_attn.o_proj.linear.weight"],
    "post_attn": [_G4_VIS_PRE + "post_attention_layernorm.weight"],
    "pre_ff":    [_G4_VIS_PRE + "pre_feedforward_layernorm.weight"],
    "gate_up":   [_G4_VIS_PRE + "mlp.gate_proj.linear.weight",
                  _G4_VIS_PRE + "mlp.up_proj.linear.weight"],
    "down":      [_G4_VIS_PRE + "mlp.down_proj.linear.weight"],
    "post_ff":   [_G4_VIS_PRE + "post_feedforward_layernorm.weight"],
    "clip0.lo":  [_G4_VIS_PRE + "self_attn.q_proj.input_min"],
    "clip0.hi":  [_G4_VIS_PRE + "self_attn.q_proj.input_max"],
    "clip1.lo":  [_G4_VIS_PRE + "self_attn.q_proj.output_min"],
    "clip1.hi":  [_G4_VIS_PRE + "self_attn.q_proj.output_max"],
    "clip2.lo":  [_G4_VIS_PRE + "self_attn.k_proj.output_min"],
    "clip2.hi":  [_G4_VIS_PRE + "self_attn.k_proj.output_max"],
    "clip3.lo":  [_G4_VIS_PRE + "self_attn.o_proj.input_min"],
    "clip3.hi":  [_G4_VIS_PRE + "self_attn.o_proj.input_max"],
    "clip4.lo":  [_G4_VIS_PRE + "self_attn.o_proj.output_min"],
    "clip4.hi":  [_G4_VIS_PRE + "self_attn.o_proj.output_max"],
    "clip5.lo":  [_G4_VIS_PRE + "mlp.gate_proj.input_min"],
    "clip5.hi":  [_G4_VIS_PRE + "mlp.gate_proj.input_max"],
    "clip6.lo":  [_G4_VIS_PRE + "mlp.gate_proj.output_min"],
    "clip6.hi":  [_G4_VIS_PRE + "mlp.gate_proj.output_max"],
    "clip7.lo":  [_G4_VIS_PRE + "mlp.down_proj.input_min"],
    "clip7.hi":  [_G4_VIS_PRE + "mlp.down_proj.input_max"],
    "clip8.lo":  [_G4_VIS_PRE + "mlp.down_proj.output_min"],
    "clip8.hi":  [_G4_VIS_PRE + "mlp.down_proj.output_max"],
}

CKPT_MAP_MUSEGLIMMER = {
    "token_embd.weight":  ["model.language_model.embed_tokens.weight"],
    "output.weight":      ["lm_head.weight", "model.language_model.embed_tokens.weight"],
    "output_norm.weight": ["model.language_model.norm.weight"],
    "attn_norm.weight":   [PRE + ".*.input_layernorm.weight"],
    "attn_post.weight":   [PRE + ".*.post_attention_layernorm.weight"],
    "ffn_norm.weight":    [PRE + ".*.pre_feedforward_layernorm.weight"],
    "ffn_post.weight":    [PRE + ".*.post_feedforward_layernorm.weight"],
}

CKPT_MAP_MUSE_VIS = {
    "v.patch.weight":   ["model.vision_tower.patch_embedder.patch_embedding.weight"],
    "v.pos.weight":     ["model.vision_tower.patch_embedder.position_embedding_table.weight"],
    "v.lnpre.weight":   ["model.vision_tower.ln_pre.weight"],
    "v.lnpre.bias":     ["model.vision_tower.ln_pre.bias"],
    "v.lnpost.weight":  ["model.vision_tower.ln_post.weight"],
    "v.lnpost.bias":    ["model.vision_tower.ln_post.bias"],
    "v.mlp.fc1.weight": ["model.vision_adapter.fc1.weight"],
    "v.mlp.fc2.weight": ["model.vision_adapter.fc2.weight"],
    "v.proj.weight":    ["model.vision_projection.weight"],
}

_MUSE_VIS_PRE = "model.vision_tower.layers.*."
CKPT_MAP_MUSE_VIS_BLK = {
    "norm1.weight": [_MUSE_VIS_PRE + "norm1.weight"],
    "norm1.bias":   [_MUSE_VIS_PRE + "norm1.bias"],
    "qkv.weight":   [_MUSE_VIS_PRE + "attn.q_proj.weight",
                     _MUSE_VIS_PRE + "attn.k_proj.weight",
                     _MUSE_VIS_PRE + "attn.v_proj.weight"],
    "qkv.bias":     [_MUSE_VIS_PRE + "attn.q_proj.bias",
                     _MUSE_VIS_PRE + "attn.k_proj.bias",
                     _MUSE_VIS_PRE + "attn.v_proj.bias"],
    "proj.weight":  [_MUSE_VIS_PRE + "attn.proj.weight"],
    "proj.bias":    [_MUSE_VIS_PRE + "attn.proj.bias"],
    "norm2.weight": [_MUSE_VIS_PRE + "norm2.weight"],
    "norm2.bias":   [_MUSE_VIS_PRE + "norm2.bias"],
    "fc1.weight":   [_MUSE_VIS_PRE + "mlp.fc1.weight"],
    "fc1.bias":     [_MUSE_VIS_PRE + "mlp.fc1.bias"],
    "fc2.weight":   [_MUSE_VIS_PRE + "mlp.fc2.weight"],
    "fc2.bias":     [_MUSE_VIS_PRE + "mlp.fc2.bias"],
}

CKPT_MAP_MTP = {
    "attn_norm.weight":          ["mtp.layers.0.input_layernorm.weight"],
    "ffn_norm.weight":           ["mtp.layers.0.post_attention_layernorm.weight"],
    "attn_q_norm.weight":        ["mtp.layers.0.self_attn.q_norm.weight"],
    "attn_k_norm.weight":        ["mtp.layers.0.self_attn.k_norm.weight"],
    "ffn_gate_inp.weight":       ["mtp.layers.0.mlp.gate.weight"],
    "ffn_gate_up_shexp.weight":  ["mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                                  "mtp.layers.0.mlp.shared_expert.up_proj.weight"],
    "ffn_down_shexp.weight":     ["mtp.layers.0.mlp.shared_expert.down_proj.weight"],
    "ffn_gate_shexp.weight":     ["mtp.layers.0.mlp.shared_expert_gate.weight"],
    "qsa_qk.weight":             ["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"],
    "qsa_q_norm.weight":         ["mtp.layers.0.self_attn.indexer.q_layernorm.weight"],
    "qsa_k_norm.weight":         ["mtp.layers.0.self_attn.indexer.k_layernorm.weight"],
    "mtp.norm.weight":           ["mtp.norm.weight"],
    "mtp.fc_hidden.weight":      ["mtp.fc_hidden.weight"],
    "mtp.fc_embedding.weight":   ["mtp.fc_embedding.weight"],
    "mtp.pre_fc_norm_hidden.weight":    ["mtp.pre_fc_norm_hidden.weight"],
    "mtp.pre_fc_norm_embedding.weight": ["mtp.pre_fc_norm_embedding.weight"],
    "mtp.draft_head.weight":            ["lm_head.weight"],
}

# DFlash / DFlash2 drafter weights (rad_block_dflash2.h, rad_block_dflash1_ktq.h).
CKPT_MAP_DFLASH = {
    "dflash.fc.weight":          ["draft.fc.weight"],
    "dflash.hidden_norm.weight": ["draft.hidden_norm.weight"],
    "dflash.norm.weight":        ["draft.norm.weight"],
    "dflash.sel_proj.weight":    ["draft.candidate_selector.hidden_projection.weight"],
    "dflash.sel_pred":           ["draft.candidate_selector.predecessor_codebook"],
    "dflash.sel_succ":           ["draft.candidate_selector.successor_codebook"],
    "dflash.draft_head.weight":  ["lm_head.weight"],
    "dflash.rerank_head.weight": ["lm_head.weight"],
}
CKPT_MAP_DFLASH_BLK = {
    "attn_norm.weight":      ["draft.layers.*.input_layernorm.weight"],
    "ffn_norm.weight":       ["draft.layers.*.post_attention_layernorm.weight"],
    "attn_q_norm.weight":    ["draft.layers.*.self_attn.q_norm.weight"],
    "attn_k_norm.weight":    ["draft.layers.*.self_attn.k_norm.weight"],
    "attn_q.weight":         ["draft.layers.*.self_attn.q_proj.weight"],
    "attn_k.weight":         ["draft.layers.*.self_attn.k_proj.weight"],
    "attn_v.weight":         ["draft.layers.*.self_attn.v_proj.weight"],
    "attn_output.weight":    ["draft.layers.*.self_attn.o_proj.weight"],
    "ffn_gate_up.weight":    ["draft.layers.*.mlp.gate_proj.weight",
                              "draft.layers.*.mlp.up_proj.weight"],
    "ffn_down.weight":       ["draft.layers.*.mlp.down_proj.weight"],
    "attn_conv_proj.weight": ["draft.layers.*.attention_conv.kernel_projection.weight"],
    "attn_conv_base":        ["draft.layers.*.attention_conv.base_kernel"],
    "ffn_conv_proj.weight":  ["draft.layers.*.mlp_conv.kernel_projection.weight"],
    "ffn_conv_base":         ["draft.layers.*.mlp_conv.base_kernel"],
    "attn_sinks":            ["draft.layers.*.self_attn.attention_sink_bias"],
}

# Vision tower weights (rad_block_vit.h).
CKPT_MAP_VIT = {
    "v.patch.weight":       ["model.visual.patch_embed.proj.weight"],
    "v.patch.bias":         ["model.visual.patch_embed.proj.bias"],
    "v.pos.weight":         ["model.visual.pos_embed.weight"],
    "v.merger.norm.weight": ["model.visual.merger.norm.weight"],
    "v.merger.norm.bias":   ["model.visual.merger.norm.bias"],
    "v.merger.fc1.weight":  ["model.visual.merger.linear_fc1.weight"],
    "v.merger.fc1.bias":    ["model.visual.merger.linear_fc1.bias"],
    "v.merger.fc2.weight":    ["model.visual.merger.linear_fc2.weight"],
    "v.merger.fc2.bias":      ["model.visual.merger.linear_fc2.bias"],
    "v.linear_proj.0.weight": ["linear_proj.0.weight"],
    "v.linear_proj.0.bias":   ["linear_proj.0.bias"],
    "v.linear_proj.2.weight": ["linear_proj.2.weight"],
    "v.linear_proj.2.bias":   ["linear_proj.2.bias"],
}
CKPT_MAP_VIT_BLK = {
    "norm1.weight": ["model.visual.blocks.*.norm1.weight"],
    "norm1.bias":   ["model.visual.blocks.*.norm1.bias"],
    "qkv.weight":   ["model.visual.blocks.*.attn.qkv.weight"],
    "qkv.bias":     ["model.visual.blocks.*.attn.qkv.bias"],
    "proj.weight":  ["model.visual.blocks.*.attn.proj.weight"],
    "proj.bias":    ["model.visual.blocks.*.attn.proj.bias"],
    "norm2.weight": ["model.visual.blocks.*.norm2.weight"],
    "norm2.bias":   ["model.visual.blocks.*.norm2.bias"],
    "fc1.weight":   ["model.visual.blocks.*.mlp.linear_fc1.weight"],
    "fc1.bias":     ["model.visual.blocks.*.mlp.linear_fc1.bias"],
    "fc2.weight":   ["model.visual.blocks.*.mlp.linear_fc2.weight"],
    "fc2.bias":     ["model.visual.blocks.*.mlp.linear_fc2.bias"],
}
CKPT_MAP_VIT_DS = {
    "norm.weight": ["model.visual.deepstack_merger_list.*.norm.weight"],
    "norm.bias":   ["model.visual.deepstack_merger_list.*.norm.bias"],
    "fc1.weight":  ["model.visual.deepstack_merger_list.*.linear_fc1.weight"],
    "fc1.bias":    ["model.visual.deepstack_merger_list.*.linear_fc1.bias"],
    "fc2.weight":  ["model.visual.deepstack_merger_list.*.linear_fc2.weight"],
    "fc2.bias":    ["model.visual.deepstack_merger_list.*.linear_fc2.bias"],
}

# C-RADIO vision/video tower weights (plugins/nemotronh_ktq/radio.h).
CKPT_MAP_RADIO = {
    "v.patch.weight": [
        "vision_model.radio_model.model.patch_generator.video_embedder.weight",
        "vision_model.radio_model.model.patch_generator.embedder.weight",
    ],
    "v.pos.weight":       ["vision_model.radio_model.model.patch_generator.pos_embed"],
    "v.prefix.weight":    ["vision_model.radio_model.model.patch_generator.cls_token.token"],
    "v.proj.norm.weight": ["mlp1.0.weight"],
    "v.proj.fc1.weight":  ["mlp1.1.weight"],
    "v.proj.fc2.weight":  ["mlp1.3.weight"],
}
CKPT_MAP_RADIO_BLK = {
    "norm1.weight": ["vision_model.radio_model.model.blocks.*.norm1.weight"],
    "norm1.bias":   ["vision_model.radio_model.model.blocks.*.norm1.bias"],
    "qkv.weight":   ["vision_model.radio_model.model.blocks.*.attn.qkv.weight"],
    "qkv.bias":     ["vision_model.radio_model.model.blocks.*.attn.qkv.bias"],
    "proj.weight":  ["vision_model.radio_model.model.blocks.*.attn.proj.weight"],
    "proj.bias":    ["vision_model.radio_model.model.blocks.*.attn.proj.bias"],
    "norm2.weight": ["vision_model.radio_model.model.blocks.*.norm2.weight"],
    "norm2.bias":   ["vision_model.radio_model.model.blocks.*.norm2.bias"],
    "fc1.weight":   ["vision_model.radio_model.model.blocks.*.mlp.fc1.weight"],
    "fc1.bias":     ["vision_model.radio_model.model.blocks.*.mlp.fc1.bias"],
    "fc2.weight":   ["vision_model.radio_model.model.blocks.*.mlp.fc2.weight"],
    "fc2.bias":     ["vision_model.radio_model.model.blocks.*.mlp.fc2.bias"],
}

# LiLiCorr correlator weights (plugins/nemotronh_ktq/rad_block_lilicorr_ktq.h).
CKPT_MAP_LILICORR = {
    "dflash.lili.token_proj.weight":   ["draft.lilicorr.token_proj.weight"],
    "dflash.lili.token_proj.bias":     ["draft.lilicorr.token_proj.bias"],
    "dflash.lili.pass_proj.weight":    ["draft.lilicorr.pass_hidden_proj.weight"],
    "dflash.lili.pass_proj.bias":      ["draft.lilicorr.pass_hidden_proj.bias"],
    "dflash.lili.context_proj.weight": ["draft.lilicorr.context_proj.weight"],
    "dflash.lili.context_proj.bias":   ["draft.lilicorr.context_proj.bias"],
    "dflash.lili.feature_norm.weight": ["draft.lilicorr.feature_norm.weight"],
    "dflash.lili.feature_norm.bias":   ["draft.lilicorr.feature_norm.bias"],
    "dflash.lili.feature_up.weight":   ["draft.lilicorr.feature_mlp.up_proj.weight"],
    "dflash.lili.feature_up.bias":     ["draft.lilicorr.feature_mlp.up_proj.bias"],
    "dflash.lili.feature_down.weight": ["draft.lilicorr.feature_mlp.down_proj.weight"],
    "dflash.lili.feature_down.bias":   ["draft.lilicorr.feature_mlp.down_proj.bias"],
    "dflash.lili.slot_embedding":      ["draft.lilicorr.slot_embedding"],
    "dflash.lili.rank_embedding":      ["draft.lilicorr.rank_embedding"],
    "dflash.lili.relative_slot_bias":  ["draft.lilicorr.relative_slot_bias"],
    "dflash.lili.same_slot_bias":      ["draft.lilicorr.same_slot_bias"],
    "dflash.lili.output_norm.weight":  ["draft.lilicorr.output_norm.weight"],
    "dflash.lili.anchor_norm.weight":  ["draft.lilicorr.anchor_norm.weight"],
    "dflash.lili.factor_proj.weight":  ["draft.lilicorr.factor_input_proj.weight"],
    "dflash.lili.factor_proj.bias":    ["draft.lilicorr.factor_input_proj.bias"],
    "dflash.lili.edge.weight":         ["draft.lilicorr.out_head.weight",
                                        "draft.lilicorr.in_head.weight"],
    "dflash.lili.edge.bias":           ["draft.lilicorr.out_head.bias",
                                        "draft.lilicorr.in_head.bias"],
    "dflash.lili.anchor_out.weight":   ["draft.lilicorr.anchor_out_head.weight"],
    "dflash.lili.anchor_out.bias":     ["draft.lilicorr.anchor_out_head.bias"],
}
CKPT_MAP_LILICORR_BLK = {
    "attn_norm.weight": ["draft.lilicorr.layers.*.attn_norm.weight"],
    "attn_in.weight":   ["draft.lilicorr.layers.*.attn.in_proj_weight"],
    "attn_in.bias":     ["draft.lilicorr.layers.*.attn.in_proj_bias"],
    "attn_out.weight":  ["draft.lilicorr.layers.*.attn.out_proj.weight"],
    "attn_out.bias":    ["draft.lilicorr.layers.*.attn.out_proj.bias"],
    "mlp_norm.weight":  ["draft.lilicorr.layers.*.mlp_norm.weight"],
    "mlp_up.weight":    ["draft.lilicorr.layers.*.mlp.up_proj.weight"],
    "mlp_up.bias":      ["draft.lilicorr.layers.*.mlp.up_proj.bias"],
    "mlp_down.weight":  ["draft.lilicorr.layers.*.mlp.down_proj.weight"],
    "mlp_down.bias":    ["draft.lilicorr.layers.*.mlp.down_proj.bias"],
}

# DeepSeek-V4.1 quantizes routed experts (ffn_gate_up_exps / ffn_down_exps) via ktqi;
# trunk dense projections stay on checkpoint quantizers (rtn / cast).
KTQ_STEMS_DEEPSEEK41 = {}

CKPT_MAP_DEEPSEEK41 = {
    "token_embd.weight":           ["embed.weight", "token_embd.weight"],
    "output.weight":               ["head.weight", "output.weight"],
    "output_norm.weight":          ["norm.weight", "output_norm.weight"],
    "per_layer_token_embd.weight": ["per_layer_token_embd.weight",
                                    "layers.*.engram.embed.weight"],
    "dspark.enc.output_norm.weight": ["mtp.0.main_norm.weight",
                                      "dspark.enc.output_norm.weight"],
    "dspark.output_norm.weight":   ["mtp.*.norm.weight", "dspark.output_norm.weight"],
    "dspark.fc.weight":            ["mtp.0.main_proj.weight", "dspark.fc.weight"],
    "dspark.markov_w1.weight":     ["mtp.*.markov_head.embed.weight",
                                    "dspark.markov_w1.weight"],
    "dspark.markov_w2.weight":     ["mtp.*.markov_head.head.weight",
                                    "dspark.markov_w2.weight"],
    "v.patch.weight":              ["vision.patch_embed.proj.weight", "v.patch.weight"],
    "v.patch.bias":                ["vision.patch_embed.proj.bias", "v.patch.bias"],
    "v.post.weight":               ["vision.norm.weight", "v.post.weight"],
    "v.merger1.weight":            ["aligner.w1.weight", "v.merger1.weight"],
    "v.merger1.bias":              ["aligner.w1.bias", "v.merger1.bias"],
    "v.merger2.weight":            ["aligner.w2.weight", "v.merger2.weight"],
    "v.merger2.bias":              ["aligner.w2.bias", "v.merger2.bias"],
    "v.image_start":               ["image_start", "v.image_start"],
    "v.image_end":                 ["image_end", "v.image_end"],
    "v.image_newline":             ["image_newline", "v.image_newline"],
}

CKPT_MAP_DEEPSEEK41_VIS_BLK = {
    "n1.weight":       ["vision.blocks.*.norm1.weight", "v.blk.*.n1.weight"],
    "n2.weight":       ["vision.blocks.*.norm2.weight", "v.blk.*.n2.weight"],
    "qkv.weight":      ["vision.blocks.*.attn.wqkv.weight", "v.blk.*.qkv.weight"],
    "qkv.bias":        ["vision.blocks.*.attn.wqkv.bias", "v.blk.*.qkv.bias"],
    "out.weight":      ["vision.blocks.*.attn.wo.weight", "v.blk.*.out.weight"],
    "out.bias":        ["vision.blocks.*.attn.wo.bias", "v.blk.*.out.bias"],
    "gate_up.weight":  ["vision.blocks.*.mlp.w1.weight", "v.blk.*.gate_up.weight"],
    "down.weight":     ["vision.blocks.*.mlp.w2.weight", "v.blk.*.down.weight"],
}

CKPT_MAP_DEEPSEEK41_BLK = {
    "attn_norm.weight":            ["layers.*.attn_norm.weight", "mtp.*.attn_norm.weight",
                                    "blk.*.attn_norm.weight"],
    "ffn_norm.weight":             ["layers.*.ffn_norm.weight", "mtp.*.ffn_norm.weight",
                                    "blk.*.ffn_norm.weight"],
    "hc_attn_base.weight":         ["layers.*.hc_attn_base", "mtp.*.hc_attn_base",
                                    "blk.*.hc_attn_base.weight"],
    "hc_attn_fn.weight":           ["layers.*.hc_attn_fn", "mtp.*.hc_attn_fn",
                                    "blk.*.hc_attn_fn.weight"],
    "hc_attn_scale.weight":        ["layers.*.hc_attn_scale", "mtp.*.hc_attn_scale",
                                    "blk.*.hc_attn_scale.weight"],
    "hc_ffn_base.weight":          ["layers.*.hc_ffn_base", "mtp.*.hc_ffn_base",
                                    "blk.*.hc_ffn_base.weight"],
    "hc_ffn_fn.weight":            ["layers.*.hc_ffn_fn", "mtp.*.hc_ffn_fn",
                                    "blk.*.hc_ffn_fn.weight"],
    "hc_ffn_scale.weight":         ["layers.*.hc_ffn_scale", "mtp.*.hc_ffn_scale",
                                    "blk.*.hc_ffn_scale.weight"],
    "attn_sinks.weight":           ["layers.*.attn.attn_sink", "mtp.*.attn.attn_sink",
                                    "blk.*.attn_sinks.weight"],
    "attn_q_a.weight":             ["layers.*.attn.wq_a.weight", "mtp.*.attn.wq_a.weight",
                                    "blk.*.attn_q_a.weight"],
    "attn_q_a_norm.weight":        ["layers.*.attn.q_norm.weight", "mtp.*.attn.q_norm.weight",
                                    "blk.*.attn_q_a_norm.weight"],
    "attn_q_b.weight":             ["layers.*.attn.wq_b.weight", "mtp.*.attn.wq_b.weight",
                                    "blk.*.attn_q_b.weight"],
    "attn_kv.weight":              ["layers.*.attn.wkv.weight", "mtp.*.attn.wkv.weight",
                                    "blk.*.attn_kv.weight"],
    "attn_kv_a_norm.weight":       ["layers.*.attn.kv_norm.weight", "mtp.*.attn.kv_norm.weight",
                                    "blk.*.attn_kv_a_norm.weight"],
    "attn_output_a.*.weight":      ["layers.*.attn.wo_a.weight", "mtp.*.attn.wo_a.weight",
                                    "blk.*.attn_output_a.weight", "blk.*.attn_output_a.*.weight"],
    "attn_output_a.weight":        ["layers.*.attn.wo_a.weight", "mtp.*.attn.wo_a.weight",
                                    "blk.*.attn_output_a.weight"],
    "attn_output_b.weight":        ["layers.*.attn.wo_b.weight", "mtp.*.attn.wo_b.weight",
                                    "blk.*.attn_output_b.weight"],
    "attn_compressor_kvg.weight":  ["layers.*.attn.compressor.wkv.weight",
                                    "layers.*.attn.compressor.wgate.weight",
                                    "blk.*.attn_compressor_kv.weight",
                                    "blk.*.attn_compressor_gate.weight",
                                    "blk.*.attn_compressor_kvg.weight"],
    "attn_compressor_kv.weight":   ["layers.*.attn.compressor.wkv.weight",
                                    "blk.*.attn_compressor_kv.weight"],
    "attn_compressor_gate.weight": ["layers.*.attn.compressor.wgate.weight",
                                    "blk.*.attn_compressor_gate.weight"],
    "attn_compressor_norm.weight": ["layers.*.attn.compressor.norm.weight",
                                    "blk.*.attn_compressor_norm.weight"],
    "indexer.attn_k.weight":       ["layers.*.attn.indexer.wk.weight",
                                    "blk.*.indexer.attn_k.weight"],
    "indexer.attn_q_b.weight":     ["layers.*.attn.indexer.wq_b.weight",
                                    "blk.*.indexer.attn_q_b.weight"],
    "indexer.proj.weight":         ["layers.*.attn.indexer.weights_proj.weight",
                                    "blk.*.indexer.proj.weight"],
    "indexer.k_norm.weight":       ["layers.*.attn.indexer.k_norm.weight",
                                    "blk.*.indexer.k_norm.weight"],
    "engram_gate.weight":          ["layers.*.engram.q_weight", "layers.*.engram.k_weight",
                                    "blk.*.engram_gate.weight"],
    "engram_kv.weight":            ["layers.*.engram.wkv.weight", "blk.*.engram_kv.weight"],
    "glm_router.weight":           ["layers.*.ffn.gate.weight", "mtp.*.ffn.gate.weight",
                                    "blk.*.ffn_gate_inp.weight", "blk.*.glm_router.weight"],
    "glm_router.correction":       ["layers.*.ffn.gate.bias", "mtp.*.ffn.gate.bias",
                                    "blk.*.exp_probs_b.bias", "blk.*.glm_router.correction"],
    "glm_router.correction_vl":    ["layers.*.ffn.gate.bias_vl", "mtp.*.ffn.gate.bias_vl",
                                    "blk.*.exp_probs_b_vl.bias",
                                    "blk.*.glm_router.correction_vl"],
    "ffn_gate_up_shexp.weight":    ["layers.*.ffn.shared_experts.w1.weight",
                                    "layers.*.ffn.shared_experts.w3.weight",
                                    "mtp.*.ffn.shared_experts.w1.weight",
                                    "mtp.*.ffn.shared_experts.w3.weight",
                                    "blk.*.ffn_gate_shexp.weight",
                                    "blk.*.ffn_up_shexp.weight",
                                    "blk.*.ffn_gate_up_shexp.weight"],
    "ffn_gate_shexp.weight":       ["layers.*.ffn.shared_experts.w1.weight",
                                    "mtp.*.ffn.shared_experts.w1.weight",
                                    "blk.*.ffn_gate_shexp.weight"],
    "ffn_up_shexp.weight":         ["layers.*.ffn.shared_experts.w3.weight",
                                    "mtp.*.ffn.shared_experts.w3.weight",
                                    "blk.*.ffn_up_shexp.weight"],
    "ffn_down_shexp.weight":       ["layers.*.ffn.shared_experts.w2.weight",
                                    "mtp.*.ffn.shared_experts.w2.weight",
                                    "blk.*.ffn_down_shexp.weight"],
}

ROLES = (".trellis", ".suh", ".svh")


def detect_layout(level_names, ckpt_names, arch="auto"):
    all_names = list(ckpt_names) + list(level_names)
    if arch in ("qwen4", "qwen4moe", "qwen4exp"):
        layout = "qwen35"
    elif arch in ("mistral3", "ministral3"):
        layout = "ministral3"
    elif arch in ("mistrallarge5", "nemochonk"):
        layout = "nemochonk"
    elif arch in ("ling", "qwen35", "nemotronh", "ricursive", "gemma4", "hy4", "museglimmer", "deepseek41"):
        layout = arch
    else:
        has_nemochonk = any(
            n.startswith(("layers.", "mtp_layers.", "wide_residual_readout."))
            or n in ("mtp_linear.weight", "mtp_linear.trellis", "tok_embeddings.weight")
            for n in all_names
        )
        has_nh = any(
            n.startswith(p + ".") for n in all_names for p in NH_BASE_PRES
        ) or any(n.startswith("language_model.lm_head.") for n in all_names)
        has_ministral3 = any(
            n.startswith(("language_model.layers.", "language_model.model.layers.",
                          "vision_tower.patch_conv.", "multi_modal_projector.patch_merger."))
            or n in ("language_model.score.weight", "language_model.embed_tokens.weight")
            for n in all_names
        )
        has_lm_layers = any(n.startswith(PRE + ".") for n in all_names)
        has_museglimmer = any(
            n.startswith(("model.vision_adapter.", "model.vision_projection."))
            or n.startswith("model.vision_tower.layers.")
            or n.startswith("model.vision_tower.patch_embedder.patch_embedding.")
            or (n.startswith(PRE + ".") and ".self_attn.gate_proj." in n)
            for n in all_names
        )
        has_gemma4 = (
            any(
                n.startswith(("model.vision_tower.", "model.embed_vision.", "model.vision_embedder."))
                or "embed_tokens_per_layer" in n
                or "per_layer_model_projection" in n
                for n in all_names
            )
            or any(
                n.startswith(PRE + ".")
                and (
                    n.endswith(".layer_scalar")
                    or ".pre_feedforward_layernorm" in n
                    or ".post_feedforward_layernorm" in n
                    or ".router." in n
                    or (".experts." in n and ".mlp.experts." not in n)
                )
                for n in all_names
            )
        )
        has_hy4 = any(
            ".engram_layer." in n
            or ".hc_attn_layer." in n
            or n.startswith(HY4_DFLY_PRE + ".")
            or ".routed_expert_down_proj." in n
            or ".linear_gate." in n
            for n in all_names
        )
        has_deepseek41 = any(
            ".hc_attn_fn" in n
            or ".hc_attn_base." in n
            or ".attn_compressor_" in n
            or ".attn.compressor." in n
            or ".attn.wo_a." in n
            or n.startswith(("dspark.", "engram.", "deepseek41."))
            or n in ("mtp.0.main_proj.weight", "per_layer_token_embd.weight")
            for n in all_names
        )
        has_model_layers = any(n.startswith(RICURSIVE_PRE + ".") for n in all_names)
        has_ricursive_marker = (
            any(".self_attn." in n for n in all_names)
            or "model.embed_tokens.weight" in all_names
            or any(".value_res_lambda" in n for n in all_names)
        )
        has_ling_attn = any(".attention." in n for n in all_names)
        if has_nh:
            layout = "nemotronh"
        elif has_deepseek41:
            layout = "deepseek41"
        elif has_nemochonk:
            layout = "nemochonk"
        elif has_ministral3:
            layout = "ministral3"
        elif has_museglimmer:
            layout = "museglimmer"
        elif has_gemma4:
            layout = "gemma4"
        elif has_lm_layers:
            layout = "qwen35"
        elif has_hy4:
            layout = "hy4"
        elif has_deepseek41:
            layout = "deepseek41"
        elif has_model_layers and has_ricursive_marker and not has_ling_attn:
            layout = "ricursive"
        elif has_model_layers:
            layout = "ling"
        else:
            layout = "qwen35"
    mtp_layer = None
    if layout == "ling":
        for n in all_names:
            m = re.fullmatch(r"model\.layers\.(\d+)\.enorm\.weight", n)
            if m:
                mtp_layer = int(m.group(1))
                break
        if mtp_layer is None:
            for n in all_names:
                m = re.fullmatch(r"model\.layers\.(\d+)\.eh_proj\.(?:weight|trellis)", n)
                if m:
                    mtp_layer = int(m.group(1))
                    break
    elif layout == "qwen35" and any(n.startswith("mtp.layers.0.") for n in all_names):
        max_l = -1
        for n in all_names:
            m = re.match(r"model\.language_model\.layers\.(\d+)\.", n)
            if m:
                li = int(m.group(1))
                if li > max_l:
                    max_l = li
        if max_l >= 0:
            mtp_layer = max_l + 1
    elif layout == "deepseek41" and any(n.startswith("mtp.") for n in all_names):
        max_l = -1
        for n in all_names:
            m = re.match(r"layers\.(\d+)\.", n)
            if m:
                li = int(m.group(1))
                if li > max_l:
                    max_l = li
        if max_l >= 0:
            mtp_layer = max_l + 1
    return layout, mtp_layer


def read_names(directory, why):
    path = os.path.join(directory, "model.safetensors.index.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                index = json.load(f)
        except (OSError, ValueError) as e:
            sys.exit("cannot read %s (%s): %s" % (path, why, e))
        if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
            sys.exit("%s: no weight_map (%s)" % (path, why))
        return sorted(index["weight_map"])

    single = os.path.join(directory, "model.safetensors")
    if os.path.exists(single):
        try:
            sz = os.path.getsize(single)
            with open(single, "rb") as f:
                len8 = f.read(8)
                if len(len8) != 8:
                    sys.exit("cannot read %s (%s): short safetensors header" % (single, why))
                hlen = int.from_bytes(len8, "little")
                if hlen > sz - 8 or hlen > (1 << 30):
                    sys.exit("cannot read %s (%s): invalid safetensors header length %d" % (single, why, hlen))
                header = json.loads(f.read(hlen).decode("utf-8"))
        except (OSError, ValueError, UnicodeDecodeError) as e:
            sys.exit("cannot read %s (%s): %s" % (single, why, e))
        if not isinstance(header, dict):
            sys.exit("%s: malformed safetensors header (%s)" % (single, why))
        return sorted(k for k in header if k != "__metadata__")

    sys.exit("cannot read %s (%s): neither model.safetensors.index.json nor model.safetensors exists" % (directory, why))


def parse_recipe(path):
    lines = []
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        sys.exit("cannot read the recipe: %s" % e)
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 2:
            sys.exit("%s:%d: not a rule (pattern quantizer [key=value ...]): %r" % (path, no, raw))
        opts = {}
        for o in fields[2:]:
            if "=" not in o:
                sys.exit("%s:%d: the option %r has no =" % (path, no, o))
            key, value = o.split("=", 1)
            opts[key] = value
        lines.append((no, fields[0], fields[1], opts))
    if not lines:
        sys.exit("%s: no rules" % path)
    return lines


def ktq_globs(pattern, layout="qwen35", mtp_layer=None):
    """Return the level tensor-name globs that a ktqi rule reads."""
    def roles(base):
        return [base + r for r in ROLES]

    if layout == "nemotronh":
        experts_map = KTQ_EXPERTS_NEMOTRONH
    elif layout == "nemochonk":
        experts_map = KTQ_EXPERTS_NEMOCHONK
    elif layout == "gemma4":
        experts_map = KTQ_EXPERTS_GEMMA4
    else:
        experts_map = KTQ_EXPERTS
    if layout == "nemotronh":
        pres = NH_PRES
        stems = KTQ_STEMS_NEMOTRONH
    elif layout == "nemochonk":
        pres = NEMOCHONK_PRES
        stems = KTQ_STEMS_NEMOCHONK
    elif layout == "gemma4":
        pres = (PRE,)
        stems = KTQ_STEMS_GEMMA4
    elif layout == "museglimmer":
        pres = (PRE,)
        stems = KTQ_STEMS_MUSEGLIMMER
    elif layout == "ministral3":
        pres = MINISTRAL3_PRES
        stems = KTQ_STEMS_MINISTRAL3
    elif layout == "hy4":
        pres = (HY4_PRE,)
        stems = KTQ_STEMS_HY4
    elif layout == "ricursive":
        pres = (RICURSIVE_PRE,)
        stems = KTQ_STEMS_RICURSIVE
    elif layout == "ling":
        pres = (LING_PRE,)
        stems = KTQ_STEMS_LING
    elif layout == "deepseek41":
        pres = ("layers",)
        stems = KTQ_STEMS_DEEPSEEK41
    else:
        pres = (PRE,)
        stems = KTQ_STEMS

    m_mtp_exp = re.fullmatch(r"mtp\.blk\.(\*|\d+)\.ffn_(gate_up|up|down)_exps\.\*\.weight", pattern)
    if m_mtp_exp and ("ffn_%s_exps" % m_mtp_exp.group(2)) in experts_map:
        sel, proj_kind = m_mtp_exp.group(1), m_mtp_exp.group(2)
        projs = experts_map["ffn_%s_exps" % proj_kind]
        mtp_pres = ("mtp.layers.0", "mtp_layers.0")
        if sel == "*":
            return [g for pr in mtp_pres for p in projs for g in roles(pr + "." + p)] + [
                g for pr in ("draft.model.layers.*", "mtp.layers.*", "model.layers.*", "layers.*")
                for p in projs for g in roles(pr + "." + p)
            ]
        return [g for pr in mtp_pres for p in projs for g in roles(pr + "." + p)] + [
            g for pr in ("draft.model.layers", "mtp.layers", "model.layers", "layers")
            for p in projs for g in roles("%s.%s.%s" % (pr, sel, p))
        ]
    m = re.fullmatch(r"blk\.(\*|\d+)\.ffn_(gate_up|up|down)_exps\.\*\.weight", pattern)
    if m and layout == "deepseek41":
        sel, proj_kind = m.group(1), m.group(2)
        if proj_kind == "gate_up":
            if sel == "*":
                projs = ("layers.*.ffn.experts.*.w1", "layers.*.ffn.experts.*.w3",
                         "mtp.*.ffn.experts.*.w1", "mtp.*.ffn.experts.*.w3",
                         "blk.*.ffn_gate_exps.*", "blk.*.ffn_up_exps.*",
                         "blk.*.ffn_gate_up_exps.*")
            elif mtp_layer is not None and int(sel) >= mtp_layer:
                st = int(sel) - mtp_layer
                projs = ("mtp.%d.ffn.experts.*.w1" % st, "mtp.%d.ffn.experts.*.w3" % st,
                         "blk.%s.ffn_gate_exps.*" % sel, "blk.%s.ffn_up_exps.*" % sel,
                         "blk.%s.ffn_gate_up_exps.*" % sel)
            else:
                projs = ("layers.%s.ffn.experts.*.w1" % sel, "layers.%s.ffn.experts.*.w3" % sel,
                         "blk.%s.ffn_gate_exps.*" % sel, "blk.%s.ffn_up_exps.*" % sel,
                         "blk.%s.ffn_gate_up_exps.*" % sel)
            return [g for p in projs for g in roles(p)]
        if proj_kind == "down":
            if sel == "*":
                projs = ("layers.*.ffn.experts.*.w2", "mtp.*.ffn.experts.*.w2",
                         "blk.*.ffn_down_exps.*")
            elif mtp_layer is not None and int(sel) >= mtp_layer:
                st = int(sel) - mtp_layer
                projs = ("mtp.%d.ffn.experts.*.w2" % st, "blk.%s.ffn_down_exps.*" % sel)
            else:
                projs = ("layers.%s.ffn.experts.*.w2" % sel, "blk.%s.ffn_down_exps.*" % sel)
            return [g for p in projs for g in roles(p)]
    if m and ("ffn_%s_exps" % m.group(2)) in experts_map:
        sel, proj_kind = m.group(1), m.group(2)
        projs = experts_map["ffn_%s_exps" % proj_kind]
        if sel == "*":
            globs = [g for pr in pres for p in projs for g in roles(pr + ".*." + p)]
            if layout == "qwen35":
                globs += [g for p in projs for g in roles("mtp.layers.0." + p)]
            return globs
        if layout == "qwen35" and mtp_layer is not None and int(sel) == mtp_layer:
            return [g for p in projs for g in roles("mtp.layers.0." + p)]
        return [g for pr in pres for p in projs for g in roles("%s.%s.%s" % (pr, sel, p))]
    m = re.fullmatch(r"blk\.(\*|\d+)\.([a-z_0-9]+)\.weight", pattern)
    if m and m.group(2) in stems:
        sel, stem = m.group(1), m.group(2)
        if sel == "*":
            globs = [g for pr in pres for p in stems[stem] for g in roles(pr + ".*." + p)]
            if layout == "qwen35" and stem in KTQ_STEMS_MTP:
                globs += [g for p in stems[stem] for g in roles("mtp.layers.0." + p)]
            return globs
        if layout == "qwen35" and mtp_layer is not None and int(sel) == mtp_layer:
            return [g for p in stems[stem] for g in roles("mtp.layers.0." + p)]
        return [g for pr in pres for p in stems[stem] for g in roles("%s.%s.%s" % (pr, sel, p))]
    if pattern == "mtp.fc.weight" and layout == "qwen35":
        return roles("mtp.fc")
    if pattern in MTP_MLP_PROJS and layout == "qwen35":
        return [g for p in MTP_MLP_PROJS[pattern] for g in roles(p)]
    if pattern == "mtp.eh_proj.weight" and layout == "nemochonk":
        return roles("mtp_linear") + roles("mtp.eh_proj")
    if layout == "nemochonk":
        m_nc = re.fullmatch(r"mtp\.blk\.(\*|\d+)\.([a-z_0-9]+)\.weight", pattern)
        if m_nc and m_nc.group(2) in KTQ_STEMS_NEMOCHONK:
            sel, stem = m_nc.group(1), m_nc.group(2)
            mtp_pres = ("mtp_layers.0", "mtp.layers.0")
            if sel == "*":
                return [g for pr in mtp_pres for p in KTQ_STEMS_NEMOCHONK[stem] for g in roles(pr + "." + p)] + [
                    g for pr in ("mtp_layers.*", "mtp.layers.*", "model.layers.*")
                    for p in KTQ_STEMS_NEMOCHONK[stem] for g in roles(pr + "." + p)
                ]
            return [g for pr in mtp_pres for p in KTQ_STEMS_NEMOCHONK[stem] for g in roles(pr + "." + p)] + [
                g for pr in ("mtp_layers", "mtp.layers", "model.layers")
                for p in KTQ_STEMS_NEMOCHONK[stem] for g in roles("%s.%s.%s" % (pr, sel, p))
            ]
    if pattern == "mtp.eh_proj.weight" and layout == "ling":
        return roles("%s.%d.eh_proj" % (LING_PRE, mtp_layer)) if mtp_layer is not None else []
    if pattern == "ple_token_embd.weight" and layout == "gemma4":
        return roles("model.language_model.embed_tokens_per_layer")
    if pattern == "ple_model_proj.weight" and layout == "gemma4":
        return roles("model.language_model.per_layer_model_projection")
    if layout == "hy4":
        if pattern in KTQ_HY4_DFLY:
            return [g for p in KTQ_HY4_DFLY[pattern] for g in roles(p)]
        m_df = re.fullmatch(r"dfly\.blk\.(\*|\d+)\.([a-z_0-9]+)\.weight", pattern)
        if m_df and m_df.group(2) in KTQ_STEMS_HY4_DFLY_BLK:
            sel, stem = m_df.group(1), m_df.group(2)
            pre_df = (HY4_DFLY_PRE + ".*") if sel == "*" else ("%s.%s" % (HY4_DFLY_PRE, sel))
            return [g for p in KTQ_STEMS_HY4_DFLY_BLK[stem] for g in roles(pre_df + "." + p)]
    if layout == "gemma4":
        if pattern == "mtp.output.weight":
            return (roles("draft.lm_head") + roles("lm_head") +
                    roles("draft.model.embed_tokens") + roles("model.language_model.embed_tokens"))
        if pattern == "mtp.pre_proj.weight":
            return roles("draft.pre_projection")
        if pattern == "mtp.post_proj.weight":
            return roles("draft.post_projection")
        m_g4 = re.fullmatch(r"mtp\.blk\.(\*|\d+)\.([a-z_0-9]+)\.weight", pattern)
        if m_g4 and m_g4.group(2) in KTQ_STEMS_GEMMA4:
            sel, stem = m_g4.group(1), m_g4.group(2)
            pre_g4 = "draft.model.layers.*" if sel == "*" else ("draft.model.layers.%s" % sel)
            return [g for p in KTQ_STEMS_GEMMA4[stem] for g in roles(pre_g4 + "." + p)]
    if pattern == "token_embd.weight":
        if layout == "nemotronh":
            return [g for base in NH_BASE_PRES for g in roles(base + ".embeddings")]
        if layout == "ministral3":
            return (roles("language_model.embed_tokens") +
                    roles("language_model.model.embed_tokens") +
                    roles("model.embed_tokens"))
        if layout in ("ricursive", "hy4"):
            return roles("model.embed_tokens")
        if layout == "deepseek41":
            return roles("embed") + roles("token_embd")
        return roles("model.word_embeddings" if layout == "ling" else "model.language_model.embed_tokens")
    if pattern == "output.weight":
        if layout in ("nemotronh", "ministral3"):
            return [g for h in NH_HEADS for g in roles(h)]
        if layout == "nemochonk":
            return roles("output") + roles("lm_head")
        if layout in ("gemma4", "museglimmer"):
            return roles("lm_head") + roles("model.language_model.embed_tokens")
        if layout == "deepseek41":
            return roles("head") + roles("output")
        return roles("lm_head")
    sys.exit("the ktqi pattern %r is not one the mapping knows" % pattern)


def ckpt_globs(pattern, layout="qwen35", mtp_layer=None):
    """Return the checkpoint tensor-name globs that a rtn / cast rule reads."""
    if pattern in CKPT_MAP_LILICORR:
        return list(CKPT_MAP_LILICORR[pattern])
    m = re.fullmatch(r"dflash\.lili\.blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_LILICORR_BLK:
        return list(CKPT_MAP_LILICORR_BLK[m.group(1)])

    if layout == "nemotronh" and pattern in ("dflash.draft_head.weight", "dflash.rerank_head.weight"):
        return ["language_model.lm_head.weight", "lm_head.weight"]
    if layout == "gemma4" and pattern in ("dflash.draft_head.weight", "dflash.rerank_head.weight"):
        return ["lm_head.weight", "model.language_model.embed_tokens.weight"]
    if pattern in CKPT_MAP_DFLASH:
        return list(CKPT_MAP_DFLASH[pattern])
    m = re.fullmatch(r"dflash\.blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_DFLASH_BLK:
        return list(CKPT_MAP_DFLASH_BLK[m.group(1)])

    if layout == "gemma4":
        if pattern in CKPT_MAP_G4_MTP:
            return list(CKPT_MAP_G4_MTP[pattern])
        m = re.fullmatch(r"mtp\.blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
        if m and m.group(2) in CKPT_MAP_G4_MTP_BLK:
            sel, stem = m.group(1), m.group(2)
            if sel == "*":
                return list(CKPT_MAP_G4_MTP_BLK[stem])
            return [g.replace(_G4_MTP_PRE, "draft.model.layers.%s." % sel)
                    for g in CKPT_MAP_G4_MTP_BLK[stem]]
        if pattern in CKPT_MAP_G4_VIS:
            return list(CKPT_MAP_G4_VIS[pattern])
        m = re.fullmatch(r"v\.blk\.\*\.([a-z_0-9.]+)", pattern)
        if m and m.group(1) in CKPT_MAP_G4_VIS_BLK:
            return list(CKPT_MAP_G4_VIS_BLK[m.group(1)])
        if pattern in CKPT_MAP_GEMMA4:
            return list(CKPT_MAP_GEMMA4[pattern])
        m = re.fullmatch(r"blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
        if m:
            sel, stem = m.group(1), m.group(2)
            if stem in CKPT_MAP_GEMMA4:
                if sel == "*":
                    return list(CKPT_MAP_GEMMA4[stem])
                return [g.replace(PRE + ".*.", "%s.%s." % (PRE, sel))
                        for g in CKPT_MAP_GEMMA4[stem]]
            if stem.endswith(".weight") and stem[:-7] in KTQ_STEMS_GEMMA4:
                projs = KTQ_STEMS_GEMMA4[stem[:-7]]
                if sel == "*":
                    return [PRE + ".*." + p + ".weight" for p in projs]
                return ["%s.%s.%s.weight" % (PRE, sel, p) for p in projs]
        sys.exit("the pattern %r is not one the Gemma 4 mapping knows (rtn / cast read the checkpoint)" % pattern)

    if layout == "ministral3":
        if pattern in CKPT_MAP_PIXTRAL:
            return list(CKPT_MAP_PIXTRAL[pattern])
        m = re.fullmatch(r"v\.blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
        if m and m.group(2) in CKPT_MAP_PIXTRAL_BLK:
            sel, stem = m.group(1), m.group(2)
            if sel == "*":
                return list(CKPT_MAP_PIXTRAL_BLK[stem])
            return [g.replace(_PIXTRAL_BLK_PRE, "vision_tower.transformer.layers.%s." % sel)
                    for g in CKPT_MAP_PIXTRAL_BLK[stem]]
        if pattern in CKPT_MAP_MINISTRAL3:
            return list(CKPT_MAP_MINISTRAL3[pattern])
        m = re.fullmatch(r"blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
        if m:
            sel, stem = m.group(1), m.group(2)
            if stem in CKPT_MAP_MINISTRAL3:
                if sel == "*":
                    return list(CKPT_MAP_MINISTRAL3[stem])
                return [g.replace(".*.", ".%s." % sel) for g in CKPT_MAP_MINISTRAL3[stem]]
            if stem.endswith(".weight") and stem[:-7] in KTQ_STEMS_MINISTRAL3:
                projs = KTQ_STEMS_MINISTRAL3[stem[:-7]]
                if sel == "*":
                    return [pr + ".*." + p + ".weight" for pr in MINISTRAL3_PRES for p in projs]
                return ["%s.%s.%s.weight" % (pr, sel, p) for pr in MINISTRAL3_PRES for p in projs]
        sys.exit("the pattern %r is not one the Ministral-3 mapping knows (rtn / cast read the checkpoint)" % pattern)

    if layout == "museglimmer":
        if pattern in CKPT_MAP_MUSE_VIS:
            return list(CKPT_MAP_MUSE_VIS[pattern])
        m = re.fullmatch(r"v\.blk\.\*\.([a-z_0-9.]+)", pattern)
        if m and m.group(1) in CKPT_MAP_MUSE_VIS_BLK:
            return list(CKPT_MAP_MUSE_VIS_BLK[m.group(1)])
        if pattern in CKPT_MAP_MUSEGLIMMER:
            return list(CKPT_MAP_MUSEGLIMMER[pattern])
        m = re.fullmatch(r"blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
        if m:
            sel, stem = m.group(1), m.group(2)
            if stem in CKPT_MAP_MUSEGLIMMER:
                if sel == "*":
                    return list(CKPT_MAP_MUSEGLIMMER[stem])
                return [g.replace(PRE + ".*.", "%s.%s." % (PRE, sel))
                        for g in CKPT_MAP_MUSEGLIMMER[stem]]
            if stem.endswith(".weight") and stem[:-7] in KTQ_STEMS_MUSEGLIMMER:
                projs = KTQ_STEMS_MUSEGLIMMER[stem[:-7]]
                if sel == "*":
                    return [PRE + ".*." + p + ".weight" for p in projs]
                return ["%s.%s.%s.weight" % (PRE, sel, p) for p in projs]
        sys.exit("the pattern %r is not one the Muse Glimmer mapping knows (rtn / cast read the checkpoint)" % pattern)

    if layout == "nemotronh":
        if pattern in CKPT_MAP_RADIO:
            return list(CKPT_MAP_RADIO[pattern])
        m = re.fullmatch(r"v\.blk\.\*\.([a-z_0-9.]+)", pattern)
        if m and m.group(1) in CKPT_MAP_RADIO_BLK:
            return list(CKPT_MAP_RADIO_BLK[m.group(1)])
        if pattern in CKPT_MAP_NEMOTRONH:
            return list(CKPT_MAP_NEMOTRONH[pattern])
        m = re.fullmatch(r"blk\.\*\.([a-z_0-9.]+)", pattern)
        if m and m.group(1) in CKPT_MAP_NEMOTRONH:
            return list(CKPT_MAP_NEMOTRONH[m.group(1)])
        sys.exit("the pattern %r is not one the Nemotron-H mapping knows (rtn / cast read the checkpoint)" % pattern)

    if pattern in CKPT_MAP_VIT:
        return list(CKPT_MAP_VIT[pattern])
    m = re.fullmatch(r"v\.blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_VIT_BLK:
        return list(CKPT_MAP_VIT_BLK[m.group(1)])
    m = re.fullmatch(r"v\.ds\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_VIT_DS:
        return list(CKPT_MAP_VIT_DS[m.group(1)])

    if layout == "hy4":
        if pattern in CKPT_MAP_HY4_DFLY:
            return list(CKPT_MAP_HY4_DFLY[pattern])
        m = re.fullmatch(r"dfly\.blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
        if m and m.group(2) in CKPT_MAP_HY4_DFLY_BLK:
            sel, stem = m.group(1), m.group(2)
            if sel == "*":
                return list(CKPT_MAP_HY4_DFLY_BLK[stem])
            return [g.replace(HY4_DFLY_PRE + ".*.", "%s.%s." % (HY4_DFLY_PRE, sel))
                    for g in CKPT_MAP_HY4_DFLY_BLK[stem]]
        if pattern in CKPT_MAP_HY4:
            return list(CKPT_MAP_HY4[pattern])
        m = re.fullmatch(r"blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
        if m:
            sel, stem = m.group(1), m.group(2)
            if stem in CKPT_MAP_HY4:
                if sel == "*":
                    return list(CKPT_MAP_HY4[stem])
                return [g.replace(HY4_PRE + ".*.", "%s.%s." % (HY4_PRE, sel))
                        for g in CKPT_MAP_HY4[stem]]
            if stem.endswith(".weight") and stem[:-7] in CKPT_STEMS_HY4:
                projs = CKPT_STEMS_HY4[stem[:-7]]
                if sel == "*":
                    return [HY4_PRE + ".*." + p + ".weight" for p in projs]
                return ["%s.%s.%s.weight" % (HY4_PRE, sel, p) for p in projs]
        sys.exit("the pattern %r is not one the Hy4 mapping knows (rtn / cast / gptq read the checkpoint)" % pattern)

    if layout == "ricursive":
        if pattern in CKPT_MAP_RICURSIVE:
            return list(CKPT_MAP_RICURSIVE[pattern])
        m = re.fullmatch(r"blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
        if m:
            sel, stem = m.group(1), m.group(2)
            if stem in CKPT_MAP_RICURSIVE:
                if sel == "*":
                    return list(CKPT_MAP_RICURSIVE[stem])
                return [g.replace(RICURSIVE_PRE + ".*.", "%s.%s." % (RICURSIVE_PRE, sel))
                        for g in CKPT_MAP_RICURSIVE[stem]]
            if stem.endswith(".weight") and stem[:-7] in KTQ_STEMS_RICURSIVE:
                projs = KTQ_STEMS_RICURSIVE[stem[:-7]]
                if sel == "*":
                    return [RICURSIVE_PRE + ".*." + p + ".weight" for p in projs]
                return ["%s.%s.%s.weight" % (RICURSIVE_PRE, sel, p) for p in projs]
        sys.exit("the pattern %r is not one the Ricursive mapping knows (rtn / cast read the checkpoint)" % pattern)
    if layout == "ling":
        if mtp_layer is not None:
            ling_mtp = {
                "mtp.enorm.weight": ["%s.%d.enorm.weight" % (LING_PRE, mtp_layer)],
                "mtp.hnorm.weight": ["%s.%d.hnorm.weight" % (LING_PRE, mtp_layer)],
                "mtp.output_norm.weight": ["%s.%d.final_layernorm.weight" % (LING_PRE, mtp_layer)],
            }
            if pattern in ling_mtp:
                return ling_mtp[pattern]
        elif pattern in ("mtp.enorm.weight", "mtp.hnorm.weight", "mtp.output_norm.weight"):
            return []
        if pattern in CKPT_MAP_LING:
            return list(CKPT_MAP_LING[pattern])
        m = re.fullmatch(r"blk\.\*\.([a-z_0-9.]+)", pattern)
        if m and m.group(1) in CKPT_MAP_LING:
            return list(CKPT_MAP_LING[m.group(1)])
        sys.exit("the pattern %r is not one the Ling mapping knows (rtn / cast read the checkpoint)" % pattern)

    if layout == "deepseek41":
        if pattern in CKPT_MAP_DEEPSEEK41:
            return list(CKPT_MAP_DEEPSEEK41[pattern])
        m = re.fullmatch(r"v\.blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
        if m and m.group(2) in CKPT_MAP_DEEPSEEK41_VIS_BLK:
            sel, stem = m.group(1), m.group(2)
            if sel == "*":
                return list(CKPT_MAP_DEEPSEEK41_VIS_BLK[stem])
            return [
                g.replace("vision.blocks.*.", "vision.blocks.%s." % sel)
                 .replace("v.blk.*.", "v.blk.%s." % sel)
                for g in CKPT_MAP_DEEPSEEK41_VIS_BLK[stem]
            ]
        m = re.fullmatch(r"blk\.(\*|\d+)\.([a-z_0-9.*]+)", pattern)
        if m and m.group(2) in CKPT_MAP_DEEPSEEK41_BLK:
            sel, stem = m.group(1), m.group(2)
            if sel == "*":
                return list(CKPT_MAP_DEEPSEEK41_BLK[stem])
            out = []
            if mtp_layer is not None and int(sel) >= mtp_layer:
                st = int(sel) - mtp_layer
                for g in CKPT_MAP_DEEPSEEK41_BLK[stem]:
                    if g.startswith("mtp.*."):
                        out.append(g.replace("mtp.*.", "mtp.%d." % st, 1))
                    elif g.startswith("blk.*."):
                        out.append(g.replace("blk.*.", "blk.%s." % sel, 1))
            else:
                for g in CKPT_MAP_DEEPSEEK41_BLK[stem]:
                    if g.startswith("layers.*."):
                        out.append(g.replace("layers.*.", "layers.%s." % sel, 1))
                    elif g.startswith("blk.*."):
                        out.append(g.replace("blk.*.", "blk.%s." % sel, 1))
            return out
        sys.exit("the pattern %r is not one the DeepSeek-V4.1 mapping knows (rtn / cast read the checkpoint)" % pattern)

    def both(stem):
        globs = list(CKPT_MAP[stem])
        if stem in CKPT_MAP_MTP:
            globs += CKPT_MAP_MTP[stem]
        return globs

    if pattern in CKPT_MAP:
        return both(pattern)
    if pattern in CKPT_MAP_MTP:
        return list(CKPT_MAP_MTP[pattern])
    if pattern in MTP_MLP_PROJS:
        return [p + ".weight" for p in MTP_MLP_PROJS[pattern]]
    m = re.fullmatch(r"blk\.(\*|\d+)\.ffn_(gate_up|down)_exps\.\*\.weight", pattern)
    if m:
        sel, proj_kind = m.group(1), m.group(2)
        if proj_kind == "gate_up":
            tails = ["mlp.experts.gate_up_proj", "mlp.experts.*.gate_proj.weight", "mlp.experts.*.up_proj.weight"]
        else:
            tails = ["mlp.experts.down_proj", "mlp.experts.*.down_proj.weight"]
        if sel == "*":
            return [PRE + ".*." + t for t in tails] + ["mtp.layers.0." + t for t in tails]
        if mtp_layer is not None and int(sel) == mtp_layer:
            return ["mtp.layers.0." + t for t in tails]
        return ["%s.%s.%s" % (PRE, sel, t) for t in tails]
    m = re.fullmatch(r"blk\.(\*|\d+)\.([a-z_0-9.]+)", pattern)
    if m:
        sel, stem = m.group(1), m.group(2)
        if stem in CKPT_MAP:
            if sel == "*":
                return both(stem)
            if mtp_layer is not None and int(sel) == mtp_layer:
                return list(CKPT_MAP_MTP.get(stem, []))
            return [g.replace(PRE + ".*.", "%s.%s." % (PRE, sel)) for g in CKPT_MAP[stem]]
        if stem.endswith(".weight") and stem[:-7] in KTQ_STEMS:
            projs = KTQ_STEMS[stem[:-7]]
            if sel == "*":
                globs = [PRE + ".*." + p + ".weight" for p in projs]
                if stem[:-7] in KTQ_STEMS_MTP:
                    globs += ["mtp.layers.0." + p + ".weight" for p in projs]
                return globs
            if mtp_layer is not None and int(sel) == mtp_layer:
                return ["mtp.layers.0." + p + ".weight" for p in projs]
            return ["%s.%s.%s.weight" % (PRE, sel, p) for p in projs]
    sys.exit("the pattern %r is not one the mapping knows (rtn / cast read the checkpoint)" % pattern)


VALID_ARCHES = ("auto", "qwen35", "ling", "nemotronh", "nemochonk", "mistrallarge5", "ricursive", "gemma4", "hy4", "museglimmer", "mistral3", "ministral3", "deepseek41", "qwen4", "qwen4moe", "qwen4exp")
KTQI_QUANTIZERS = ("ktqi", "exl3i")  # exl3i is legacy dual-compat alias until r0.9.0 (#71)
KNOWN_QUANTIZERS = ("ktqi", "exl3i", "ktq_hpack", "ktq_eblock", "heph", "rtn", "cast", "gptq", "awq", "copy")
VALID_KTQI_OPTS = {"src", "codebook", "rate", "rows", "strict_stamp"}
VALID_KTQI_CODEBOOKS = ("mad", "cub")
VALID_KTQ_HPACK_OPTS = {"payload", "scale", "group", "ratio"}
VALID_KTQ_HPACK_PAYLOADS = ("i8", "fp8_e4m3", "fp8", "bf16")
VALID_KTQ_HPACK_SCALES = ("bf16", "f32")
# Exact canonical spellings accepted by ktqi_rate_parse() in ktqi_decode.h:
# m even in [2, 128], formatted with "%g" (0.125 .. 8 in 1/8 steps; "4" ok, "4.0" refused).
VALID_KTQI_RATES = frozenset("%g" % (m / 16.0) for m in range(2, 129, 2))
VALID_CUB_RATES = frozenset("%g" % (m / 16.0) for m in range(72, 129, 2))
ACT_KEY_PREFIX = "ktq.act."
ACT_LEGACY_KEY_PREFIX = "exl3.act."
LAYOUT_KTQ_STEMS = {
    "qwen35":      KTQ_STEMS,
    "gemma4":      KTQ_STEMS_GEMMA4,
    "museglimmer": KTQ_STEMS_MUSEGLIMMER,
    "ministral3":  KTQ_STEMS_MINISTRAL3,
    "ling":        KTQ_STEMS_LING,
    "nemotronh":   KTQ_STEMS_NEMOTRONH,
    "nemochonk":   KTQ_STEMS_NEMOCHONK,
    "ricursive":   KTQ_STEMS_RICURSIVE,
    "hy4":         KTQ_STEMS_HY4,
    "deepseek41":  KTQ_STEMS_DEEPSEEK41,
}
SHARED_ACT_GROUPS = {
    "museglimmer": (
        ("attn", ("attn_q", "attn_gate", "attn_k", "attn_v")),
    ),
    "gemma4": (
        ("attn", ("attn_q", "attn_k", "attn_v")),
    ),
    "ministral3": (
        ("attn_qkv", ("attn_q", "attn_k", "attn_v")),
    ),
    "ricursive": (
        ("attn", ("attn_q", "attn_k", "attn_v", "attn_gate")),
    ),
    "qwen35": (
        ("attn", ("attn_qg", "attn_k", "attn_v")),
        ("ssm", ("ssm_qkv", "ssm_z")),
    ),
}


def parse_ktq_act_mode(val):
    """Validate an activation mode spelling against ktq_act_parse() in common/ktqimport/include/ktq_act.h."""
    if not isinstance(val, str):
        return None
    if val in ("f16", "a8t", "fp8t", "i8t"):
        return val
    for prefix in ("a8g", "fp8g", "i8g"):
        plen = len(prefix)
        if val.startswith(prefix) and len(val) > plen and "1" <= val[plen] <= "9" and val[plen:].isdigit():
            grp = int(val[plen:])
            if 128 <= grp <= (1 << 20) and grp % 128 == 0:
                return val
    return None


def resolve_ktq_act(weight_name, act_map):
    """Resolve effective activation mode matching ktq_act_of() precedence in ktq_dense_op.h."""
    for key in (
        ACT_KEY_PREFIX + weight_name,
        ACT_LEGACY_KEY_PREFIX + weight_name,
        ACT_KEY_PREFIX + "*",
        ACT_LEGACY_KEY_PREFIX + "*",
    ):
        if key in act_map:
            return act_map[key]
    return "f16"


def validate_act_overrides(act_sets, layout="auto", level_names=None):
    """Validate --act-set ktq.act.<name>=<mode> overrides for syntax, stems, and shared-input groups."""
    if not act_sets:
        return None
    eff_layout = (
        "qwen35" if layout in ("qwen4", "qwen4moe", "qwen4exp")
        else "ministral3" if layout == "mistral3"
        else "nemochonk" if layout == "mistrallarge5"
        else layout
    )
    act_map = {}
    override_layers = set()
    stems_for_layout = LAYOUT_KTQ_STEMS.get(eff_layout)

    for raw in act_sets:
        if "=" not in raw:
            sys.exit("invalid --act-set %r (expected ktq.act.<weight>=<mode>)" % raw)
        key, val = raw.split("=", 1)
        if key.startswith(ACT_KEY_PREFIX):
            target = key[len(ACT_KEY_PREFIX):]
        elif key.startswith(ACT_LEGACY_KEY_PREFIX):
            target = key[len(ACT_LEGACY_KEY_PREFIX):]
        else:
            sys.exit(
                "invalid --act-set key %r (expected prefix %r or %r)"
                % (key, ACT_KEY_PREFIX, ACT_LEGACY_KEY_PREFIX)
            )
        if not target:
            sys.exit("invalid --act-set key %r (empty tensor name)" % key)
        if target != "*" and "*" in target:
            sys.exit(
                "invalid --act-set key %r (ktq_act_of() matches exact tensor names or literal 'ktq.act.*' only)"
                % key
            )
        if parse_ktq_act_mode(val) is None:
            sys.exit(
                "invalid activation mode %r for %r (expected f16, a8t, a8g<N>, fp8t, fp8g<N>, i8t, or i8g<N> with N multiple of 128)"
                % (val, key)
            )
        m_df = re.fullmatch(r"dfly\.blk\.(\d+)\.([a-z_0-9]+)\.weight", target)
        if m_df and eff_layout == "hy4":
            if m_df.group(2) not in KTQ_STEMS_HY4_DFLY_BLK:
                sys.exit(
                    "invalid --act-set key %r: unknown hy4 dfly KTQ stem %r"
                    % (key, m_df.group(2))
                )
        m = re.fullmatch(r"(?:mtp\.)?blk\.(\d+)\.([a-z_0-9]+)\.weight", target)
        if m:
            if not target.startswith("mtp."):
                override_layers.add(int(m.group(1)))
            stem = m.group(2)
            if stems_for_layout is not None and stem not in stems_for_layout:
                sys.exit(
                    "invalid --act-set key %r: unknown %s KTQ stem %r"
                    % (key, eff_layout, stem)
                )
        act_map[key] = val

    # Collect layer indices from level_names as well as explicit overrides so wildcard + override
    # conflicts on shared-input groups (ktq_act_same in ktq_dense_op.h) are always caught.
    layer_ids = set(override_layers)
    if level_names:
        for n in level_names:
            lm = re.search(r"\.layers\.(\d+)\.", n)
            if lm:
                layer_ids.add(int(lm.group(1)))

    for grp_name, members in SHARED_ACT_GROUPS.get(eff_layout, ()):
        for li in sorted(layer_ids):
            modes = {
                stem: resolve_ktq_act("blk.%d.%s.weight" % (li, stem), act_map)
                for stem in members
            }
            if len(set(modes.values())) > 1:
                detail = ", ".join("%s=%s" % (s, modes[s]) for s in members)
                sys.exit(
                    "shared-input activation mismatch on blk.%d %s (%s): "
                    "ktq_act_same() requires one activation mode per shared-input group"
                    % (li, grp_name, detail)
                )

    wildcard = resolve_ktq_act("__wildcard_probe__", act_map)
    f16_overrides = sorted(
        k[len(ACT_KEY_PREFIX):] if k.startswith(ACT_KEY_PREFIX) else k[len(ACT_LEGACY_KEY_PREFIX):]
        for k, v in act_map.items()
        if not k.endswith(".*") and v == "f16"
    )
    a8_overrides = sorted(
        k[len(ACT_KEY_PREFIX):] if k.startswith(ACT_KEY_PREFIX) else k[len(ACT_LEGACY_KEY_PREFIX):]
        for k, v in act_map.items()
        if not k.endswith(".*") and v != "f16"
    )
    return {
        "total_keys": len(act_map),
        "wildcard": wildcard,
        "f16_overrides": f16_overrides,
        "a8_overrides": a8_overrides,
    }


def validate_ktqi_opts(recipe, no, opts):
    if not opts.get("src"):
        sys.exit("%s:%d: a ktqi rule needs src=" % (recipe, no))
    cb = opts.get("codebook")
    if cb not in VALID_KTQI_CODEBOOKS:
        sys.exit("%s:%d: a ktqi rule needs codebook=mad or codebook=cub" % (recipe, no))
    unknown = set(opts) - VALID_KTQI_OPTS
    if unknown:
        sys.exit("%s:%d: unknown ktqi option(s): %s" % (recipe, no, ", ".join(sorted(unknown))))
    if "rate" in opts:
        raw_rate = opts["rate"]
        if raw_rate not in VALID_KTQI_RATES:
            sys.exit(
                "%s:%d: invalid ktqi rate=%r (expected canonical 1/8-step value in 0.125..8, e.g. 0.5, 4, 4.25)"
                % (recipe, no, raw_rate)
            )
        if cb == "cub" and raw_rate not in VALID_CUB_RATES:
            sys.exit(
                "%s:%d: invalid cub rate=%r (codebook=cub supports 4.5..8 in 1/8 steps)"
                % (recipe, no, raw_rate)
            )
    if "rows" in opts and opts["rows"] not in ("natural", "r16"):
        sys.exit("%s:%d: invalid ktqi rows=%r (expected natural or r16)" % (recipe, no, opts["rows"]))
    if "strict_stamp" in opts and opts["strict_stamp"] not in ("0", "1"):
        sys.exit("%s:%d: invalid ktqi strict_stamp=%r (expected 0 or 1)" % (recipe, no, opts["strict_stamp"]))


def validate_ktq_hpack_opts(recipe, no, opts):
    unknown = set(opts) - VALID_KTQ_HPACK_OPTS
    if unknown:
        sys.exit("%s:%d: unknown ktq_hpack option(s): %s" % (recipe, no, ", ".join(sorted(unknown))))
    payload = opts.get("payload", "i8")
    if payload not in VALID_KTQ_HPACK_PAYLOADS:
        sys.exit(
            "%s:%d: invalid ktq_hpack payload=%r (expected i8, fp8_e4m3, fp8, or bf16)"
            % (recipe, no, payload)
        )
    scale = opts.get("scale", "bf16")
    if scale not in VALID_KTQ_HPACK_SCALES:
        sys.exit("%s:%d: invalid ktq_hpack scale=%r (expected bf16 or f32)" % (recipe, no, scale))
    if "group" in opts:
        try:
            grp = int(opts["group"])
        except ValueError:
            sys.exit("%s:%d: invalid ktq_hpack group=%r (expected integer)" % (recipe, no, opts["group"]))
        if payload == "bf16" and grp != 0:
            sys.exit("%s:%d: ktq_hpack group= must be 0 for payload=bf16" % (recipe, no))
        if grp < -1 or (grp == -1 and payload not in ("fp8_e4m3", "fp8")):
            sys.exit("%s:%d: ktq_hpack group=%d is unsupported for payload=%r" % (recipe, no, grp, payload))
    if "ratio" in opts:
        try:
            ratio = float(opts["ratio"])
        except ValueError:
            sys.exit("%s:%d: invalid ktq_hpack ratio=%r (expected float)" % (recipe, no, opts["ratio"]))
        if ratio != 0.0 and not (0.0 < ratio <= 1.0):
            sys.exit("%s:%d: invalid ktq_hpack ratio=%r (expected 0 or in (0, 1])" % (recipe, no, opts["ratio"]))


def validate_ktq_eblock_opts(recipe, no, opts):
    unknown = set(opts) - {"exc"}
    if unknown:
        sys.exit("%s:%d: unknown ktq_eblock option(s): %s" % (recipe, no, ", ".join(sorted(unknown))))
    try:
        ok = 0.0 <= float(opts.get("exc", 0)) <= 1.0
    except ValueError:
        ok = False
    if not ok:
        sys.exit("%s:%d: invalid ktq_eblock exc=%r (expected a fraction in [0, 1])" % (recipe, no, opts["exc"]))


def validate_heph_opts(recipe, no, opts):
    if set(opts) != {"src"} or not opts["src"]:
        sys.exit("%s:%d: a heph rule takes src=DIR and nothing else" % (recipe, no))


def validate_recipe_file(path):
    """Parse and statically validate syntax, quantizers, and ktqi/ktq_hpack/ktq_eblock/heph options in a recipe file."""
    rules = parse_recipe(path)
    for no, _pattern, quant, opts in rules:
        if quant not in KNOWN_QUANTIZERS:
            sys.exit("%s:%d: unknown quantizer %r" % (path, no, quant))
        if quant in KTQI_QUANTIZERS:
            validate_ktqi_opts(path, no, opts)
        elif quant == "ktq_hpack":
            validate_ktq_hpack_opts(path, no, opts)
        elif quant == "ktq_eblock":
            validate_ktq_eblock_opts(path, no, opts)
        elif quant == "heph":
            validate_heph_opts(path, no, opts)
    return rules


def parse_cli(argv):
    recipe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "ktquant",
                          "recipes", "ornith-15-35b-a3b-ktq-k4.recipe")
    arch = "auto"
    strict = False
    as_json = False
    validate_only = False
    act_sets = []
    pos = []
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg == "--recipe":
            if i + 1 >= len(argv):
                sys.exit("--recipe needs a path")
            recipe = argv[i + 1]
            i += 2
        elif arg.startswith("--recipe="):
            recipe = arg.split("=", 1)[1]
            i += 1
        elif arg == "--arch":
            if i + 1 >= len(argv):
                sys.exit("--arch needs %s" % ", ".join(VALID_ARCHES))
            arch = argv[i + 1]
            i += 2
        elif arg.startswith("--arch="):
            arch = arg.split("=", 1)[1]
            i += 1
        elif arg == "--act-set":
            if i + 1 >= len(argv):
                sys.exit("--act-set needs KEY=VALUE")
            act_sets.append(argv[i + 1])
            i += 2
        elif arg.startswith("--act-set="):
            act_sets.append(arg.split("=", 1)[1])
            i += 1
        elif arg == "--strict":
            strict = True
            i += 1
        elif arg == "--json":
            as_json = True
            i += 1
        elif arg == "--validate-only":
            validate_only = True
            i += 1
        elif arg in ("-h", "--help"):
            sys.exit("usage: ktq_recipe_check.py [--recipe <recipe>] "
                     "[--arch %s] [--act-set ktq.act.<name>=<mode>] [--strict] [--json] "
                     "<level directory> <checkpoint directory>\n"
                     "       ktq_recipe_check.py --validate-only [--arch %s] "
                     "[--act-set ktq.act.<name>=<mode>] [--json] <recipe>..."
                     % ("|".join(VALID_ARCHES), "|".join(VALID_ARCHES)))
        elif arg.startswith("-"):
            sys.exit("unknown option: %s" % arg)
        else:
            pos.append(arg)
            i += 1
    if arch not in VALID_ARCHES:
        sys.exit("invalid --arch %r (expected %s)" % (arch, ", ".join(VALID_ARCHES)))
    if validate_only:
        if not pos:
            sys.exit("--validate-only requires at least one recipe path")
        return {
            "validate_only": True,
            "recipes": pos,
            "as_json": as_json,
            "strict": strict,
            "recipe": recipe,
            "arch": arch,
            "act_sets": act_sets,
            "level": None,
            "ckpt": None,
        }
    if len(pos) != 2:
        sys.exit("usage: ktq_recipe_check.py [--recipe <recipe>] "
                 "[--arch %s] [--act-set ktq.act.<name>=<mode>] [--strict] [--json] "
                 "<level directory> <checkpoint directory>" % "|".join(VALID_ARCHES))
    return {
        "validate_only": False,
        "recipes": [],
        "as_json": as_json,
        "strict": strict,
        "recipe": recipe,
        "arch": arch,
        "act_sets": act_sets,
        "level": pos[0],
        "ckpt": pos[1],
    }


def parse_args(argv):
    cfg = parse_cli(argv)
    return cfg["recipe"], cfg["arch"], cfg["level"], cfg["ckpt"]


def main(argv):
    cfg = parse_cli(argv)
    if cfg["validate_only"]:
        act_summary = validate_act_overrides(cfg["act_sets"], layout=cfg["arch"])
        results = []
        for path in cfg["recipes"]:
            rules = validate_recipe_file(path)
            ktq_rules = sum(1 for _, _, q, _ in rules if q in KTQI_QUANTIZERS)
            results.append({"recipe": path, "rules": len(rules), "ktqi_rules": ktq_rules, "ok": True})
            if not cfg["as_json"]:
                print("RECIPE OK: %s (%d rules, %d ktqi)" % (path, len(rules), ktq_rules))
        if cfg["as_json"]:
            out = {"ok": True, "recipes": results}
            if act_summary is not None:
                out["act_overrides"] = act_summary
            print(json.dumps(out, indent=2))
        elif act_summary is not None:
            print("ACT OK: %d key(s), wildcard=%s, f16_overrides=%d, a8_overrides=%d" % (
                act_summary["total_keys"], act_summary["wildcard"],
                len(act_summary["f16_overrides"]), len(act_summary["a8_overrides"]),
            ))
        return 0

    recipe, arch, level, ckpt = cfg["recipe"], cfg["arch"], cfg["level"], cfg["ckpt"]
    strict, as_json = cfg["strict"], cfg["as_json"]
    level_names = read_names(level, "the level")
    ckpt_names = read_names(ckpt, "the checkpoint")
    layout, mtp_layer = detect_layout(level_names, ckpt_names, arch=arch)
    act_summary = validate_act_overrides(cfg["act_sets"], layout=layout, level_names=level_names)
    rules = parse_recipe(recipe)
    taken_level, taken_ckpt = {}, {}
    rule_results = []
    skipped_rules = []
    if not as_json:
        print("recipe:     %s" % recipe)
        print("layout:     %s%s" % (layout,
                                     " (mtp layer %d)" % mtp_layer if layout == "ling" and mtp_layer is not None else ""))
        print("level:      %s (%d tensors)" % (level, len(level_names)))
        print("checkpoint: %s (%d tensors)" % (ckpt, len(ckpt_names)))
    for no, pattern, quant, opts in rules:
        if quant in KTQI_QUANTIZERS:
            validate_ktqi_opts(recipe, no, opts)
            globs, names, taken, which = ktq_globs(pattern, layout, mtp_layer), level_names, taken_level, "level"
        elif quant in ("rtn", "cast", "ktq_hpack", "ktq_eblock") or (quant == "gptq" and layout == "hy4"):
            if quant == "ktq_hpack":
                validate_ktq_hpack_opts(recipe, no, opts)
            elif quant == "ktq_eblock":
                validate_ktq_eblock_opts(recipe, no, opts)
            globs, names, taken, which = ckpt_globs(pattern, layout, mtp_layer), ckpt_names, taken_ckpt, "checkpoint"
        else:
            skipped_rules.append({"line": no, "pattern": pattern, "quant": quant})
            if not as_json:
                print("%s:%d: SKIP %s: quantiser %s is not mapped here" % (recipe, no, pattern, quant))
            continue
        count = 0
        # In Ling mode, KDA layers store attention.g_proj as a KTQ level tensor (blk.*.attn_gate)
        # while MLA layers keep BF16 attention.g_proj (blk.*.attn_head_gate); exclude KDA layers
        # from the BF16 attn_head_gate checkpoint match so they are not double-counted.
        skip_head_gate = set()
        if layout == "ling" and quant in ("rtn", "cast") and pattern.endswith("attn_head_gate.weight"):
            for ln in level_names:
                if ln.endswith(".attention.g_proj.trellis"):
                    skip_head_gate.add(ln[:-len(".trellis")] + ".weight")
                elif ln.endswith(".attention.qkvfg_proj.trellis"):
                    skip_head_gate.add(
                        ln[:-len("attention.qkvfg_proj.trellis")] + "attention.g_proj.weight"
                    )
        for g in globs:
            # Each * in a tensor glob stands for one dotted segment (layer or expert index),
            # never crossing '.' (so layers.*.norm.weight does not match layers.*.mixer.norm.weight).
            rx = re.compile("^" + r"[^.]+".join(re.escape(part) for part in g.split("*")) + "$")
            for n in names:
                if n not in taken and n not in skip_head_gate and rx.match(n):
                    taken[n] = no
                    count += 1
        rule_results.append({
            "line": no,
            "pattern": pattern,
            "quant": quant,
            "source": which,
            "matched": count,
        })
        if not as_json:
            print("%d: %-33s %-6s -> %3d tensor(s) from the %s" % (no, pattern, quant, count, which))
    untaken_level = [n for n in level_names if n not in taken_level]
    untaken_ckpt = [n for n in ckpt_names if n not in taken_ckpt]
    ok = (len(untaken_level) == 0 and len(untaken_ckpt) == 0 and len(skipped_rules) == 0)
    if as_json:
        out = {
            "recipe": recipe,
            "layout": layout,
            "mtp_layer": mtp_layer,
            "level_total": len(level_names),
            "ckpt_total": len(ckpt_names),
            "rules": rule_results,
            "skipped_rules": skipped_rules,
            "untaken_level": untaken_level,
            "untaken_ckpt": untaken_ckpt,
            "ok": ok,
        }
        if act_summary is not None:
            out["act_overrides"] = act_summary
        print(json.dumps(out, indent=2))
    else:
        if act_summary is not None:
            print("\nact overrides: %d key(s), wildcard=%s, f16_overrides=%d, a8_overrides=%d" % (
                act_summary["total_keys"], act_summary["wildcard"],
                len(act_summary["f16_overrides"]), len(act_summary["a8_overrides"]),
            ))
        for label, rest_n in (("the level", untaken_level),
                              ("the checkpoint", untaken_ckpt)):
            print("\nnothing takes %d of %s's tensors:" % (len(rest_n), label))
            for n in rest_n:
                print("  %s" % n)
    if strict and not ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
