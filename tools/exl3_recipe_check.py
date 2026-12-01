#!/usr/bin/env python3
"""exl3_recipe_check.py -- check an exl3 recipe against a level directory and a checkpoint.

Reads the level's and the checkpoint's model.safetensors.index.json, expands each recipe rule to
the source tensor names the code reads, prints how many tensors each rule takes, and lists every
tensor nothing takes. CPU only, standard library only; run with `python3 -B -I`.

Supports both layouts:
- qwen35 (Ornith / Qwen3.5): model.language_model.layers.<L>, mtp.layers.0, draft.*, and
  model.visual.* (including deepstack_merger_list.*).
- ling (Ling-3.0 / LingSante): model.layers.<L>, model.word_embeddings.weight,
  model.layers.<n_layers>.* MTP weights, model.visual.*, and linear_proj.*.
"""
import fnmatch
import json
import os
import re
import sys

PRE = "model.language_model.layers"
LING_PRE = "model.layers"

# exl3i stems -> level projection names (plugin/exl3quant/exl3_quant.cpp).
EXL3_STEMS = {
    "attn_qg":     ["self_attn.q_proj"],
    "attn_k":      ["self_attn.k_proj"],
    "attn_v":      ["self_attn.v_proj"],
    "attn_output": ["self_attn.o_proj"],
    "ssm_qkv":     ["linear_attn.in_proj_qkv"],
    "ssm_z":       ["linear_attn.in_proj_z"],
    "ssm_out":     ["linear_attn.out_proj"],
    "ssm_ab":      ["linear_attn.in_proj_ab"],
}
EXL3_STEMS_MTP = ("attn_qg", "attn_k", "attn_v", "attn_output")

EXL3_STEMS_LING = {
    "attn_qkv":    ["attention.qkv_proj"],
    "attn_q":      ["attention.q_proj"],
    "attn_q_a":    ["attention.q_a_proj"],
    "attn_q_b":    ["attention.q_b_proj"],
    "attn_forget": ["attention.f_proj"],
    "attn_gate":   ["attention.g_proj"],
    "attn_output": ["attention.o_proj", "attention.dense"],
    "ffn_gate_up": ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_down":    ["mlp.down_proj"],
}

EXL3_EXPERTS = {
    "ffn_gate_up_exps": ["mlp.experts.*.gate_proj", "mlp.experts.*.up_proj"],
    "ffn_down_exps":    ["mlp.experts.*.down_proj"],
}

# rtn / cast mappings -> checkpoint tensor names (qwen35_exl3 and bailing_exl3).
CKPT_MAP = {
    "token_embd.weight":         ["model.language_model.embed_tokens.weight"],
    "output_norm.weight":        ["model.language_model.norm.weight"],
    "attn_norm.weight":          [PRE + ".*.input_layernorm.weight"],
    "ffn_norm.weight":           [PRE + ".*.post_attention_layernorm.weight"],
    "ssm_norm.weight":           [PRE + ".*.linear_attn.norm.weight"],
    "attn_q_norm.weight":        [PRE + ".*.self_attn.q_norm.weight"],
    "attn_k_norm.weight":        [PRE + ".*.self_attn.k_norm.weight"],
    "ssm_conv1d.weight":         [PRE + ".*.linear_attn.conv1d.weight"],
    "ssm_a_log":                 [PRE + ".*.linear_attn.A_log"],
    "ssm_dt.bias":               [PRE + ".*.linear_attn.dt_bias"],
    "ssm_a.weight":              [PRE + ".*.linear_attn.in_proj_a.weight"],
    "ssm_b.weight":              [PRE + ".*.linear_attn.in_proj_b.weight"],
    "ffn_gate_inp.weight":       [PRE + ".*.mlp.gate.weight"],
    "ffn_gate_up_shexp.weight":  [PRE + ".*.mlp.shared_expert.gate_proj.weight",
                                  PRE + ".*.mlp.shared_expert.up_proj.weight"],
    "ffn_down_shexp.weight":     [PRE + ".*.mlp.shared_expert.down_proj.weight"],
    "ffn_gate_shexp.weight":     [PRE + ".*.mlp.shared_expert_gate.weight"],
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
                                  LING_PRE + ".*.mlp.shared_experts.up_proj.weight"],
    "ffn_down_shexp.weight":     [LING_PRE + ".*.mlp.shared_experts.down_proj.weight"],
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
    "mtp.norm.weight":           ["mtp.norm.weight"],
    "mtp.pre_fc_norm_hidden.weight":    ["mtp.pre_fc_norm_hidden.weight"],
    "mtp.pre_fc_norm_embedding.weight": ["mtp.pre_fc_norm_embedding.weight"],
}

# DFlash / DFlash2 drafter weights (rad_block_dflash2.h, rad_block_dflash1_exl3.h).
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

ROLES = (".trellis", ".suh", ".svh")


def detect_layout(level_names, ckpt_names, arch="auto"):
    all_names = list(ckpt_names) + list(level_names)
    if arch == "ling":
        ling = True
    elif arch == "qwen35":
        ling = False
    else:
        has_lm_layers = any(n.startswith(PRE + ".") for n in all_names)
        has_ling_layers = any(n.startswith(LING_PRE + ".") for n in all_names)
        ling = has_ling_layers and not has_lm_layers
    mtp_layer = None
    if ling:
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
    return ling, mtp_layer


def read_names(directory, why):
    path = os.path.join(directory, "model.safetensors.index.json")
    try:
        with open(path, encoding="utf-8") as f:
            index = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit("cannot read %s (%s): %s" % (path, why, e))
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        sys.exit("%s: no weight_map (%s)" % (path, why))
    return sorted(index["weight_map"])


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


def exl3_globs(pattern, ling=False, mtp_layer=None):
    """Return the level tensor-name globs that an exl3i rule reads."""
    def roles(base):
        return [base + r for r in ROLES]

    pre = LING_PRE if ling else PRE
    stems = EXL3_STEMS_LING if ling else EXL3_STEMS
    m = re.fullmatch(r"blk\.\*\.ffn_(gate_up|down)_exps\.\*\.weight", pattern)
    if m:
        projs = EXL3_EXPERTS["ffn_%s_exps" % m.group(1)]
        globs = [g for p in projs for g in roles(pre + ".*." + p)]
        if not ling:
            globs += [g for p in projs for g in roles("mtp.layers.0." + p)]
        return globs
    m = re.fullmatch(r"blk\.\*\.([a-z_0-9]+)\.weight", pattern)
    if m and m.group(1) in stems:
        stem = m.group(1)
        globs = [g for p in stems[stem] for g in roles(pre + ".*." + p)]
        if not ling and stem in EXL3_STEMS_MTP:
            globs += [g for p in stems[stem] for g in roles("mtp.layers.0." + p)]
        return globs
    if pattern == "mtp.fc.weight" and not ling:
        return roles("mtp.fc")
    if pattern == "mtp.eh_proj.weight" and ling:
        return roles("%s.%d.eh_proj" % (LING_PRE, mtp_layer)) if mtp_layer is not None else []
    if pattern == "token_embd.weight":
        return roles("model.word_embeddings" if ling else "model.language_model.embed_tokens")
    if pattern == "output.weight":
        return roles("lm_head")
    sys.exit("the exl3i pattern %r is not one the mapping knows" % pattern)


def ckpt_globs(pattern, ling=False, mtp_layer=None):
    """Return the checkpoint tensor-name globs that a rtn / cast rule reads."""
    if pattern in CKPT_MAP_DFLASH:
        return list(CKPT_MAP_DFLASH[pattern])
    if pattern in CKPT_MAP_VIT:
        return list(CKPT_MAP_VIT[pattern])
    m = re.fullmatch(r"dflash\.blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_DFLASH_BLK:
        return list(CKPT_MAP_DFLASH_BLK[m.group(1)])
    m = re.fullmatch(r"v\.blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_VIT_BLK:
        return list(CKPT_MAP_VIT_BLK[m.group(1)])
    m = re.fullmatch(r"v\.ds\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_VIT_DS:
        return list(CKPT_MAP_VIT_DS[m.group(1)])

    if ling:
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

    def both(stem):
        globs = list(CKPT_MAP[stem])
        if stem in CKPT_MAP_MTP:
            globs += CKPT_MAP_MTP[stem]
        return globs

    if pattern in CKPT_MAP:
        return both(pattern)
    if pattern in CKPT_MAP_MTP:
        return list(CKPT_MAP_MTP[pattern])
    m = re.fullmatch(r"blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP:
        return both(m.group(1))
    sys.exit("the pattern %r is not one the mapping knows (rtn / cast read the checkpoint)" % pattern)


def parse_args(argv):
    recipe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugin", "exl3quant",
                          "recipes", "ornith-15-35b-a3b-exl3-k4.recipe")
    arch = "auto"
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
                sys.exit("--arch needs auto, qwen35, or ling")
            arch = argv[i + 1]
            i += 2
        elif arg.startswith("--arch="):
            arch = arg.split("=", 1)[1]
            i += 1
        elif arg in ("-h", "--help"):
            sys.exit("usage: exl3_recipe_check.py [--recipe <recipe>] [--arch auto|qwen35|ling] "
                     "<level directory> <checkpoint directory>")
        elif arg.startswith("-"):
            sys.exit("unknown option: %s" % arg)
        else:
            pos.append(arg)
            i += 1
    if arch not in ("auto", "qwen35", "ling"):
        sys.exit("invalid --arch %r (expected auto, qwen35, or ling)" % arch)
    if len(pos) != 2:
        sys.exit("usage: exl3_recipe_check.py [--recipe <recipe>] [--arch auto|qwen35|ling] "
                 "<level directory> <checkpoint directory>")
    return recipe, arch, pos[0], pos[1]


def main(argv):
    recipe, arch, level, ckpt = parse_args(argv)
    level_names = read_names(level, "the level")
    ckpt_names = read_names(ckpt, "the checkpoint")
    ling, mtp_layer = detect_layout(level_names, ckpt_names, arch=arch)
    rules = parse_recipe(recipe)
    taken_level, taken_ckpt = {}, {}
    print("recipe:     %s" % recipe)
    print("layout:     %s%s" % ("ling" if ling else "qwen35",
                                 " (mtp layer %d)" % mtp_layer if mtp_layer is not None else ""))
    print("level:      %s (%d tensors)" % (level, len(level_names)))
    print("checkpoint: %s (%d tensors)" % (ckpt, len(ckpt_names)))
    for no, pattern, quant, opts in rules:
        if quant == "exl3i":
            if "src" not in opts:
                sys.exit("%s:%d: an exl3i rule needs src=" % (recipe, no))
            globs, names, taken, which = exl3_globs(pattern, ling, mtp_layer), level_names, taken_level, "level"
        elif quant in ("rtn", "cast"):
            globs, names, taken, which = ckpt_globs(pattern, ling, mtp_layer), ckpt_names, taken_ckpt, "checkpoint"
        else:
            print("%s:%d: SKIP %s: quantiser %s is not mapped here" % (recipe, no, pattern, quant))
            continue
        count = 0
        # In Ling mode, KDA layers store attention.g_proj as an EXL3 level tensor (blk.*.attn_gate)
        # while MLA layers keep BF16 attention.g_proj (blk.*.attn_head_gate); exclude KDA layers
        # from the BF16 attn_head_gate checkpoint match so they are not double-counted.
        skip_head_gate = set()
        if ling and quant in ("rtn", "cast") and pattern.endswith("attn_head_gate.weight"):
            for ln in level_names:
                if ln.endswith(".attention.g_proj.trellis"):
                    skip_head_gate.add(ln[:-len(".trellis")] + ".weight")
        for g in globs:
            for n in names:
                if n not in taken and n not in skip_head_gate and fnmatch.fnmatchcase(n, g):
                    taken[n] = no
                    count += 1
        print("%d: %-33s %-6s -> %3d tensor(s) from the %s" % (no, pattern, quant, count, which))
    for label, names, taken in (("the level", level_names, taken_level),
                                ("the checkpoint", ckpt_names, taken_ckpt)):
        rest_n = [n for n in names if n not in taken]
        print("\nnothing takes %d of %s's tensors:" % (len(rest_n), label))
        for n in rest_n:
            print("  %s" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
