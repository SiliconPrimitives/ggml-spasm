#!/usr/bin/env python3
"""Calculate exact theoretical memory-bandwidth decode ceilings (roofline) from GGUF headers.

Computes per-token active memory traffic:
    B_tok(d) = B_weights_active + B_state_rw + B_kv_active(d)
    Theo_tg(d) = BW_peak / B_tok(d)

Accounts accurately for:
- Exact per-tensor GGML quantization sizes (F32, F16, BF16, Q4_0..Q8_0, Q2_K..Q6_K, IQ*, MXFP4, NVFP4)
- Excluding embedding lookup tables (token_embd when output.weight exists, per_layer_token_embd)
  and unexecuted auxiliary heads (nextn / MTP blocks)
- Including tied token_embd as LM head when output.weight is absent (e.g. Gemma-4)
- MoE active-expert scaling (K / E for *_exps.weight tensors, 1x for shared experts)
- Looped layer execution (Inkling-2-Mini loop.start..loop.end executed loop.count times)
- Recurrent GDN/SSM state read+write (2x state tensor size for recurrent layers)
- Full-attention KV, SWA-capped KV, and QSA sparse KV + pooled Lightning Indexer keys
  (Qwen4-35B-A3B).
"""

import argparse
import glob
import os
import re
import struct
import sys

# GGML_TYPE -> (block_size, type_size_bytes) matching ggml/src/ggml.c & ggml-common.h
GGML_TYPES = {
    0:  (1, 4),     # F32
    1:  (1, 2),     # F16
    2:  (32, 18),   # Q4_0
    3:  (32, 20),   # Q4_1
    6:  (32, 22),   # Q5_0
    7:  (32, 24),   # Q5_1
    8:  (32, 34),   # Q8_0
    9:  (32, 36),   # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 54),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4 (4B UE4M3 scales + 32B packed FP4)
}


def tensor_nbytes(dims, ttype):
    if ttype not in GGML_TYPES:
        raise ValueError(f"Unknown GGML type {ttype}")
    blck, tsz = GGML_TYPES[ttype]
    ne0 = dims[0]
    rows = 1
    for d in dims[1:]:
        rows *= d
    if ne0 % blck != 0:
        raise ValueError(f"dim0={ne0} not divisible by block_size={blck} for type {ttype}")
    return (ne0 // blck) * tsz * rows


def kv_row_bytes(head_dim, kv_type):
    if kv_type == "f16":
        return head_dim * 2
    if kv_type == "q8_0":
        return (head_dim // 32) * 34
    raise ValueError(f"Unsupported kv_type {kv_type}")


def read_gguf(paths):
    meta = {}
    tensors = []
    for path in paths:
        with open(path, "rb") as f:
            magic, ver, n_tens, n_kv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {path}")

            def rstr():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")

            def rval(t):
                fmts = {
                    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
                }
                if t in fmts:
                    return struct.unpack(fmts[t], f.read(struct.calcsize(fmts[t])))[0]
                if t == 8:
                    return rstr()
                if t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if cnt > 256:
                        if et in fmts:
                            f.seek(cnt * struct.calcsize(fmts[et]), 1)
                        else:
                            for _ in range(cnt):
                                rval(et)
                        return None
                    return [rval(et) for _ in range(cnt)]
                raise ValueError(f"Unknown GGUF value type {t}")

            for _ in range(n_kv):
                k = rstr()
                t = struct.unpack("<I", f.read(4))[0]
                v = rval(t)
                if k not in meta:
                    meta[k] = v
            for _ in range(n_tens):
                name = rstr()
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                ttype, _off = struct.unpack("<IQ", f.read(12))
                tensors.append((name, dims, ttype))
    return meta, tensors


def analyze_model(paths):
    meta, tensors = read_gguf(paths)
    arch = meta["general.architecture"]

    def mget(suffix, default=None):
        return meta.get(f"{arch}.{suffix}", default)

    n_blocks = int(mget("block_count"))
    n_nextn = int(mget("nextn_predict_layers", 0) or 0)
    n_active_blocks = n_blocks - n_nextn

    n_exp = int(mget("expert_count", 0) or 0)
    n_exp_used = int(mget("expert_used_count", 0) or 0)

    loop_start = int(mget("loop.start", 0) or 0)
    loop_end = int(mget("loop.end", 0) or 0)
    loop_count = int(mget("loop.count", 1) or 1)

    def block_exec_mult(blk_idx):
        if blk_idx >= n_active_blocks:
            return 0
        if loop_count > 1 and loop_start <= blk_idx < loop_end:
            return loop_count
        return 1

    has_output_weight = any(name == "output.weight" for name, _, _ in tensors)
    tensor_names = {name for name, _, _ in tensors}

    total_file_bytes = 0
    active_weight_bytes = 0

    for name, dims, ttype in tensors:
        nb = tensor_nbytes(dims, ttype)
        total_file_bytes += nb

        # Exclude 1-row embedding lookups (keep token_embd ONLY when output.weight is tied!)
        if name == "per_layer_token_embd.weight":
            continue
        if name == "token_embd.weight" and has_output_weight:
            continue
        if ".nextn." in name:
            continue

        m = re.match(r"^blk\.(\d+)\.", name)
        if m:
            bi = int(m.group(1))
            mult = block_exec_mult(bi)
            if mult == 0:
                continue
            if n_exp > 0 and "_exps." in name and len(dims) == 3 and dims[2] == n_exp:
                active_weight_bytes += int(round(nb * (n_exp_used / n_exp))) * mult
            else:
                active_weight_bytes += nb * mult
        else:
            active_weight_bytes += nb

    # Recurrent GDN/SSM state read + write bytes per decode step (2x F32 state)
    ssm_state_size = int(mget("ssm.state_size", 0) or 0)
    ssm_inner_size = int(mget("ssm.inner_size", 0) or 0)
    ssm_conv_kernel = int(mget("ssm.conv_kernel", 0) or 0)
    recr_pattern = mget("attention.recurrent_layers", None)
    full_interval = int(mget("full_attention_interval", 0) or 0)

    n_recr_layers = 0
    if ssm_state_size > 0:
        if isinstance(recr_pattern, list):
            n_recr_layers = sum(1 for i in range(n_active_blocks) if recr_pattern[i])
        elif full_interval > 0:
            n_recr_layers = sum(1 for i in range(n_active_blocks) if (i + 1) % full_interval != 0)

    # GDN state per layer = inner_size * state_size * 4 B (F32); read + write = 2x
    # (plus tiny conv1d rolling buffer)
    state_rw_bytes = n_recr_layers * (ssm_inner_size * ssm_state_size * 4 * 2)

    # Attention / KV cache geometry per active logical layer
    hkv_meta = mget("attention.head_count_kv")
    dk_full = int(mget("attention.key_length"))
    dv_full = int(mget("attention.value_length", dk_full))
    dk_swa = int(mget("attention.key_length_swa", dk_full) or dk_full)
    dv_swa = int(mget("attention.value_length_swa", dv_full) or dv_full)
    swa_win = int(mget("attention.sliding_window", 0) or 0)
    swa_pat = mget("attention.sliding_window_pattern", None)

    indexer_dim = int(mget("attention.indexer.key_length", 0) or 0)
    indexer_top_k = int(mget("attention.indexer.top_k", 0) or 0)
    compress_ratios = mget("attention.compress_ratios", None)

    # Build list of logical attention layers: (is_swa, hkv, dk, dv, top_k, kpool)
    # Note: In Gemma-4 global layers, attn_v.weight is omitted because V reuses the pre-RoPE K
    # projection before separate V-norm; K (RoPE'd) and V (un-RoPE'd) are still stored and read
    # as two separate KV cache tensors.
    attn_layers = []
    for bi in range(n_active_blocks):
        mult = block_exec_mult(bi)
        if mult == 0:
            continue
        # Skip pure recurrent layers (no attn_k.weight)
        if f"blk.{bi}.attn_k.weight" not in tensor_names:
            continue
        hkv = int(hkv_meta[bi]) if isinstance(hkv_meta, list) else int(hkv_meta)
        is_swa = bool(swa_pat[bi]) if isinstance(swa_pat, list) else False
        dk = dk_swa if is_swa else dk_full
        dv = dv_swa if is_swa else dv_full
        kpool = int(compress_ratios[bi]) if (isinstance(compress_ratios, list) and bi < len(compress_ratios)) else 0
        top_k = indexer_top_k if (indexer_top_k > 0 and kpool > 0) else 0
        for _ in range(mult):
            attn_layers.append({
                "is_swa": is_swa,
                "hkv": hkv,
                "dk": dk,
                "dv": dv,
                "top_k": top_k,
                "kpool": kpool,
                "idx_dim": indexer_dim if top_k > 0 else 0,
            })

    def kv_bytes_at_depth(depth, kv_type, n_tg=128):
        # Average KV depth over tg128 generation is depth + n_tg/2
        eff_d = depth + (n_tg // 2)
        total = 0
        for al in attn_layers:
            if al["is_swa"]:
                n_tok = min(eff_d, swa_win)
                row_b = kv_row_bytes(al["dk"], kv_type) + kv_row_bytes(al["dv"], kv_type)
                total += n_tok * al["hkv"] * row_b
            elif al["top_k"] > 0:
                # QSA sparse attention: read (eff_d / kpool) pooled indexer keys
                # + min(eff_d, top_k) selected K+V tokens
                n_pool = (eff_d + al["kpool"] - 1) // al["kpool"]
                total += n_pool * kv_row_bytes(al["idx_dim"], kv_type)
                n_tok = min(eff_d, al["top_k"])
                row_b = kv_row_bytes(al["dk"], kv_type) + kv_row_bytes(al["dv"], kv_type)
                total += n_tok * al["hkv"] * row_b
            else:
                row_b = kv_row_bytes(al["dk"], kv_type) + kv_row_bytes(al["dv"], kv_type)
                total += eff_d * al["hkv"] * row_b
        return total

    n_full = sum(1 for al in attn_layers if not al["is_swa"])
    n_swa = sum(1 for al in attn_layers if al["is_swa"])

    return {
        "arch": arch,
        "total_file_bytes": total_file_bytes,
        "active_weight_bytes": active_weight_bytes,
        "state_rw_bytes": state_rw_bytes,
        "n_active_blocks": n_active_blocks,
        "n_recr_layers": n_recr_layers,
        "n_full_layers": n_full,
        "n_swa_layers": n_swa,
        "swa_win": swa_win,
        "n_exp": n_exp,
        "n_exp_used": n_exp_used,
        "loop_count": loop_count,
        "indexer_top_k": indexer_top_k,
        "has_tied_lm_head": not has_output_weight,
        "kv_bytes_at_depth": kv_bytes_at_depth,
        # Marginal KV bytes per 1024 full-context tokens (at depth > swa_win / top_k)
        "kv_per_1k_f16": kv_bytes_at_depth(65536 + 1024, "f16", 0) - kv_bytes_at_depth(65536, "f16", 0),
        "kv_per_1k_q8":  kv_bytes_at_depth(65536 + 1024, "q8_0", 0) - kv_bytes_at_depth(65536, "q8_0", 0),
    }


def default_models(models_dir):
    return {
        "Qwen3.8-27B": [os.path.join(models_dir, "Qwen3.8-27B-UD-Q4_K_XL.gguf")],
        "Inkling-2-Mini": [os.path.join(models_dir, "Inkling-2-Mini-UD-Q4_K_M.gguf")],
        "Gemma-4-31B": [os.path.join(models_dir, "gemma-4-31B-it-Q4_K_M.gguf")],
        "Qwen4-35B-A3B": sorted(glob.glob(os.path.join(models_dir, "Qwen4-35B-A3B/UD-Q4_K_M/*.gguf"))),
        "Muse-Glimmer-1.5-30B": [os.path.join(models_dir, "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")],
    }


def main():
    ap = argparse.ArgumentParser(description="Compute exact GGUF memory-bandwidth decode roofline.")
    ap.add_argument("--models-dir", default=os.path.expanduser("~/Models"))
    ap.add_argument("--bw", type=float, default=120.0, help="Peak memory bandwidth in GB/s (decimal 10^9 B/s)")
    ap.add_argument("--depths", default="0,8192,32768,65536,131072,262144")
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",")]
    bw_bytes = args.bw * 1e9

    print(f"Bandwidth: {args.bw:.1f} GB/s (decimal 10^9 B/s)\n")
    print("| Model | Active Weights | Recr State R+W | Active Base | KV / 1K (f16) | KV / 1K (q8_0) | Notes |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    infos = {}
    for name, paths in default_models(args.models_dir).items():
        if not paths or not os.path.exists(paths[0]):
            continue
        info = analyze_model(paths)
        infos[name] = info
        base_gb = (info["active_weight_bytes"] + info["state_rw_bytes"]) / 1e9
        w_gb = info["active_weight_bytes"] / 1e9
        s_mb = info["state_rw_bytes"] / 1e6
        kv1k_f16 = info["kv_per_1k_f16"] / 1e6
        kv1k_q8 = info["kv_per_1k_q8"] / 1e6
        notes = []
        if info["n_exp"]:
            notes.append(f"MoE {info['n_exp_used']}/{info['n_exp']}")
        if info["loop_count"] > 1:
            notes.append(f"loop {info['loop_count']}x")
        if info["n_recr_layers"]:
            notes.append(f"{info['n_recr_layers']} GDN + {info['n_full_layers']} full")
        elif info["n_swa_layers"]:
            notes.append(f"{info['n_swa_layers']} SWA-{info['swa_win']} + {info['n_full_layers']} full")
        if info["indexer_top_k"]:
            notes.append(f"QSA top-{info['indexer_top_k']}")
        if info["has_tied_lm_head"]:
            notes.append("tied LM head")
        print(f"| {name} | {w_gb:.2f} GB | {s_mb:.0f} MB | {base_gb:.2f} GB | {kv1k_f16:.2f} MB | {kv1k_q8:.2f} MB | {', '.join(notes)} |")

    print("\n--- Per-depth theoretical max tg128 (t/s) ---")
    for name, info in infos.items():
        base_b = info["active_weight_bytes"] + info["state_rw_bytes"]
        for kv in ("f16", "q8_0"):
            vals = []
            for d in depths:
                tot = base_b + info["kv_bytes_at_depth"](d, kv, 128)
                vals.append(f"{d//1024 if d else 0}K:{bw_bytes/tot:.2f}")
            print(f"  {name:22s} {kv:4s}: " + "  ".join(vals))


if __name__ == "__main__":
    main()
