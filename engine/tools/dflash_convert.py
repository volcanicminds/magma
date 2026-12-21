#!/usr/bin/env python3
"""Writes a DFlash 2 block drafter's checkpoint as a GGUF file magma reads.

The source is a directory with the release's config.json and model.safetensors (BF16 only), such as
incoai's Qwen4-35B-A3B-DFlash2. The drafter has no token table and no output head of its own: it
reads the target's. Its config fields that this port does not implement are refused, not ignored.

Layout of the output (architecture "dflash2"):
- the projections in the chosen type (q4_k by default, 4.5 bits a weight, as Splash's 4-bit
  af4g64 copy of the same file; q8_0 and bf16 for checks of the drafter's yield against its weights):
  fc.J.weight, the context projection's columns of target layer J (fc's 10240 columns are the five
  captured rows side by side, so fc x is the sum of the five fc.J x_J and the target can add each
  as its layer is reached); blk.L.attn_conv_proj, blk.L.attn_qkv (q, k and v rows in that order),
  blk.L.attn_output, blk.L.ffn_conv_proj, blk.L.ffn_gate, blk.L.ffn_up, blk.L.ffn_down;
- F32: every norm weight, as stored (no 1 + w), and the convolutions' base taps, [stage][tap][channel];
- BF16 as stored: the selector's projection and its two codebooks, these last in the file (read on
  the host, 16 rows a position, so the engine leaves them out of the GPU's mapping).

usage: python3 -I engine/tools/dflash_convert.py <checkpoint dir> <out .gguf> [q4_k|q8_0|bf16]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

ARCH = "dflash2"
ALIGN = 32
QK_K = 256
T_F32, T_Q8_0, T_Q4_K, T_BF16 = 0, 8, 12, 30
V_U32, V_F32, V_STRING, V_ARRAY = 4, 6, 8, 9


def bf16_to_f32(raw: bytes, shape) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).reshape(shape)


def read_safetensors(path: Path):
    data = path.read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + n])
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "BF16":
            raise SystemExit(f"{name}: dtype {info['dtype']}, only BF16 is read")
        a, b = info["data_offsets"]
        out[name] = (data[base + a : base + b], tuple(info["shape"]))
    return out


def check_config(cfg: dict) -> dict:
    d = cfg["dflash_config"]
    want = {
        "use_gemma_norm": (cfg.get("use_gemma_norm"), False),
        "attention_bias": (cfg.get("attention_bias"), False),
        "has_embed_tokens": (cfg.get("has_embed_tokens"), False),
        "hidden_act": (cfg.get("hidden_act"), "silu"),
        "rope_is_neox_style": (cfg.get("rope_is_neox_style"), True),
        "partial_rotary_factor": (cfg.get("partial_rotary_factor"), 1.0),
        "rope_scaling.rope_type": (cfg.get("rope_scaling", {}).get("rope_type"), "default"),
        "rope_scaling.use_fope": (cfg.get("rope_scaling", {}).get("use_fope"), False),
        "attention_sink_bias": (cfg.get("attention_sink_bias"), False),
        "dflash.attention_mode": (d.get("attention_mode"), "gqa"),
        "dflash.conv_kernel_size": (d.get("conv_kernel_size"), 2),
        "dflash.output_multiplier": (d.get("output_multiplier"), 1.0),
        "dflash.final_logit_softcapping": (d.get("final_logit_softcapping"), None),
        "dflash.projector_type": (d.get("projector_type"), None),
        "dflash.attention_sink_bias": (d.get("attention_sink_bias"), False),
        "dflash.attention_value_scale": (d.get("attention_value_scale"), None),
    }
    for key, (got, exp) in want.items():
        if got != exp:
            raise SystemExit(f"config {key} is {got!r}; this port implements {exp!r} only")
    if any(t != "sliding_attention" for t in cfg["layer_types"]):
        raise SystemExit("config layer_types: sliding_attention layers only")
    if cfg["block_size"] != d["block_size"]:
        raise SystemExit("config block_size and dflash_config.block_size differ")
    return d


# Q4_K as llama.cpp's quantize_row_q4_K_ref (make_qkx2_quants: weights av_x + |x|, rmin -1, rdelta
# 0.1, 20 steps, squared error), vectorized over sub-blocks of 32; any valid block decodes the same
# way, so matching the reference's choices only keeps the error at its level.
def make_qkx2(x: np.ndarray, w: np.ndarray, nmax=15, rmin=-1.0, rdelta=0.1, nstep=20):
    f = np.float32
    mn = np.minimum(x.min(axis=1), f(0))
    mx = x.max(axis=1)
    flat = mx == mn
    rng = np.where(flat, f(1), mx - mn).astype(f)
    sum_w = w.sum(axis=1, dtype=f)
    sum_x = (w * x).sum(axis=1, dtype=f)
    iscale = f(nmax) / rng
    scale = f(1) / iscale
    L = np.clip(np.rint(iscale[:, None] * (x - mn[:, None])), 0, nmax).astype(f)
    best = (w * (scale[:, None] * L + mn[:, None] - x) ** 2).sum(axis=1, dtype=f)
    best_min = mn.copy()
    for step in range(nstep + 1):
        isc = (f(rmin) + f(rdelta) * f(step) + f(nmax)) / rng
        La = np.clip(np.rint(isc[:, None] * (x - mn[:, None])), 0, nmax).astype(f)
        sum_l = (w * La).sum(axis=1, dtype=f)
        sum_l2 = (w * La * La).sum(axis=1, dtype=f)
        sum_xl = (w * La * x).sum(axis=1, dtype=f)
        D = sum_w * sum_l2 - sum_l * sum_l
        ok = D > 0
        Ds = np.where(ok, D, f(1))
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / Ds
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / Ds
        pos = this_min > 0
        this_min = np.where(pos, f(0), this_min)
        this_scale = np.where(pos, sum_xl / np.where(sum_l2 > 0, sum_l2, f(1)), this_scale)
        err = (w * (this_scale[:, None] * La + this_min[:, None] - x) ** 2).sum(axis=1, dtype=f)
        better = ok & (err < best)
        L = np.where(better[:, None], La, L)
        best = np.where(better, err, best)
        scale = np.where(better, this_scale, scale)
        best_min = np.where(better, this_min, best_min)
    scale = np.where(flat, f(0), scale)
    return scale.astype(f), (-best_min).astype(f)


def quant_q4_k(m: np.ndarray) -> bytes:
    rows, cols = m.shape
    if cols % QK_K:
        raise SystemExit(f"q4_k needs rows of a multiple of {QK_K} values, got {cols}")
    f = np.float32
    x = m.reshape(-1, 32).astype(f)
    av = np.sqrt((x * x).sum(axis=1, dtype=f) / f(32))
    w = av[:, None] + np.abs(x)
    scales, mins = make_qkx2(x, w)
    nb = x.shape[0] // 8
    scales = scales.reshape(nb, 8)
    mins = mins.reshape(nb, 8)
    xs = x.reshape(nb, 8, 32)
    max_scale = scales.max(axis=1)
    max_min = mins.max(axis=1)
    inv_s = np.where(max_scale > 0, f(63) / np.where(max_scale > 0, max_scale, f(1)), f(0))
    inv_m = np.where(max_min > 0, f(63) / np.where(max_min > 0, max_min, f(1)), f(0))
    ls = np.minimum(np.rint(inv_s[:, None] * scales), 63).astype(np.uint8)
    lm = np.minimum(np.rint(inv_m[:, None] * mins), 63).astype(np.uint8)
    sc = np.zeros((nb, 12), dtype=np.uint8)
    sc[:, 0:4] = ls[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
    sc[:, 4:8] = lm[:, 0:4] | ((lm[:, 4:8] >> 4) << 6)
    sc[:, 8:12] = (ls[:, 4:8] & 0xF) | ((lm[:, 4:8] & 0xF) << 4)
    d = (max_scale / f(63)).astype(np.float16)
    dmin = (max_min / f(63)).astype(np.float16)
    dq = d.astype(f)[:, None] * ls.astype(f)
    mq = dmin.astype(f)[:, None] * lm.astype(f)
    safe = np.where(dq != 0, dq, f(1))
    L = np.clip(np.rint((xs + mq[:, :, None]) / safe[:, :, None]), 0, 15)
    L = np.where((dq != 0)[:, :, None], L, 0).astype(np.uint8).reshape(nb, 4, 64)
    qs = (L[:, :, :32] | (L[:, :, 32:] << 4)).reshape(nb, 128)
    out = np.zeros((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(nb, 2)
    out[:, 4:16] = sc
    out[:, 16:144] = qs
    return out.tobytes()


def dequant_q4_k(raw: bytes, shape) -> np.ndarray:
    f = np.float32
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
    d = b[:, 0:2].copy().view(np.float16).astype(f)[:, 0]
    dmin = b[:, 2:4].copy().view(np.float16).astype(f)[:, 0]
    sc = b[:, 4:16].astype(np.uint8)
    ls = np.concatenate([sc[:, 0:4] & 63, (sc[:, 8:12] & 0xF) | ((sc[:, 0:4] >> 6) << 4)], axis=1)
    lm = np.concatenate([sc[:, 4:8] & 63, (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)], axis=1)
    qs = b[:, 16:144].reshape(-1, 4, 32)
    L = np.concatenate([qs & 0xF, qs >> 4], axis=2).reshape(-1, 8, 32).astype(f)
    y = d[:, None, None] * ls[:, :, None] * L - dmin[:, None, None] * lm[:, :, None]
    return y.reshape(shape)


def quant_q8_0(m: np.ndarray) -> bytes:
    f = np.float32
    x = m.reshape(-1, 32).astype(f)
    amax = np.abs(x).max(axis=1)
    d = amax / f(127)
    q = np.rint(x / np.where(d > 0, d, f(1))[:, None]).astype(np.int8)
    out = np.zeros((x.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:34] = q.view(np.uint8)
    return out.tobytes()


def dequant_q8_0(raw: bytes, shape) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:34].copy().view(np.int8).astype(np.float32)
    return (d * q).reshape(shape)


def f32_to_bf16(m: np.ndarray) -> bytes:
    # The sources are BF16, so the top halves are exact.
    return (m.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


class Writer:
    def __init__(self):
        self.kv = []
        self.tensors = []

    def u32(self, key, v):
        self.kv.append((key, V_U32, struct.pack("<I", v)))

    def f32(self, key, v):
        self.kv.append((key, V_F32, struct.pack("<f", v)))

    def string(self, key, s):
        b = s.encode()
        self.kv.append((key, V_STRING, struct.pack("<Q", len(b)) + b))

    def u32_array(self, key, vals):
        self.kv.append((key, V_ARRAY, struct.pack("<IQ", V_U32, len(vals)) + b"".join(struct.pack("<I", v) for v in vals)))

    def tensor(self, name, ne, ttype, data: bytes):
        self.tensors.append((name, ne, ttype, data))

    def write(self, path: Path):
        def s(x):
            b = x.encode()
            return struct.pack("<Q", len(b)) + b

        head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)))
        for key, vt, val in self.kv:
            head += s(key) + struct.pack("<I", vt) + val
        off = 0
        for name, ne, ttype, data in self.tensors:
            head += s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", n) for n in ne)
            head += struct.pack("<IQ", ttype, off)
            off += (len(data) + ALIGN - 1) // ALIGN * ALIGN
        head += b"\0" * (-len(head) % ALIGN)
        with open(path, "wb") as out:
            out.write(head)
            for _, _, _, data in self.tensors:
                out.write(data)
                out.write(b"\0" * (-len(data) % ALIGN))


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    qtype = sys.argv[3] if len(sys.argv) == 4 else "q4_k"
    quant = {"q4_k": (T_Q4_K, quant_q4_k, dequant_q4_k), "q8_0": (T_Q8_0, quant_q8_0, dequant_q8_0),
             "bf16": (T_BF16, f32_to_bf16, lambda raw, shape: bf16_to_f32(raw, shape))}
    if qtype not in quant:
        raise SystemExit(f"type {qtype}: q4_k, q8_0 or bf16")
    cfg = json.loads((src / "config.json").read_text())
    d = check_config(cfg)
    st = read_safetensors(src / "model.safetensors")
    hidden = cfg["hidden_size"]
    n_layer = cfg["num_hidden_layers"]
    targets = d["target_layer_ids"]
    head_dim = cfg["head_dim"]
    n_head, n_head_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    for absent in ("mask_embedding", "embed_tokens.weight", "lm_head.weight"):
        if any(k == absent or k.endswith("." + absent) for k in st):
            raise SystemExit(f"tensor {absent}: this port uses the target's")

    used = set()

    def get(name):
        used.add(name)
        raw, shape = st[name]
        return bf16_to_f32(raw, shape)

    w = Writer()
    w.string("general.architecture", ARCH)
    w.string("general.name", src.name)
    w.u32("general.alignment", ALIGN)
    for key, val in (("block_count", n_layer), ("embedding_length", hidden),
                     ("feed_forward_length", cfg["intermediate_size"]), ("attention.head_count", n_head),
                     ("attention.head_count_kv", n_head_kv), ("attention.key_length", head_dim),
                     ("attention.sliding_window", cfg["sliding_window"]), ("block_size", d["block_size"]),
                     ("mask_token_id", d["mask_token_id"]), ("conv_group_size", d["conv_group_size"]),
                     ("selector_rank", d["selector_rank"]), ("selector_top_k", d["selector_top_k"]),
                     ("vocab_size", cfg["vocab_size"])):
        w.u32(f"{ARCH}.{key}", val)
    w.f32(f"{ARCH}.attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
    w.f32(f"{ARCH}.rope.freq_base", cfg["rope_theta"])
    w.u32_array(f"{ARCH}.target_layers", targets)

    tq, qfn, dqfn = quant[qtype]
    worst = []

    def proj(name, m):
        raw = qfn(m)
        back = dqfn(raw, m.shape)
        rel = float(np.sqrt(((back - m) ** 2).sum() / max((m * m).sum(), 1e-30)))
        worst.append((rel, name))
        w.tensor(name, [m.shape[1], m.shape[0]], tq, raw)

    def f32(name, m):
        w.tensor(name, list(reversed(m.shape)), T_F32, m.astype("<f4").tobytes())

    fc = get("fc.weight")
    if fc.shape != (hidden, hidden * len(targets)):
        raise SystemExit(f"fc.weight shape {fc.shape}")
    for j in range(len(targets)):
        proj(f"fc.{j}.weight", np.ascontiguousarray(fc[:, j * hidden : (j + 1) * hidden]))
    f32("hidden_norm.weight", get("hidden_norm.weight"))
    f32("output_norm.weight", get("norm.weight"))
    sel = get("candidate_selector.hidden_projection.weight")
    w.tensor("selector.proj.weight", [sel.shape[1], sel.shape[0]], T_BF16, f32_to_bf16(sel))
    for L in range(n_layer):
        p = f"layers.{L}."
        f32(f"blk.{L}.attn_norm.weight", get(p + "input_layernorm.weight"))
        f32(f"blk.{L}.attn_conv_base.weight", get(p + "attention_conv.base_kernel"))
        proj(f"blk.{L}.attn_conv_proj.weight", get(p + "attention_conv.kernel_projection.weight"))
        qkv = np.concatenate([get(p + "self_attn.q_proj.weight"), get(p + "self_attn.k_proj.weight"),
                              get(p + "self_attn.v_proj.weight")], axis=0)
        if qkv.shape != ((n_head + 2 * n_head_kv) * head_dim, hidden):
            raise SystemExit(f"layer {L} qkv shape {qkv.shape}")
        proj(f"blk.{L}.attn_qkv.weight", qkv)
        f32(f"blk.{L}.attn_q_norm.weight", get(p + "self_attn.q_norm.weight"))
        f32(f"blk.{L}.attn_k_norm.weight", get(p + "self_attn.k_norm.weight"))
        proj(f"blk.{L}.attn_output.weight", get(p + "self_attn.o_proj.weight"))
        f32(f"blk.{L}.ffn_norm.weight", get(p + "post_attention_layernorm.weight"))
        f32(f"blk.{L}.ffn_conv_base.weight", get(p + "mlp_conv.base_kernel"))
        proj(f"blk.{L}.ffn_conv_proj.weight", get(p + "mlp_conv.kernel_projection.weight"))
        proj(f"blk.{L}.ffn_gate.weight", get(p + "mlp.gate_proj.weight"))
        proj(f"blk.{L}.ffn_up.weight", get(p + "mlp.up_proj.weight"))
        proj(f"blk.{L}.ffn_down.weight", get(p + "mlp.down_proj.weight"))
    # Last in the file: the engine maps for the GPU only the tensors before them.
    for side in ("predecessor", "successor"):
        cb = get(f"candidate_selector.{side}_codebook")
        w.tensor(f"selector.{side}.weight", [cb.shape[1], cb.shape[0]], T_BF16, f32_to_bf16(cb))
    left = sorted(set(st) - used)
    if left:
        raise SystemExit(f"tensors this port does not read: {left}")
    w.write(dst)
    worst.sort(reverse=True)
    print(f"{dst}: {len(w.tensors)} tensors, {dst.stat().st_size} bytes, projections {qtype}")
    print("relative RMS error of the projections, largest: " + ", ".join(f"{n} {r:.4f}" for r, n in worst[:3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
