#!/usr/bin/env python3
"""Validates the token embedding that moe_cold_start.py reads offline from the GGUF.

The graph gives the embedding of the tokens no name, but the input of the attention of layer 0 is
rmsnorm(embedding) * g (attn_norm-0), and the lens only needs rmsnorm(embedding). So a capture made with
PROBE_KINDS=attn_norm lets us check the dequantized embedding exactly:

    PROBE_KINDS=attn_norm PROBE_OUT=C:/dev/probe_embd_check PROBE_MAX_TOKENS=200 llama-moe-route-probe -m model.gguf -f text.txt
    python scripts/moe_check_embedding.py --probe C:/dev/probe_embd_check --gguf model.gguf

Exits with 2 if rmsnorm(dequantized embedding) * g differs from the recorded attn_norm-0 by more than --tol.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_route_analysis import read_meta, rmsnorm  # noqa: E402


def token_embeddings(gguf, ids, gguf_py):
    """rows of token_embd.weight for the token ids, as float32 (dequantized the way ggml does)"""
    sys.path.insert(0, gguf_py)
    from gguf import GGUFReader, GGMLQuantizationType

    reader = GGUFReader(gguf)
    tensors = {t.name: t for t in reader.tensors}
    t = tensors["token_embd.weight"]
    rows = np.asarray(t.data)[ids]  # (n, row_bytes) for a quantized type, (n, n_embd) for F32/F16
    if t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
        emb = rows.astype(np.float32)
    else:
        from gguf import quants
        emb = np.asarray(quants.dequantize(rows, t.tensor_type), dtype=np.float32)
    eps = None
    for key, field in reader.fields.items():
        if key.endswith("layer_norm_rms_epsilon"):
            eps = float(field.contents())
    g_attn0 = np.array(tensors["blk.0.attn_norm.weight"].data, dtype=np.float32)
    return emb, g_attn0, eps if eps is not None else 1e-5, t.tensor_type.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--gguf-py", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    meta = read_meta(args.probe)  # takes the capture directory
    N = int(meta["n_tokens"])
    ids = np.fromfile(os.path.join(args.probe, "tokens.bin"), dtype=np.int32)
    D = int(np.fromfile(os.path.join(args.probe, "attn_norm-0.bin"), dtype=np.float32).size // N)
    rec = np.fromfile(os.path.join(args.probe, "attn_norm-0.bin"), dtype=np.float32).reshape(N, D)

    emb, g, eps, qtype = token_embeddings(args.gguf, ids, args.gguf_py)
    mine = rmsnorm(emb, g, eps)
    err = float(np.abs(mine - rec).max())
    rel = float(np.abs(mine - rec).max() / np.abs(rec).max())
    print(f"token_embd.weight is {qtype}; {N} tokens; n_embd {D}; eps {eps:.3g}")
    print(f"max |rmsnorm(dequantized embedding) * g - recorded attn_norm-0| = {err:.3e}  (relative to the largest value: {rel:.3e})")
    if err > args.tol:
        print("EMBEDDING CHECK FAILED: the offline embedding is not the one the model used")
        sys.exit(2)
    print("embedding check passed")


if __name__ == "__main__":
    main()
