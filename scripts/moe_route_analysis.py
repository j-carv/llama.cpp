#!/usr/bin/env python3
"""Offline analysis of a llama-moe-route-probe capture: can the experts of layer l+1 be predicted early?

    python scripts/moe_route_analysis.py --probe C:/dev/probe_olmoe --gguf C:/dev/models/model.gguf

Step 0 validates the pipeline (recorded router logits == ffn_norm @ W, rmsnorm(ffn_inp)*g == ffn_norm). If
it fails, the numbers of the other steps mean nothing and the script says so.

Step 1 is the router lens: the hidden state of layer l goes through the router of layer l+1 (with the
rmsnorm of layer l+1 where the proxy is a raw residual stream). Proxies:
    A   ffn_norm[l]                     normed input of the router of layer l, used as is
    B   rmsnorm(ffn_inp[l])  * g[l+1]   residual after the attention of layer l
    C   rmsnorm(l_out[l])    * g[l+1]   residual after layer l (what exists before the attention of l+1)

Step 2 is the baselines that need no hidden state: the experts of the previous token(s) in the same layer.

Metric: coverage@m = share of the experts really selected by a token (n_expert_used of them) that are in the
predicted set of size m. m = n_expert_used is recall@k. A window baseline has a variable size, so its mean size
is reported next to its coverage. The chance level is m / n_expert.

Everything is teacher-forced prompt processing of one text: tokens are scored from position --skip on, with
the same tokens for every method. It is not generation, and one text is one sample.
"""

import argparse
import json
import os
import sys

import numpy as np


def read_meta(probe):
    meta = {}
    with open(os.path.join(probe, "meta.txt"), encoding="utf-8") as f:
        for line in f:
            if "=" in line:
                k, v = line.rstrip("\n").split("=", 1)
                meta[k] = v
    return meta


def load_gguf_weights(path, layers, gguf_py):
    sys.path.insert(0, gguf_py)
    from gguf import GGUFReader, GGMLQuantizationType

    reader = GGUFReader(path)
    tensors = {t.name: t for t in reader.tensors}

    def get(name):
        t = tensors[name]
        if t.tensor_type == GGMLQuantizationType.F32:
            return np.array(t.data, dtype=np.float32)
        if t.tensor_type == GGMLQuantizationType.F16:
            return np.array(t.data, dtype=np.float32)
        from gguf import quants
        return np.asarray(quants.dequantize(t.data, t.tensor_type), dtype=np.float32)

    eps = None
    for key, field in reader.fields.items():
        if key.endswith("layer_norm_rms_epsilon"):
            try:
                eps = float(field.contents())
            except Exception:
                eps = float(field.parts[field.data[0]][0])
    if eps is None:
        eps = 1e-5
        print("warning: rms epsilon not found in the GGUF, using 1e-5")

    router = {l: get(f"blk.{l}.ffn_gate_inp.weight") for l in layers}  # (n_expert, n_embd)
    norm_w = {l: get(f"blk.{l}.ffn_norm.weight") for l in layers}      # (n_embd,)
    return router, norm_w, eps


def rmsnorm(x, g, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * g


def topk_mask(scores, m):
    idx = np.argpartition(-scores, m - 1, axis=1)[:, :m]
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=1)
    return mask


def ids_mask(ids, n_expert):
    mask = np.zeros((ids.shape[0], n_expert), dtype=bool)
    np.put_along_axis(mask, ids.astype(np.int64), True, axis=1)
    return mask


def coverage(actual, pred):
    """per token: share of the selected experts that are in the predicted set"""
    return (actual & pred).sum(axis=1) / actual.sum(axis=1)


def window_mask(actual, w):
    """experts used by the w tokens before each token (row t covers t-w..t-1; rows < w are partial)"""
    cs = np.cumsum(actual.astype(np.int32), axis=0)
    out = np.zeros_like(actual)
    out[1:] = cs[:-1] > 0
    if w < actual.shape[0]:
        out[w + 1:] = (cs[w:-1] - cs[:-w - 1]) > 0
        out[1:w + 1] = cs[:w] > 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--gguf-py", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
    ap.add_argument("--skip", type=int, default=64, help="score the tokens from this position on (warm-up of the windows)")
    ap.add_argument("--windows", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--max-dist", type=int, default=4, help="largest lookahead, in layers, of step 4")
    args = ap.parse_args()

    meta = read_meta(args.probe)
    N = int(meta["n_tokens"])
    D = int(meta["n_embd"])
    E = int(meta["n_expert"])
    K = int(meta["n_expert_used"])
    layers = [int(x) for x in meta["moe_layers"].split(",")]
    print(f"model={meta['model']}\ntokens={N} n_embd={D} n_expert={E} n_expert_used={K} moe_layers={len(layers)}")
    if args.skip >= N - 1:
        sys.exit("--skip is not smaller than the number of tokens")

    router, norm_w, eps = load_gguf_weights(args.gguf, layers, args.gguf_py)

    def stream(kind, l, width, dtype):
        return np.memmap(os.path.join(args.probe, f"{kind}-{l}.bin"), dtype=dtype, mode="r", shape=(N, width))

    topk = {l: np.asarray(stream("ffn_moe_topk", l, K, np.int32)) for l in layers}
    actual = {l: ids_mask(topk[l], E) for l in layers}
    if any(not (actual[l].sum(axis=1) == K).all() for l in layers):
        sys.exit("a recorded top-k has repeated or invalid expert ids: the capture is broken")

    s = slice(args.skip, N)
    result = {"model": meta["model"], "n_tokens": N, "n_expert": E, "n_expert_used": K, "skip": args.skip}

    # ---- step 0: the pipeline
    print("\n== step 0: pipeline check (must be ~1.0 / ~0 or the rest is meaningless)")
    sanity = []
    for l in layers:
        h = np.asarray(stream("ffn_norm", l, D, np.float32))
        logits = np.asarray(stream("ffn_moe_logits", l, E, np.float32))
        mine = h @ router[l].T
        err = float(np.abs(mine - logits).max())
        same = float((topk_mask(mine, K) == actual[l]).all(axis=1).mean())
        renorm = rmsnorm(np.asarray(stream("ffn_inp", l, D, np.float32)), norm_w[l], eps)
        nerr = float(np.abs(renorm - h).max())
        sanity.append((l, err, same, nerr))
    for l, err, same, nerr in sanity:
        print(f"  layer {l:2d}: max|logits - h@W| = {err:.2e}   topk set equal = {same:.4f}   max|rmsnorm(ffn_inp)*g - ffn_norm| = {nerr:.2e}")
    result["sanity"] = [dict(layer=l, logits_err=e, topk_equal=sm, norm_err=ne) for l, e, sm, ne in sanity]
    worst_same = min(x[2] for x in sanity)
    if worst_same < 0.99:
        print("\nPIPELINE CHECK FAILED: my router does not reproduce the recorded top-k. Stopping here.")
        json.dump(result, open(os.path.join(args.probe, "analysis.json"), "w"), indent=1)
        sys.exit(2)

    # ---- step 1: router lens
    print(f"\n== step 1: router lens  l -> l+1   (coverage of the {K} real experts, tokens {args.skip}..{N - 1}, chance@{K} = {K / E:.3f})")
    ms = sorted({K, (3 * K) // 2, 2 * K})
    proxies = ["A", "B", "C"]
    lens = {p: {m: [] for m in ms} for p in proxies}
    lens_exact = {p: [] for p in proxies}  # share of tokens whose real set is fully inside the top-2K
    pairs = [(l, l + 1) for l in layers if l + 1 in actual]
    per_pair = []
    for l, n in pairs:
        h_a = np.asarray(stream("ffn_norm", l, D, np.float32))
        h_b = rmsnorm(np.asarray(stream("ffn_inp", l, D, np.float32)), norm_w[n], eps)
        h_c = rmsnorm(np.asarray(stream("l_out", l, D, np.float32)), norm_w[n], eps)
        row = {"from": l, "to": n}
        for p, h in (("A", h_a), ("B", h_b), ("C", h_c)):
            scores = h @ router[n].T
            for m in ms:
                c = coverage(actual[n][s], topk_mask(scores, m)[s]).mean()
                lens[p][m].append(float(c))
                row[f"{p}@{m}"] = float(c)
            full = (actual[n][s] & topk_mask(scores, 2 * K)[s]).sum(axis=1) == K
            lens_exact[p].append(float(full.mean()))
        per_pair.append(row)
    hdr = "  pair      " + "  ".join(f"{p}@{m:<3d}" for p in proxies for m in ms)
    print(hdr)
    for row in per_pair:
        print(f"  {row['from']:2d} -> {row['to']:2d}   " + "  ".join(f"{row[f'{p}@{m}']:.3f} " for p in proxies for m in ms))
    print("  mean       " + "  ".join(f"{np.mean(lens[p][m]):.3f} " for p in proxies for m in ms))
    print("  tokens fully inside top-2K, mean over layers: " + "  ".join(f"{p}={np.mean(lens_exact[p]):.3f}" for p in proxies))
    result["lens"] = {"per_pair": per_pair,
                      "mean": {f"{p}@{m}": float(np.mean(lens[p][m])) for p in proxies for m in ms},
                      "fully_inside_top2k": {p: float(np.mean(lens_exact[p])) for p in proxies}}

    # ---- step 2: temporal baselines (same layer, previous tokens)
    print(f"\n== step 2: temporal baselines (experts used by the previous w tokens in the same layer)")
    temporal = {}
    for w in args.windows:
        cov, size = [], []
        for l in layers:
            wm = window_mask(actual[l], w)
            cov.append(coverage(actual[l][s], wm[s]).mean())
            size.append(wm[s].sum(axis=1).mean())
        temporal[w] = (float(np.mean(cov)), float(np.mean(size)))
        print(f"  w = {w:3d}: coverage = {temporal[w][0]:.3f}   mean set size = {temporal[w][1]:5.1f} of {E}   (chance at that size = {temporal[w][1] / E:.3f})")
    result["temporal"] = {str(w): {"coverage": c, "mean_size": z} for w, (c, z) in temporal.items()}

    # ---- step 3: lens + previous token, the cheapest combination
    print(f"\n== step 3: union of the lens top-{K} (proxy C) and the experts of the previous token")
    combo_cov, combo_size = [], []
    for l, n in pairs:
        h_c = rmsnorm(np.asarray(stream("l_out", l, D, np.float32)), norm_w[n], eps)
        pred = topk_mask(h_c @ router[n].T, K) | window_mask(actual[n], 1)
        combo_cov.append(coverage(actual[n][s], pred[s]).mean())
        combo_size.append(pred[s].sum(axis=1).mean())
    print(f"  coverage = {np.mean(combo_cov):.3f}   mean set size = {np.mean(combo_size):.1f} of {E}   (chance at that size = {np.mean(combo_size) / E:.3f})")
    result["lens_plus_prev"] = {"coverage": float(np.mean(combo_cov)), "mean_size": float(np.mean(combo_size))}

    # ---- step 4: lookahead. The hidden state of layer l through the router of layer l+d, d = 1, 2, ...
    # A prefetch that has to hide a transfer longer than one layer of compute needs d > 1, and the
    # accuracy is expected to fall with d: this measures how fast.
    print(f"\n== step 4: lookahead l -> l+d (coverage of the {K} real experts of layer l+d, chance@{K} = {K / E:.3f})")
    la = {d: {p: {m: [] for m in ms} for p in proxies} for d in range(1, args.max_dist + 1)}
    la_full = {d: {p: [] for p in proxies} for d in la}
    la_c8 = {d: {} for d in la}  # d -> source layer -> C@K
    for l in layers:
        x_a = np.asarray(stream("ffn_norm", l, D, np.float32))
        x_b = np.asarray(stream("ffn_inp", l, D, np.float32))
        x_c = np.asarray(stream("l_out", l, D, np.float32))
        n_b = x_b / np.sqrt(np.mean(x_b * x_b, axis=-1, keepdims=True) + eps)  # rmsnorm without the weight of the target
        n_c = x_c / np.sqrt(np.mean(x_c * x_c, axis=-1, keepdims=True) + eps)
        for d in la:
            t = l + d
            if t not in actual:
                continue
            for p, h in (("A", x_a), ("B", n_b * norm_w[t]), ("C", n_c * norm_w[t])):
                scores = h @ router[t].T
                for m in ms:
                    la[d][p][m].append(float(coverage(actual[t][s], topk_mask(scores, m)[s]).mean()))
                full = (actual[t][s] & topk_mask(scores, 2 * K)[s]).sum(axis=1) == K
                la_full[d][p].append(float(full.mean()))
            la_c8[d][l] = la[d]["C"][K][-1]
    print("  mean over the source layers that have a layer l+d")
    print("   d   pairs   " + "  ".join(f"{p}@{m:<3d}" for p in proxies for m in ms) + "   C fully in top-2K")
    for d in la:
        n = len(la[d]["C"][K])
        if n == 0:
            continue
        print(f"  {d:2d}   {n:4d}    " + "  ".join(f"{np.mean(la[d][p][m]):.3f} " for p in proxies for m in ms) + f"    {np.mean(la_full[d]['C']):.3f}")
    print(f"\n  proxy C @{K} by source layer (columns d = 1..{args.max_dist}, blank = no layer l+d)")
    for l in layers:
        cells = [f"{la_c8[d][l]:.3f}" if l in la_c8[d] else "  -  " for d in la]
        print(f"   l = {l:2d}   " + "   ".join(cells))
    result["lookahead"] = {str(d): {"pairs": len(la[d]["C"][K]),
                                    "mean": {f"{p}@{m}": float(np.mean(la[d][p][m])) for p in proxies for m in ms if la[d][p][m]},
                                    "C_fully_inside_top2k": float(np.mean(la_full[d]["C"])) if la_full[d]["C"] else None,
                                    "C8_by_source_layer": {str(l): v for l, v in la_c8[d].items()}}
                           for d in la}

    with open(os.path.join(args.probe, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\nwritten to {os.path.join(args.probe, 'analysis.json')}")


if __name__ == "__main__":
    main()
