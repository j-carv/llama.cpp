#!/usr/bin/env python3
"""Offline simulation of a per-layer expert cache with router-lens prefetch, on a llama-moe-route-probe capture.

    python scripts/moe_cache_sim.py --probe C:/dev/probe_olmoe --gguf C:/dev/models/model.gguf

The tokens are replayed in order (what a decode loop sees; the model is causal, so the routing of the
teacher-forced text is the routing a decode of that same text would get). Every MoE layer has its own LRU cache of C
expert slots. For each token, for each layer l in order:

  1. demand: the n_expert_used experts the layer really selects are looked up. A hit is resident, a miss is a
     synchronous load that stalls the layer. Misses are inserted, evicting the least recently used.
  2. prefetch: with the hidden state of layer l (l_out, normed with the weights of layer l+d, then the router of layer
     l+d = proxy C of moe_route_analysis.py), the top-m experts predicted for layer l+d are loaded into its cache.

The first d layers of a token have no source layer, they run as plain LRU (reported separately).

What is measured is demand hits and the number of transfers. NOT time: the prefetch is assumed to finish before the
layer l+d needs it, which is optimistic. The transfers per layer and token are reported so that the bandwidth can be
checked against a link. With a perfect prefetch the demand misses are 0 and the transfers are the misses of the LRU.

Self-checks, run first (the script stops if one fails):
  - LRU with C = n_expert_used keeps exactly the experts of the previous token, so its hit rate must equal the
    "previous token" coverage computed with moe_route_analysis.window_mask.
  - a prefetch with the true experts of layer l+d must give 100% demand hits on the layers that receive it.
"""

import argparse
import json
import os
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_route_analysis import coverage, ids_mask, load_gguf_weights, read_meta, window_mask  # noqa: E402


def lens_predictions(probe, layers, router, norm_w, eps, N, D, dists, m_max):
    """pred[(l, d)] = (N, m_max) experts of layer l+d, best first, from the hidden state of layer l"""
    pred = {}
    for l in layers:
        x = np.asarray(np.memmap(os.path.join(probe, f"l_out-{l}.bin"), dtype=np.float32, mode="r", shape=(N, D)))
        xn = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        for d in dists:
            t = l + d
            if t not in router:
                continue
            scores = (xn * norm_w[t]) @ router[t].T
            idx = np.argpartition(-scores, m_max - 1, axis=1)[:, :m_max]
            order = np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1)
            pred[(l, d)] = np.take_along_axis(idx, order, axis=1).tolist()
    return pred


def simulate(topk, pred, n_layer, N, C, d, m, skip):
    """LRU of C slots per layer; prefetch of the first m of pred[(l, d)] into layer l+d (m = 0: plain LRU).
    Counters are per layer and only for the tokens >= skip."""
    caches = [OrderedDict() for _ in range(n_layer)]  # expert -> True while it was prefetched and not used yet
    hit = [0] * n_layer
    miss = [0] * n_layer
    pf_load = [0] * n_layer   # prefetch transfers into the layer
    pf_used = [0] * n_layer   # prefetched experts that a demand then hit
    for t in range(N):
        score = t >= skip
        for l in range(n_layer):
            cache = caches[l]
            sel = topk[l][t]
            n_hit = 0
            for e in sel:
                if e in cache:
                    n_hit += 1
                    if cache[e] and score:
                        pf_used[l] += 1
                    cache[e] = False
                    cache.move_to_end(e)
            for e in sel:
                if e not in cache:
                    while len(cache) >= C:
                        cache.popitem(last=False)
                    cache[e] = False
            if score:
                hit[l] += n_hit
                miss[l] += len(sel) - n_hit

            if m and l + d < n_layer:
                tgt = caches[l + d]
                want = pred[(l, d)][t][:m]
                for e in want:          # the resident ones first, so that the loads below evict others
                    if e in tgt:
                        tgt.move_to_end(e)
                for e in want:
                    if e not in tgt:
                        while len(tgt) >= C:
                            tgt.popitem(last=False)
                        tgt[e] = True
                        if score:
                            pf_load[l + d] += 1
    return hit, miss, pf_load, pf_used


def rate(hit, miss, layers):
    h = sum(hit[l] for l in layers)
    return h / (h + sum(miss[l] for l in layers))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--gguf-py", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
    ap.add_argument("--skip", type=int, default=64, help="count the tokens from this position on (warm-up of the caches)")
    ap.add_argument("--caps", type=int, nargs="+", default=[12, 16, 24, 32], help="slots per layer")
    ap.add_argument("--dists", type=int, nargs="+", default=[1, 2, 3, 4], help="prefetch distance, in layers")
    ap.add_argument("--ms", type=int, nargs="+", default=[8, 12, 16], help="experts prefetched per layer")
    args = ap.parse_args()

    meta = read_meta(args.probe)
    N, D, E, K = (int(meta[k]) for k in ("n_tokens", "n_embd", "n_expert", "n_expert_used"))
    layers = [int(x) for x in meta["moe_layers"].split(",")]
    if layers != list(range(len(layers))):
        sys.exit("the simulation assumes MoE layers 0..n-1 without gaps")
    n_layer = len(layers)
    print(f"model={meta['model']}\ntokens={N} n_expert={E} n_expert_used={K} moe_layers={n_layer}  counted from token {args.skip}")

    topk_arr = {l: np.fromfile(os.path.join(args.probe, f"ffn_moe_topk-{l}.bin"), dtype=np.int32).reshape(N, K) for l in layers}
    topk = [topk_arr[l].tolist() for l in layers]
    n_scored = N - args.skip
    s = slice(args.skip, N)

    # ---- self-check 1: LRU with C = K is the previous token
    hit, miss, _, _ = simulate(topk, {}, n_layer, N, K, 1, 0, args.skip)
    got = rate(hit, miss, layers)
    want = float(np.mean([coverage(ids_mask(topk_arr[l], E)[s], window_mask(ids_mask(topk_arr[l], E), 1)[s]).mean() for l in layers]))
    print(f"\nself-check 1: LRU C={K} hit rate {got:.6f}  vs  previous-token coverage {want:.6f}")
    if abs(got - want) > 1e-9:
        sys.exit("SELF-CHECK 1 FAILED: the LRU does not reproduce the previous-token coverage")

    # ---- self-check 2: a perfect prefetch has no demand miss
    oracle = {(l, 2): topk_arr[l + 2].tolist() for l in layers if l + 2 < n_layer}
    hit, miss, pfl, _ = simulate(topk, oracle, n_layer, N, 16, 2, K, args.skip)
    sub = [l for l in layers if l >= 2]
    print(f"self-check 2: perfect prefetch (d=2, C=16) demand hit rate on the layers that receive it: {rate(hit, miss, sub):.6f}")
    if rate(hit, miss, sub) != 1.0:
        sys.exit("SELF-CHECK 2 FAILED: a perfect prefetch must give 100% hits")

    pred = lens_predictions(args.probe, layers, *load_gguf_weights(args.gguf, layers, args.gguf_py)[:3], N, D, args.dists, max(args.ms))

    result = {"model": meta["model"], "n_tokens": N, "n_expert": E, "n_expert_used": K, "skip": args.skip, "runs": []}
    for C in args.caps:
        base_hit, base_miss, _, _ = simulate(topk, pred, n_layer, N, C, 1, 0, args.skip)
        base_all = rate(base_hit, base_miss, layers)
        print(f"\n== C = {C} slots per layer ({100 * C / E:.0f}% of {E}) -- plain LRU hit rate, all layers: {base_all:.3f}")
        print("   d   m | demand hit on layers>=d: lens (LRU) | misses/layer-token: lens (LRU) | transfers/layer-token: lens (LRU) | prefetch used | hit, all layers")
        for d in args.dists:
            sub = [l for l in layers if l >= d]
            lt = n_scored * len(sub)  # layer-tokens of the subset
            lru_hit = rate(base_hit, base_miss, sub)
            lru_miss = sum(base_miss[l] for l in sub) / lt
            for m in args.ms:
                if m > C:
                    continue
                hit, miss, pfl, pfu = simulate(topk, pred, n_layer, N, C, d, m, args.skip)
                h_sub = rate(hit, miss, sub)
                miss_lt = sum(miss[l] for l in sub) / lt
                xfer = (sum(miss[l] for l in sub) + sum(pfl[l] for l in sub)) / lt
                used = sum(pfu[l] for l in sub) / max(1, sum(pfl[l] for l in sub))
                h_all = rate(hit, miss, layers)
                print(f"  {d:2d}  {m:2d} |        {h_sub:.3f} ({lru_hit:.3f})         |         {miss_lt:.2f} ({lru_miss:.2f})          |        {xfer:.2f} ({lru_miss:.2f})          |     {used:.3f}     |     {h_all:.3f}")
                result["runs"].append({"C": C, "d": d, "m": m, "hit_prefetchable": h_sub, "hit_lru_same_layers": lru_hit,
                                       "demand_miss_per_layer_token": miss_lt, "lru_miss_per_layer_token": lru_miss,
                                       "transfers_per_layer_token": xfer, "prefetch_used": used, "hit_all_layers": h_all,
                                       "hit_lru_all_layers": base_all})

    with open(os.path.join(args.probe, "cache_sim.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\nwritten to {os.path.join(args.probe, 'cache_sim.json')}")


if __name__ == "__main__":
    main()
