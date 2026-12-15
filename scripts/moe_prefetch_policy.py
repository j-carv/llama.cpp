#!/usr/bin/env python3
"""Prefetch policies that choose HOW MANY experts to prefetch from the confidence of the router lens.

    python scripts/moe_prefetch_policy.py --probe C:/dev/probe_olmoe --gguf C:/dev/models/model.gguf

moe_cache_sim.py prefetches a fixed number m of experts per layer and token and found that m = n_expert_used is the
efficient point, and that more experts buy a few points of hit for a lot of transfers. This script asks whether
the lens can tell WHEN to prefetch more or less: the probabilities of the lens (softmax of its scores over all the
experts of the target layer) are used to size the prefetch of each token and layer.

Policies (all take the experts in the order of the lens, at most --m-max of them):
  fixed m      the first m                                          (the curve of moe_cache_sim.py, with more points)
  theta t      every expert whose lens probability is >= t           (a confident lens prefetches few, an unsure one many)
  tau t        the fewest experts whose probabilities add up to >= t (at least 1)

The simulation is moe_cache_sim.simulate (LRU per layer, same self-checks there). For each (C, d) the points are
compared on the plane (transfers per layer-token, stalls per layer-token): a policy is on the frontier if no other
policy has fewer-or-equal transfers and fewer-or-equal stalls (one strictly). The gain of an adaptive policy is
measured against the fixed-m curve, linearly interpolated at the same number of transfers; it is only computed
inside the range of that curve. Positive gain = fewer stalls than a fixed m with the same transfers.

The thresholds are swept, not tuned on one text: run it on every capture and compare the points at the same threshold.
Same limits as moe_cache_sim.py: counts, not time; one model; teacher-forced text; LRU only.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_cache_sim import rate, simulate  # noqa: E402
from moe_route_analysis import load_gguf_weights, read_meta  # noqa: E402


def lens_ranked(probe, layers, router, norm_w, eps, N, D, dists, m_max):
    """ranked[(l, d)] = (experts, probabilities), both (N, m_max), best first. The probability is the softmax of the
    lens scores over all the experts of layer l+d."""
    ranked = {}
    for l in layers:
        x = np.asarray(np.memmap(os.path.join(probe, f"l_out-{l}.bin"), dtype=np.float32, mode="r", shape=(N, D)))
        xn = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        for d in dists:
            t = l + d
            if t not in router:
                continue
            scores = (xn * norm_w[t]) @ router[t].T
            scores = scores - scores.max(axis=1, keepdims=True)
            p = np.exp(scores)
            p /= p.sum(axis=1, keepdims=True)
            idx = np.argpartition(-p, m_max - 1, axis=1)[:, :m_max]
            pk = np.take_along_axis(p, idx, axis=1)
            order = np.argsort(-pk, axis=1)
            ranked[(l, d)] = (np.take_along_axis(idx, order, axis=1), np.take_along_axis(pk, order, axis=1))
    return ranked


def want_lists(ranked, d, layers, kind, param):
    """per layer, per token: the experts to prefetch into layer l+d. Also returns the mean size."""
    out, sizes = {}, []
    for l in layers:
        if (l, d) not in ranked:
            continue
        idx, p = ranked[(l, d)]
        m_max = idx.shape[1]
        if kind == "fixed":
            cnt = np.full(idx.shape[0], min(int(param), m_max))
        elif kind == "theta":
            cnt = (p >= param).sum(axis=1)
        elif kind == "tau":
            cnt = np.minimum((np.cumsum(p, axis=1) < param).sum(axis=1) + 1, m_max)
        else:
            raise ValueError(kind)
        sizes.append(float(cnt.mean()))
        rows = idx.tolist()
        out[(l, d)] = [r[:c] for r, c in zip(rows, cnt.tolist())]
    return out, float(np.mean(sizes))


def frontier(points):
    """indices of the points (transfers, stalls) that no other point dominates"""
    keep = []
    for i, (t_i, s_i) in enumerate(points):
        dominated = any((t_j <= t_i and s_j <= s_i) and (t_j < t_i or s_j < s_i) for j, (t_j, s_j) in enumerate(points) if j != i)
        if not dominated:
            keep.append(i)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--gguf-py", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
    ap.add_argument("--skip", type=int, default=64)
    ap.add_argument("--caps", type=int, nargs="+", default=[16, 24])
    ap.add_argument("--dists", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--m-max", type=int, default=16)
    ap.add_argument("--fixed", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12, 16])
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.003, 0.006, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    args = ap.parse_args()

    meta = read_meta(args.probe)
    N, D, E, K = (int(meta[k]) for k in ("n_tokens", "n_embd", "n_expert", "n_expert_used"))
    layers = [int(x) for x in meta["moe_layers"].split(",")]
    if layers != list(range(len(layers))):
        sys.exit("the simulation assumes MoE layers 0..n-1 without gaps")
    n_layer = len(layers)
    if min(args.caps) < args.m_max:
        sys.exit("every C must be >= --m-max (a prefetch must not evict the experts it has just loaded)")
    print(f"model={meta['model']}\ntokens={N} n_expert={E} n_expert_used={K} layers={n_layer}  counted from token {args.skip}")

    topk = [np.fromfile(os.path.join(args.probe, f"ffn_moe_topk-{l}.bin"), dtype=np.int32).reshape(N, K).tolist() for l in layers]
    n_scored = N - args.skip
    router, norm_w, eps = load_gguf_weights(args.gguf, layers, args.gguf_py)[:3]
    ranked = lens_ranked(args.probe, layers, router, norm_w, eps, N, D, args.dists, args.m_max)

    # how much probability mass the lens puts on its top-K, to read the thresholds
    mass = np.mean([ranked[k][1][:, :K].sum(axis=1).mean() for k in ranked])
    print(f"mean lens probability on its top-{K}: {mass:.3f}; on its top-1: {np.mean([ranked[k][1][:, 0].mean() for k in ranked]):.3f}")

    result = {"model": meta["model"], "n_tokens": N, "n_expert": E, "n_expert_used": K, "skip": args.skip,
              "m_max": args.m_max, "lens_mass_topK": float(mass), "runs": []}
    for C in args.caps:
        base_hit, base_miss, _, _ = simulate(topk, {}, n_layer, N, C, 1, 0, args.skip)
        for d in args.dists:
            sub = [l for l in layers if l >= d]
            lt = n_scored * len(sub)
            lru_miss = sum(base_miss[l] for l in sub) / lt
            pts = []  # (label, kind, param, avg size, hit_sub, stalls, transfers, used, hit_all)
            pts.append(("LRU", "lru", 0, 0.0, rate(base_hit, base_miss, sub), lru_miss, lru_miss, 0.0, rate(base_hit, base_miss, layers)))
            specs = [("fixed", m) for m in args.fixed] + [("theta", t) for t in args.thetas] + [("tau", t) for t in args.taus]
            for kind, param in specs:
                pred, avg = want_lists(ranked, d, layers, kind, param)
                hit, miss, pfl, pfu = simulate(topk, pred, n_layer, N, C, d, args.m_max, args.skip)
                stalls = sum(miss[l] for l in sub) / lt
                xfer = (sum(miss[l] for l in sub) + sum(pfl[l] for l in sub)) / lt
                used = sum(pfu[l] for l in sub) / max(1, sum(pfl[l] for l in sub))
                label = f"{kind} {param:g}"
                pts.append((label, kind, param, avg, rate(hit, miss, sub), stalls, xfer, used, rate(hit, miss, layers)))

            curve = sorted([(p[6], p[5]) for p in pts if p[1] in ("lru", "fixed")])
            cx, cy = [c[0] for c in curve], [c[1] for c in curve]
            fr = set(frontier([(p[6], p[5]) for p in pts]))
            print(f"\n== C = {C} ({100 * C / E:.0f}%), d = {d}: policies on the plane (transfers, stalls) per layer-token, layers >= {d}")
            print("   policy        avg size | hit (layers>=d) | stalls | transfers | prefetch used | hit all layers | frontier | gain vs fixed-m curve")
            for i, p in enumerate(pts):
                gain = None
                if p[1] in ("theta", "tau") and cx[0] <= p[6] <= cx[-1]:
                    gain = float(np.interp(p[6], cx, cy)) - p[5]
                print(f"   {p[0]:<13s} {p[3]:6.2f}   |     {p[4]:.3f}       |  {p[5]:.2f}  |   {p[6]:.2f}    |     {p[7]:.3f}     |     {p[8]:.3f}      |    {'*' if i in fr else ' '}     | " +
                      (f"{gain:+.2f} stalls" if gain is not None else "-"))
                result["runs"].append({"C": C, "d": d, "policy": p[1], "param": p[2], "label": p[0], "avg_size": p[3],
                                       "hit_prefetchable": p[4], "stalls_per_layer_token": p[5], "transfers_per_layer_token": p[6],
                                       "prefetch_used": p[7], "hit_all_layers": p[8], "on_frontier": i in fr, "gain_vs_fixed_stalls": gain})

    with open(os.path.join(args.probe, "policy_sim.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\nwritten to {os.path.join(args.probe, 'policy_sim.json')}")


if __name__ == "__main__":
    main()
