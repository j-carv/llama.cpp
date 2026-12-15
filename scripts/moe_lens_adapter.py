#!/usr/bin/env python3
"""Online adapter for the router lens (H3).

    python scripts/moe_lens_adapter.py --probe C:/dev/probe_olmoe --gguf C:/dev/models/model.gguf

The lens predicts the experts of layer t = l + d with the frozen router of t on the hidden state of l (proxy C of
moe_route_analysis.py): S0 = rmsnorm(l_out[l]) * g[t]  @  W[t]^T. An *online* adapter corrects it with what the stream
itself has already shown: after the first T scored tokens the real router logits of those tokens are known (the model
computed them), so a correction can be fitted on them and used for the tokens that follow. Nothing is trained
beforehand and no profile of other data is used; what is used is the history of THIS stream, so it is not "zero
history" (see DECISIONS D9) and it is the SpecPrefetch-style idea the plan marks as H3.

Two adapters, same training window, same test tokens:
  bias   per-expert offset b_e = mean(real logit - lens score) over the window: a popularity prior of the stream, no
         hidden-state dependence. This is what any recency/frequency cache already knows, so it is the fair baseline.
  ridge  S = S0 + X @ Delta with Delta fitted by ridge regression on the residual (real - lens). Solved in the dual form
         (the window has fewer tokens than features). The ridge strength is picked by a hold-out inside the window,
         never on the test tokens.

Windows: train = scored tokens [skip, skip + T); test = tokens >= --test-from, the same for every T and method.
Metric: coverage of the real n_expert_used experts by the top-m predicted (m = K, 1.5K).
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_route_analysis import coverage, ids_mask, load_gguf_weights, read_meta, topk_mask  # noqa: E402


def ridge_dual(Xtr, Rtr, lam):
    """alpha = (X X^T + lam I)^-1 R ; prediction for X_new is X_new @ Xtr^T @ alpha"""
    K = Xtr @ Xtr.T
    return np.linalg.solve(K + lam * np.eye(K.shape[0], dtype=K.dtype), Rtr)


def pick_lambda(Xtr, Rtr, S0tr, actual_tr, K_exp, scales):
    """hold-out inside the training window: fit on the first 80%, score the coverage on the last 20%"""
    n = Xtr.shape[0]
    cut = int(n * 0.8)
    Ktr = Xtr[:cut] @ Xtr[:cut].T
    base = float(np.mean(np.diag(Ktr)))
    best, best_cov = scales[0], -1.0
    for c in scales:
        alpha = ridge_dual(Xtr[:cut], Rtr[:cut], c * base)
        S = S0tr[cut:] + Xtr[cut:] @ (Xtr[:cut].T @ alpha)
        cov = coverage(actual_tr[cut:], topk_mask(S, K_exp)).mean()
        if cov > best_cov:
            best, best_cov = c, cov
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--gguf-py", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
    ap.add_argument("--skip", type=int, default=64)
    ap.add_argument("--windows", type=int, nargs="+", default=[256, 512, 1000], help="training tokens T")
    ap.add_argument("--test-from", type=int, default=1100)
    ap.add_argument("--dists", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--scales", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0], help="ridge strength, relative to mean(diag(X X^T))")
    args = ap.parse_args()

    meta = read_meta(args.probe)
    N, D, E, K = (int(meta[k]) for k in ("n_tokens", "n_embd", "n_expert", "n_expert_used"))
    layers = [int(x) for x in meta["moe_layers"].split(",")]
    if args.skip + max(args.windows) > args.test_from:
        sys.exit("the training window must end before --test-from")
    router, norm_w, eps = load_gguf_weights(args.gguf, layers, args.gguf_py)[:3]
    print(f"model={meta['model']}\ntokens={N} K={K} E={E}; train windows start at token {args.skip}; test tokens {args.test_from}..{N - 1}")

    logits = {l: np.asarray(np.memmap(os.path.join(args.probe, f"ffn_moe_logits-{l}.bin"), dtype=np.float32, mode="r", shape=(N, E))) for l in layers}
    actual = {l: ids_mask(np.fromfile(os.path.join(args.probe, f"ffn_moe_topk-{l}.bin"), dtype=np.int32).reshape(N, K), E) for l in layers}
    te = slice(args.test_from, N)
    ms = [K, (3 * K) // 2]

    # acc[d][T][method][m] -> list over source layers
    methods = ["raw", "bias", "ridge"]
    acc = {d: {T: {me: {m: [] for m in ms} for me in methods} for T in args.windows} for d in args.dists}
    chosen = {d: {T: [] for T in args.windows} for d in args.dists}
    for l in layers:
        x = np.asarray(np.memmap(os.path.join(args.probe, f"l_out-{l}.bin"), dtype=np.float32, mode="r", shape=(N, D)))
        xn = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        for d in args.dists:
            t = l + d
            if t not in router:
                continue
            X = (xn * norm_w[t]).astype(np.float32)
            S0 = X @ router[t].T
            R = logits[t] - S0
            for T in args.windows:
                tr = slice(args.skip, args.skip + T)
                b = R[tr].mean(axis=0)
                c = pick_lambda(X[tr], R[tr], S0[tr], actual[t][tr], K, args.scales)
                alpha = ridge_dual(X[tr], R[tr], c * float(np.mean(np.einsum("ij,ij->i", X[tr], X[tr]))))
                S_ridge = S0[te] + X[te] @ (X[tr].T @ alpha)
                S_bias = S0[te] + b
                chosen[d][T].append(c)
                for me, S in (("raw", S0[te]), ("bias", S_bias), ("ridge", S_ridge)):
                    for m in ms:
                        acc[d][T][me][m].append(float(coverage(actual[t][te], topk_mask(S, m)).mean()))

    result = {"model": meta["model"], "n_tokens": N, "n_expert": E, "n_expert_used": K, "skip": args.skip, "test_from": args.test_from,
              "scales": args.scales, "results": {}}
    print(f"\ncoverage of the {K} real experts, mean over the source layers l (chance@{K} = {K / E:.3f})")
    print("  d    T | raw@8  bias@8  ridge@8 | raw@12 bias@12 ridge@12 | ridge-raw @8 | pairs | ridge strength picked (mode)")
    for d in args.dists:
        result["results"][str(d)] = {}
        for T in args.windows:
            row = {f"{me}@{m}": float(np.mean(acc[d][T][me][m])) for me in methods for m in ms}
            n = len(acc[d][T]["raw"][K])
            mode = max(set(chosen[d][T]), key=chosen[d][T].count)
            row["pairs"] = n
            row["ridge_scale_mode"] = mode
            result["results"][str(d)][str(T)] = row
            print(f"  {d}  {T:4d} | {row[f'raw@{ms[0]}']:.3f}  {row[f'bias@{ms[0]}']:.3f}   {row[f'ridge@{ms[0]}']:.3f}  |  {row[f'raw@{ms[1]}']:.3f}  {row[f'bias@{ms[1]}']:.3f}   {row[f'ridge@{ms[1]}']:.3f}  |    {row[f'ridge@{ms[0]}'] - row[f'raw@{ms[0]}']:+.3f}    |  {n:3d}  | {mode:g}")

    # where does the ridge help most: by source layer, d = 2, the largest window
    T = max(args.windows)
    print(f"\n  by source layer, d=2, T={T}: raw@8 -> ridge@8")
    per = []
    for i, l in enumerate([l for l in layers if l + 2 in router]):
        per.append((l, acc[2][T]["raw"][K][i], acc[2][T]["ridge"][K][i]))
        print(f"    l={l:2d}: {per[-1][1]:.3f} -> {per[-1][2]:.3f}  ({per[-1][2] - per[-1][1]:+.3f})")
    result["by_layer_d2_largest_window"] = [{"layer": l, "raw@8": a, "ridge@8": b} for l, a, b in per]

    with open(os.path.join(args.probe, "adapter.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\nwritten to {os.path.join(args.probe, 'adapter.json')}")


if __name__ == "__main__":
    main()
