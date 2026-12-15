#!/usr/bin/env python3
"""Cold start: predicting the experts of the first layers from the token embedding alone (H10).

    python scripts/moe_cold_start.py --probe C:/dev/probe_olmoe --gguf C:/dev/models/model.gguf

Layer 0 has no previous layer and layer 1 only a weak lens (moe_route_analysis.py: ~0.65 at d=1), but the embedding of the
token is known before any computation. The router of layer t is applied to rmsnorm(embedding) * g_ffn[t], the same
construction as proxy C but starting from the embedding (the embedding is the hidden state that enters layer 0).

Compared, per target layer t (coverage of the n_expert_used real experts, tokens >= --skip):
  emb     router of t on the embedding                                 zero-shot: weights and the current token only
  prev    proxy C from l_out[t-1], d = 1                                zero-shot (reference; absent for t = 0)
  hist    experts the same token id used the last time, same layer      NOT zero-shot: it needs the activation history of
                                                                        the stream; only for tokens already seen
  mix     hist where the token was seen, else emb top-K                 a practical cold-start policy (size K always)

and the same coverage of emb restricted to the first occurrence of a token in the stream (the real cold start).
The embedding path is validated separately by moe_check_embedding.py (exact, 6e-8 on OLMoE).
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_check_embedding import token_embeddings  # noqa: E402
from moe_route_analysis import coverage, ids_mask, load_gguf_weights, read_meta, rmsnorm, topk_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--gguf-py", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
    ap.add_argument("--skip", type=int, default=64)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3], help="target layers")
    args = ap.parse_args()

    meta = read_meta(args.probe)
    N, D, E, K = (int(meta[k]) for k in ("n_tokens", "n_embd", "n_expert", "n_expert_used"))
    layers = [int(x) for x in meta["moe_layers"].split(",")]
    ids = np.fromfile(os.path.join(args.probe, "tokens.bin"), dtype=np.int32)
    assert ids.size == N

    router, norm_w, eps = load_gguf_weights(args.gguf, layers, args.gguf_py)[:3]
    emb, _, _, qtype = token_embeddings(args.gguf, ids, args.gguf_py)
    print(f"model={meta['model']}\ntokens={N}  token_embd is {qtype}  K={K} E={E}  scored from token {args.skip}")

    s = slice(args.skip, N)
    seen_before = np.zeros(N, dtype=bool)  # the token id appeared earlier in the stream
    first = set()
    for p in range(N):
        seen_before[p] = ids[p] in first
        first.add(int(ids[p]))
    cold = ~seen_before[s]
    print(f"tokens scored: {N - args.skip}; first occurrence of the token id in the stream: {int(cold.sum())} ({100 * cold.mean():.1f}%)")

    ms = [K, (3 * K) // 2, 2 * K]
    result = {"model": meta["model"], "n_tokens": N, "n_expert": E, "n_expert_used": K, "skip": args.skip,
              "first_occurrence_fraction": float(cold.mean()), "layers": {}}
    print(f"\nchance at {K} = {K / E:.3f}")
    print("  layer | emb@%d  emb@%d  emb@%d | prev(d=1)@%d | hist: seen%%  cov(seen)  cov(all) | mix cov | emb@%d on first occurrence (n=%d) | emb@%d on seen" %
          (ms[0], ms[1], ms[2], K, K, int(cold.sum()), K))
    for t in args.layers:
        actual = ids_mask(np.fromfile(os.path.join(args.probe, f"ffn_moe_topk-{t}.bin"), dtype=np.int32).reshape(N, K), E)
        scores = rmsnorm(emb, norm_w[t], eps) @ router[t].T
        emb_cov = {m: float(coverage(actual[s], topk_mask(scores, m)[s]).mean()) for m in ms}
        emb_k = coverage(actual[s], topk_mask(scores, K)[s])

        prev = None
        if t >= 1:
            x = np.asarray(np.memmap(os.path.join(args.probe, f"l_out-{t - 1}.bin"), dtype=np.float32, mode="r", shape=(N, D)))
            prev = float(coverage(actual[s], topk_mask(rmsnorm(x, norm_w[t], eps) @ router[t].T, K)[s]).mean())

        # history of the stream: the experts the same token id used the last time, at this layer
        last = {}
        hist_cov = np.full(N, np.nan)
        for p in range(N):
            tok = int(ids[p])
            if tok in last:
                hist_cov[p] = len(last[tok] & set(np.nonzero(actual[p])[0].tolist())) / K
            last[tok] = set(np.nonzero(actual[p])[0].tolist())
        h = hist_cov[s]
        avail = ~np.isnan(h)
        cov_seen = float(np.nanmean(h)) if avail.any() else float("nan")
        cov_all = float(np.where(avail, h, 0.0).mean())
        mix = float(np.where(avail, h, emb_k).mean())

        cold_cov = float(emb_k[cold].mean()) if cold.any() else float("nan")
        seen_cov = float(emb_k[~cold].mean()) if (~cold).any() else float("nan")
        result["layers"][str(t)] = {"emb": {f"@{m}": emb_cov[m] for m in ms}, "prev_d1_C@K": prev, "hist_available": float(avail.mean()),
                                    "hist_cov_when_seen": cov_seen, "hist_cov_all_unavailable_as_0": cov_all, "mix_hist_else_emb": mix,
                                    "emb_first_occurrence@K": cold_cov, "emb_seen@K": seen_cov}
        print(f"  {t:5d} | {emb_cov[ms[0]]:.3f}  {emb_cov[ms[1]]:.3f}  {emb_cov[ms[2]]:.3f} |    {('%.3f' % prev) if prev is not None else '  -  '}    |"
              f"      {100 * avail.mean():5.1f}    {cov_seen:.3f}    {cov_all:.3f}  | {mix:.3f}   |            {cold_cov:.3f}                  |        {seen_cov:.3f}")

    with open(os.path.join(args.probe, "cold_start.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\nwritten to {os.path.join(args.probe, 'cold_start.json')}")


if __name__ == "__main__":
    main()
