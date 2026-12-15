#!/usr/bin/env python3
"""Keeps docs/airllm-integration in sync with the measurements. Two commands.

save    copy the small, reproducible data of a probe capture into <out>/<name>/ :
            meta.txt, topk.npy (int16 [layer, token, expert_used]), tokens.npy (int32), corpus.txt,
            the JSON results (analysis.json, cache_sim.json, policy_sim.json) and extra text files.
        The hidden states (l_out/ffn_inp/ffn_norm, ~1.2 GB per capture) and the router logits are NOT copied:
        regenerate them with llama-moe-route-probe (see EXPERIMENTS.md). *.bin is git-ignored, hence .npy.

            python scripts/moe_docs.py save --probe C:/dev/probe_olmoe --name olmoe-en --corpus C:/dev/corpus1.txt \\
                --out docs/airllm-integration/data --extra C:/dev/analysis_probe_olmoe.txt:analysis.txt

report  write METRICS.md from the JSON files of every <data>/<name>/. Never edit METRICS.md by hand.

            python scripts/moe_docs.py report --data docs/airllm-integration/data --out docs/airllm-integration/METRICS.md
"""

import argparse
import datetime
import json
import os
import shutil
import sys

import numpy as np

JSONS = ("analysis.json", "cache_sim.json", "policy_sim.json", "cold_start.json", "adapter.json")


def read_meta(path):
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "=" in line:
                k, v = line.rstrip("\r\n").split("=", 1)
                meta[k] = v
    return meta


def cmd_save(args):
    meta = read_meta(os.path.join(args.probe, "meta.txt"))
    N, K = int(meta["n_tokens"]), int(meta["n_expert_used"])
    layers = [int(x) for x in meta["moe_layers"].split(",")]
    dst = os.path.join(args.out, args.name)
    os.makedirs(dst, exist_ok=True)

    topk = np.stack([np.fromfile(os.path.join(args.probe, f"ffn_moe_topk-{l}.bin"), dtype=np.int32).reshape(N, K) for l in layers])
    np.save(os.path.join(dst, "topk.npy"), topk.astype(np.int16))
    np.save(os.path.join(dst, "tokens.npy"), np.fromfile(os.path.join(args.probe, "tokens.bin"), dtype=np.int32))
    shutil.copyfile(os.path.join(args.probe, "meta.txt"), os.path.join(dst, "meta.txt"))
    if args.corpus:
        shutil.copyfile(args.corpus, os.path.join(dst, "corpus.txt"))
    for name in JSONS:
        src = os.path.join(args.probe, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(dst, name))
    for spec in args.extra or []:
        src, _, name = spec.rpartition(":") if ":" in spec[2:] else (spec, "", os.path.basename(spec))
        shutil.copyfile(src, os.path.join(dst, name or os.path.basename(src)))
    print(f"saved {args.name}: {sorted(os.listdir(dst))}")


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load(data):
    sets = {}
    for name in sorted(os.listdir(data)):
        d = os.path.join(data, name)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "meta.txt")):
            continue
        entry = {"dir": d, "meta": read_meta(os.path.join(d, "meta.txt"))}
        for j in JSONS:
            p = os.path.join(d, j)
            entry[j] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
        cp = os.path.join(d, "corpus.txt")
        entry["corpus_bytes"] = os.path.getsize(cp) if os.path.exists(cp) else None
        sets[name] = entry
    return sets


def cmd_report(args):
    sets = load(args.data)
    out = []
    w = out.append
    w("# Métricas — geradas a partir de `data/`")
    w("")
    w(f"> **Gerado por `scripts/moe_docs.py report` em {datetime.date.today().isoformat()}. NÃO edite à mão**: rode o comando de novo depois de cada experimento. "
      "Decimais com ponto. Cada número vem de um JSON em `data/<conjunto>/`; o contexto, as hipóteses e os limites estão em `README.md`, `HYPOTHESES.md` e `EXPERIMENTS.md`.")
    w("")
    w("## 0. Conjuntos de dados")
    w("")
    rows = []
    for n, s in sets.items():
        m = s["meta"]
        a = s["analysis.json"]
        rows.append([n, os.path.basename(m["model"]), m["n_tokens"], a["skip"] if a else "-", m["n_expert"], m["n_expert_used"],
                     len(m["moe_layers"].split(",")), s["corpus_bytes"] or "-"])
    w(table(["conjunto", "modelo", "tokens", "pontuados a partir de", "experts/camada", "experts usados", "camadas MoE", "bytes do corpus"], rows))
    w("")

    def each(key):
        return [(n, s[key]) for n, s in sets.items() if s[key]]

    # ---- 1. pipeline
    w("## 1. Verificação do pipeline (a análise só vale se isto passar)")
    w("")
    w("Top-k recomputado offline (`ffn_norm @ W` do GGUF) contra o top-k gravado pelo llama.cpp; e `rmsnorm(ffn_inp)·g` contra o `ffn_norm` gravado.")
    w("")
    rows = []
    for n, a in each("analysis.json"):
        sn = a["sanity"]
        rows.append([n, len(sn), f"{max(x['logits_err'] for x in sn):.2e}", f"{min(x['topk_equal'] for x in sn):.4f}", f"{max(x['norm_err'] for x in sn):.2e}"])
    w(table(["conjunto", "camadas", "pior erro dos logits", "menor fração de tokens com top-k idêntico", "pior erro do rmsnorm"], rows))
    w("")

    # ---- 2. lens d=1
    w("## 2. Router lens ℓ→ℓ+1 (cobertura dos experts realmente escolhidos)")
    w("")
    w("Proxies: **A** `ffn_norm[ℓ]` direto; **B** `rmsnorm(ffn_inp[ℓ])·g[ℓ+1]`; **C** `rmsnorm(l_out[ℓ])·g[ℓ+1]`. `@m` = cobertura com m experts previstos (`@8` = recall@k). Acaso em `@8` = n_expert_used/n_expert.")
    w("")
    rows = []
    for n, a in each("analysis.json"):
        mean = a["lens"]["mean"]
        fi = a["lens"]["fully_inside_top2k"]
        rows.append([n] + [f3(mean[f"{p}@{m}"]) for p in "ABC" for m in (8, 12, 16)] + [f3(fi["C"])])
    w(table(["conjunto"] + [f"{p}@{m}" for p in "ABC" for m in (8, 12, 16)] + ["C: tokens com os 8 dentro do top-16"], rows))
    w("")
    for n, a in each("analysis.json"):
        w(f"### 2.{n}: por par de camadas")
        w("")
        rows = [[f"{r['from']}→{r['to']}"] + [f3(r[k]) for k in ("A@8", "B@8", "C@8", "A@12", "B@12", "C@12", "C@16")] for r in a["lens"]["per_pair"]]
        w(table(["par", "A@8", "B@8", "C@8", "A@12", "B@12", "C@12", "C@16"], rows))
        w("")

    # ---- 3. temporal
    w("## 3. Baselines temporais (mesma camada, sem hidden state)")
    w("")
    w("Experts usados pelos `w` tokens anteriores. `tamanho` = média de experts distintos na janela (de n_expert); o acaso nesse tamanho é tamanho/n_expert.")
    w("")
    rows = []
    for n, a in each("analysis.json"):
        E = a["n_expert"]
        for wv, v in a["temporal"].items():
            rows.append([n, wv, f3(v["coverage"]), f"{v['mean_size']:.1f} de {E}", f3(v["mean_size"] / E)])
        lp = a["lens_plus_prev"]
        rows.append([n, "lens C@8 ∪ token anterior", f3(lp["coverage"]), f"{lp['mean_size']:.1f} de {E}", f3(lp["mean_size"] / E)])
    w(table(["conjunto", "janela w", "cobertura", "tamanho do conjunto", "acaso nesse tamanho"], rows))
    w("")

    # ---- 4. lookahead
    w("## 4. Lookahead: hidden de ℓ pelo router de ℓ+d")
    w("")
    w("Nota: o \"router lens ~83%\" do plano aplica o router de ℓ+1 ao hidden que *entra* em ℓ, o que nesta notação é **d=2** (hidden `l_out[ℓ-1]` → router ℓ+1). *Leitura do resumo do plano; confirmar no paper [17].*")
    w("")
    rows = []
    for n, a in each("analysis.json"):
        for d, v in a["lookahead"].items():
            mean = v["mean"]
            rows.append([n, d, v["pairs"]] + [f3(mean.get(f"{p}@{m}")) for p in "ABC" for m in (8, 12, 16)] + [f3(v["C_fully_inside_top2k"])])
    w(table(["conjunto", "d", "pares"] + [f"{p}@{m}" for p in "ABC" for m in (8, 12, 16)] + ["C: 8 reais dentro do top-16"], rows))
    w("")
    for n, a in each("analysis.json"):
        la = a["lookahead"]
        ds = sorted(la, key=int)
        if "C8_by_source_layer" not in la[ds[0]]:
            continue
        w(f"### 4.{n}: proxy C@8 por camada de origem ℓ (colunas = d)")
        w("")
        layers = sorted({int(l) for d in ds for l in la[d]["C8_by_source_layer"]})
        rows = [[l] + [f3(la[d]["C8_by_source_layer"].get(str(l))) for d in ds] for l in layers]
        w(table(["ℓ"] + [f"d={d}" for d in ds], rows))
        w("")

    # ---- 5. cache sim
    w("## 5. Simulação de cache LRU por camada com prefetch do lens (contagens, NÃO tempo)")
    w("")
    w("`hit` = acertos de demanda nas camadas ≥ d (as que recebem prefetch); `LRU` = LRU puro nas mesmas camadas. `stalls` = misses de demanda (cargas síncronas) por camada-token. "
      "`transferências` = stalls + experts carregados por prefetch, por camada-token. `usado` = fração dos experts prefetchados que foram depois pedidos.")
    w("")
    for n, c in each("cache_sim.json"):
        w(f"### 5.{n}")
        w("")
        for C in sorted({r["C"] for r in c["runs"]}):
            sub = [r for r in c["runs"] if r["C"] == C]
            w(f"**C = {C} slots/camada ({100 * C / c['n_expert']:.0f}% dos {c['n_expert']}); LRU puro, todas as camadas: {f3(sub[0]['hit_lru_all_layers'])}**")
            w("")
            rows = [[r["d"], r["m"], f3(r["hit_prefetchable"]), f3(r["hit_lru_same_layers"]), f"{r['demand_miss_per_layer_token']:.2f}",
                     f"{r['lru_miss_per_layer_token']:.2f}", f"{r['transfers_per_layer_token']:.2f}", f3(r["prefetch_used"]), f3(r["hit_all_layers"])] for r in sub]
            w(table(["d", "m", "hit", "hit LRU", "stalls", "stalls LRU", "transferências", "usado", "hit, todas as camadas"], rows))
            w("")

    # ---- 6. policies
    w("## 6. Políticas de prefetch com tamanho variável (confiança do lens)")
    w("")
    w("`fixed m` = os m melhores; `theta t` = todo expert com probabilidade do lens ≥ t; `tau t` = o menor número de experts cuja probabilidade soma ≥ t. "
      "`frontier` = nenhuma outra política tem transferências e stalls ambos menores-ou-iguais (um estritamente). "
      "`ganho` = stalls de um `fixed m` interpolado com as MESMAS transferências, menos os stalls da política (positivo = melhor que `fixed`).")
    w("")
    for n, p in each("policy_sim.json"):
        w(f"### 6.{n} (prob. média do lens nos top-{p['n_expert_used']}: {p['lens_mass_topK']:.3f})")
        w("")
        for C in sorted({r["C"] for r in p["runs"]}):
            for d in sorted({r["d"] for r in p["runs"] if r["C"] == C}):
                sub = [r for r in p["runs"] if r["C"] == C and r["d"] == d]
                w(f"<details><summary>C={C}, d={d}: {len(sub)} políticas</summary>")
                w("")
                rows = [[r["label"], f"{r['avg_size']:.2f}", f3(r["hit_prefetchable"]), f"{r['stalls_per_layer_token']:.2f}", f"{r['transfers_per_layer_token']:.2f}",
                         f3(r["prefetch_used"]), f3(r["hit_all_layers"]), "*" if r["on_frontier"] else "",
                         "-" if r["gain_vs_fixed_stalls"] is None else f"{r['gain_vs_fixed_stalls']:+.2f}"] for r in sub]
                w(table(["política", "tamanho médio", "hit", "stalls", "transferências", "usado", "hit, todas", "frontier", "ganho (stalls)"], rows))
                w("")
                w("</details>")
                w("")

    # ---- 7. cold start
    w("## 7. Cold start: router das primeiras camadas aplicado ao embedding do token")
    w("")
    w("Cobertura dos n_expert_used experts reais. `emb` = router da camada t sobre `rmsnorm(embedding)·g[t]` (zero-shot); `prev` = proxy C a partir de `l_out[t-1]` (d=1). "
      "`hist` **NÃO é zero-shot** (usa o histórico de ativação do fluxo): experts que o mesmo token usou da última vez nessa camada; `visto` = fração de tokens cujo id já apareceu antes; "
      "`cov(visto)` = cobertura nesses; `cov(todos)` = contando 0 onde não há histórico; `mix` = `hist` onde há, senão `emb` top-K. O embedding offline foi validado contra o `attn_norm-0` gravado (`data/embedding-check.txt`).")
    w("")
    for n, c in each("cold_start.json"):
        w(f"### 7.{n} (1ª ocorrência do token no fluxo: {100 * c['first_occurrence_fraction']:.1f}% dos tokens pontuados; acaso em @8 = {c['n_expert_used'] / c['n_expert']:.3f})")
        w("")
        rows = []
        for t, v in c["layers"].items():
            rows.append([t, f3(v["emb"]["@8"]), f3(v["emb"]["@12"]), f3(v["emb"]["@16"]), f3(v["prev_d1_C@K"]), f"{100 * v['hist_available']:.1f}%",
                         f3(v["hist_cov_when_seen"]), f3(v["hist_cov_all_unavailable_as_0"]), f3(v["mix_hist_else_emb"]),
                         f3(v["emb_first_occurrence@K"]), f3(v["emb_seen@K"])])
        w(table(["camada", "emb@8", "emb@12", "emb@16", "prev d=1 @8", "hist: visto", "hist cov(visto)", "hist cov(todos)", "mix", "emb@8 1ª ocorrência", "emb@8 já visto"], rows))
        w("")

    # ---- 8. online adapter
    w("## 8. Adapter online do lens (H3)")
    w("")
    w("Proxy C de ℓ para ℓ+d. `raw` = lens congelado; `bias` = offset por expert (média de logit real − lens na janela de treino: prior de popularidade do fluxo); "
      "`ridge` = correção `S0 + X·Δ` por regressão ridge (forma dual; força escolhida por hold-out **dentro** da janela). Treino = `T` tokens pontuados a partir do início; teste = tokens ≥ `test_from`, os mesmos para todo método. "
      "Usa o histórico **deste** fluxo, logo **não é** zero-history (ver DECISIONS D9).")
    w("")
    for n, a in each("adapter.json"):
        w(f"### 8.{n} (teste: tokens {a['test_from']}..{a['n_tokens'] - 1})")
        w("")
        rows = []
        for d, byT in a["results"].items():
            for T, v in byT.items():
                rows.append([d, T, v["pairs"], f3(v["raw@8"]), f3(v["bias@8"]), f3(v["ridge@8"]), f"{v['ridge@8'] - v['raw@8']:+.3f}",
                             f3(v["raw@12"]), f3(v["bias@12"]), f3(v["ridge@12"]), v["ridge_scale_mode"]])
        w(table(["d", "T", "pares", "raw@8", "bias@8", "ridge@8", "ridge−raw @8", "raw@12", "bias@12", "ridge@12", "força do ridge (moda)"], rows))
        w("")
        w("Por camada de origem, d=2, maior janela (raw@8 → ridge@8):")
        w("")
        w(table(["ℓ", "raw@8", "ridge@8", "ganho"], [[r["layer"], f3(r["raw@8"]), f3(r["ridge@8"]), f"{r['ridge@8'] - r['raw@8']:+.3f}"] for r in a["by_layer_d2_largest_window"]]))
        w("")

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {args.out} ({len(out)} lines, {len(sets)} datasets)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("save")
    s.add_argument("--probe", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--corpus")
    s.add_argument("--out", required=True)
    s.add_argument("--extra", nargs="*", help="file:destname")
    r = sub.add_parser("report")
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    args = ap.parse_args()
    {"save": cmd_save, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
