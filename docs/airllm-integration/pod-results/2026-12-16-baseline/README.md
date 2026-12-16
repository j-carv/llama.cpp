# Baseline T1 2026-12-16 (RTX 2000 Ada, Secure, EU-RO-1) — 1 execução por config

**Estado:** piloto (1 execução; o artigo exige ≥3). **Warm** (drop_caches negado; modelo de 25 GB cabe nos 31 GB de RAM — NÃO é regime disco-limitado).

## Máquina e build
- Pod `moe-baseline2` (apagado): RTX 2000 Ada 16 GB, Secure, EU-RO-1, 60 GB overlay, 31 GB RAM, 6 vCPU. Ubuntu 22.04, CUDA 12.4. Custo sessão: ~US$ 0,25.
- llama.cpp `moe-predictive` clonado `--depth 1` após o push de `fe297be`; **verificado: nenhum dos 4 commits toca `src/ ggml/ common/ include/`** — o binário equivale ao upstream nessa base para inferência. Build `cmake -DGGML_CUDA=ON ... && cmake --build --target llama-cli -j6` (~40 min).
- Modelo: `Qwen3-30B-A3B-Q6_K.gguf` (25.092.531.712 bytes = 25,09 GB, repo oficial Qwen, tamanho conferido; **Q6, não o Q4 do handoff — não misturar**).

## Comando (handoff Passo 4, adaptado: Q6, paths do pod, `-t 6`, `+ -lv 4` p/ hit rate)
A sem cache; B cache 2048/4096/5120 MiB; C 5120 + cpu-share 0.5. Prompt do handoff, `-n 256`, `--temp 0`, `--perf`, `-ngl 99 -cmoe`.

## Resultados
| Config | Prompt t/s | Generation t/s | Hit rate (decode) | Uploaded |
|---|---|---|---|---|
| A sem cache | 46,3 | **27,7** | — | — |
| B 2048 MiB | 18,0 | 10,3 | 47,18% | 193 GB |
| B 4096 MiB | 19,0 | 15,6 | 68,40% | 116 GB |
| B 5120 MiB | 19,5 | 19,2 | 75,83% | 88 GB |
| C 5120+share05 | 27,7 | 24,1 | 76,57% (11k no CPU) | 44 GB |

## Leitura
Cache reativo **piora** no warm: overhead de LRU sem gargalo de disco para esconder (host lê do page cache). CPU-share recupera (24,1 vs 19,2) ao trocar metade dos uploads por cálculo na CPU, mas **não bate o sem-cache (27,7)**. O ganho de cache/prefetch só aparece com host lento — valida o foco do D15 no regime AirLLM.

## Limites
- 1 execução/config; warm; modelo cabe na RAM; Q6 ≠ Q4; 256 tokens; prompt único.
- Brutos: `t1_*.txt` (comando, `Generation:` e `llama_moe_cache:` por ubatch; prefill ubatch>8 tem hit ~1-6% como esperado).
