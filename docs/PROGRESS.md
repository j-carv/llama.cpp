# PROGRESS — Motor de Inferência MoE Preditivo (llama.cpp)

Track de trabalho, atualizado a cada passo relevante. Ideia completa em [`PLANO-motor-moe-preditivo.md`](PLANO-motor-moe-preditivo.md).

> **Teste na máquina de casa (RTX 3050): [`handoff.md`](handoff.md).**
>
> **Registro completo (métricas, dados, hipóteses, decisões, ambiente, diário de experimentos): [`airllm-integration/`](airllm-integration/README.md).** Este arquivo é o diário curto; em caso de divergência vale a pasta `airllm-integration/` (o `METRICS.md` de lá é gerado dos dados).

**Objetivo:** motor de inferência derivado do llama.cpp para rodar modelos MoE em hardware modesto — prever quais experts carregar antes de precisar (*router lens* cross-layer + cache preditivo de experts, em vez do LRU reativo atual).

**Máquinas:**
- **Dev (codamos aqui):** Dell i7-1355U, 16 GB RAM, **sem GPU** → build CPU-only.
- **Alvo final (testes/bench):** RTX 3050 8 GB VRAM + 16 GB RAM (CUDA).

---

## 2026-12-15 — M0: build + modelo + instrumentação

### Feito
- [x] Clonar fork `j-carv/llama.cpp` → `C:\Users\JoãoPedro\llama.cpp` (acessado via junction ASCII `C:\dev\llama`).
- [x] Plano de pesquisa → `docs/PLANO-motor-moe-preditivo.md`.
- [x] Mapear hooks do `moe-cache`.
- [x] `libllama.a` (core + `llama-moe-cache.cpp`) compilado com MinGW — OK.
- [x] Modelo de validação baixado e íntegro: `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` Q4_K_M (4.213.512.192 bytes) → `C:\dev\models\`.
- [x] Configure MSVC (`C:\dev\llama\build-msvc`): OpenMP + AVX2/FMA/F16C detectados.

### Bloqueios de build e correções
1. **Caminho não-ASCII** (`JoãoPedro`): MinGW/CMake geravam `#include` quebrados nos Unity builds. → junction ASCII `C:\dev\llama` → repo.
2. **`CreateFile2` & cia** (cpp-httplib) não declaradas no MinGW. → `_WIN32_WINNT=0x0A00` (testado isolado antes).
3. **`httplib.h` exige `_WIN32_WINNT >= 0x0A00` em toda TU que o inclua.** → define `PUBLIC` em `vendor/cpp-httplib/CMakeLists.txt` e `cpp-httplib` linkado `PUBLIC` em `common/CMakeLists.txt`. (`llama-cli` linka `llama-server-impl` → `server-context`, por isso o server entra no build.)
4. **Link do MinGW falha** (`ld: cannot find -lkernel32 / -lgcc / crtend.o ...`): todo o código compilou, mas o toolchain WinLibs está instalado em `C:\Users\JoãoPedro\AppData\...` (caminho com "ã"), e o `ld` não resolve as libs a partir dele. Hipótese de causa (encoding do caminho) coerente com os erros anteriores; **não testei** o junction do toolchain. → **Trocado para MSVC BuildTools** (`C:\Program Files (x86)\...\BuildTools`, caminho ASCII, cl 14.44, SDK 10.0.26100.0).
   - Scripts: `C:\dev\msvc_configure.bat`, `C:\dev\msvc_build.bat` (carregam `vcvars64`).
   - Na shell git-bash daqui: usar `cmd.exe /c "C:\dev\x.bat"` (o `//c` não funciona, conversão MSYS desligada).

### Achados sobre o `moe-cache` (src/llama-moe-cache.cpp)
- **Já existe** contagem de hit/miss agregada: `struct stats {hits, misses, cpu, bytes}` (l.1045) em `stats_small` (ubatch ≤ 8), `stats_large`, `stats_copy`; `log_stats()` (l.2356) imprime hit rate.
- No `copy` (l.2016–2076), por camada `il`: `n_hit` vem de `g.lru.plan(il, ...)`; misses = `fills.size() + cpu.size()`. Hoje só soma no agregado.
- O cache é de **memória de device (GPU)**: no dev CPU-only não exercita o ganho de cache; aqui o foco é **roteamento** (quais experts por camada/token), que é a base do *router lens*.

### Build MSVC — resultado (verificado)
- [x] `build-msvc`: 196/196, 0 erros, `llama-cli.exe` gerado. `--version` → `1.1.1-dev, MSVC 19.44, Windows AMD64`.
- [x] **Sanidade:** OLMoE Q4_K_M em CPU responde "The capital of France is Paris." — **10,8 t/s** geração (CPU, 6 threads).
- Flags nesse fork: `-st/--single-turn` (não existe `-no-cnv`); `-cmoe`, `--moe-cache-mib` existem.

### Achado: o `moe-cache` não roda em CPU-only (verificado)
- `-cmoe --moe-cache-mib 512` → `failed to initialize the context: MoE cache requires a GPU backend`.
- Logo `LLAMA_MOE_CACHE_TRACE=<arq>` (trace binário `MCT1` com ids de experts por camada/lookup, `write_trace` l.1568) **só funciona na GPU** (3050). Também o patch de hit/miss por camada só pode ser **compilado** aqui, não exercitado.
- **Plano B (testável aqui):** ferramenta própria de captura via `cb_eval` → `examples/moe-route-probe`.

### Ferramenta nova: `llama-moe-route-probe` (`examples/moe-route-probe/`)
- Teacher-forced: processa um texto (sem amostragem) e grava por camada/token: `ffn_moe_topk`, `ffn_moe_logits`, `ffn_norm` (entrada do router), `ffn_inp`, `l_out` + `tokens.bin` + `meta.txt`.
- Todos os tokens como *output* (senão a última camada só guarda as linhas dos outputs). Checagem de cobertura: cada stream deve ter exatamente 1 linha/token.
- Env: `PROBE_OUT` (dir), `PROBE_MAX_TOKENS` (default 4096). Compilou de primeira (MSVC, 0 erros).
- Uso: `PROBE_OUT=C:/dev/probe_olmoe llama-moe-route-probe.exe -m <gguf> -f <texto> -t 6 -c 4096`.
- Build do alvo: `cmd.exe /c "C:\dev\msvc_target.bat llama-moe-route-probe"`.

### 1ª medição de router lens — OLMoE-1B-7B (64 experts, top-8), Q4_K_M, CPU (verificado)
Captura: 3000 tokens, teacher-forced, 16 camadas, tamanhos de arquivo exatos. **Correção:** o texto EN é o README inteiro + o início do `docs/build.md` (sem código; medido, ver `airllm-integration/data/corpus-coverage.txt`); o PT é as seções 0–4.1 do plano. Os dois são prosa técnica. Análise: `scripts/moe_route_analysis.py` (2936 tokens pontuados, a partir da posição 64).

- **Pipeline check passou:** top-k recomputado (`ffn_norm @ W`) == top-k gravado em 100% dos tokens nas 16 camadas; erro de logits ~1e-6; `rmsnorm(ffn_inp)*g` reproduz `ffn_norm` (~1e-6).
- **Router lens ℓ→ℓ+1, cobertura dos 8 experts reais** (acaso = 12,5%), média das camadas 1–15:

| proxy (hidden de ℓ) | @8 | @12 | @16 |
|---|---|---|---|
| A: `ffn_norm[ℓ]` direto | 0,828 | 0,933 | 0,965 |
| B: `rmsnorm(ffn_inp[ℓ])·g[ℓ+1]` | 0,827 | 0,934 | 0,965 |
| **C: `rmsnorm(l_out[ℓ])·g[ℓ+1]`** | **0,871** | **0,955** | **0,975** |

  - Pior par: 0→1 (C@8 = 0,646); melhores: 11→12…13→14 (C@8 ≈ 0,94). Tokens com os 8 reais todos dentro do top-16 (C): 86,3%.
- **Baselines temporais (mesma camada, sem hidden state):** token anterior → 0,465 (8 experts); janela 4 → 0,723 (18/64); janela 16 → 0,917 (33/64); janela 64 → 0,985 (46,5/64, i.e. ~73% de todos os experts — cobertura alta porque o conjunto é quase tudo).
- **União lens@8 (C) + token anterior:** 0,925 com 12,5 experts — **não supera** o lens puro com m=12 (0,955). Ou seja, o token anterior não agrega sobre o lens aqui.

**Limites (o que isso NÃO prova):**
- É cobertura da *predição* um passo (1 camada) à frente — **não** é hit rate de cache nem tok/s. Se 1 camada de antecedência basta para esconder a transferência é questão de hardware, **ainda não medida** (estimativa grosseira para Qwen3-30B-A3B na 3050: transferir ~31 MB/camada ≈ 2–3 ms vs ~1 ms de compute por camada → provavelmente precisa de lookahead > 1 camada, que degrada a acurácia; testar ℓ→ℓ+2, ℓ+3).
- Um modelo (OLMoE, 64 experts), um texto, prefill (não decode). Qwen3-30B-A3B tem 128 experts: número do alvo pode ser diferente.
- Camada 0 não tem camada anterior para o lens.

**2ª captura, outro domínio (PT-BR, `docs/PLANO-motor-moe-preditivo.md`, 3000 tokens) — verificado:** pipeline check passou de novo (top-k idêntico, erro ~1e-6). Replica o 1º texto: proxy C @8 = **0,877** (vs 0,871), @12 = 0,961 (vs 0,955), @16 = 0,979; tokens com os 8 reais dentro do top-16 = 0,884 (vs 0,863). Token anterior = 0,412; lens@8 ∪ token anterior = 0,929 com 12,9 experts (de novo sem ganho sobre lens@12). A diferença entre os dois textos (~0,006 em C@8) é pequena, mas são só 2 amostras de um modelo.

### Lookahead > 1 camada (ℓ→ℓ+d) — OLMoE, mesmos 2 textos (verificado)
Hidden de ℓ passado pelo router de ℓ+d (`scripts/moe_route_analysis.py`, passo 4, `--max-dist`). A linha d=1 reproduz exatamente a tabela anterior. Cobertura dos 8 experts reais (acaso = 12,5%), proxy C, média das camadas de origem que têm ℓ+d:

| d | C@8 EN / PT | C@12 EN / PT | C@16 EN / PT | tokens com os 8 dentro do top-16 EN / PT |
|---|---|---|---|---|
| 1 | 0,871 / 0,877 | 0,955 / 0,961 | 0,975 / 0,979 | 0,863 / 0,884 |
| 2 | 0,794 / 0,783 | 0,906 / 0,903 | 0,947 / 0,947 | 0,714 / 0,721 |
| 3 | 0,734 / 0,705 | 0,856 / 0,833 | 0,912 / 0,896 | 0,576 / 0,538 |
| 4 | 0,690 / 0,649 | 0,816 / 0,776 | 0,879 / 0,848 | 0,470 / 0,407 |

- A precisão cai **gradualmente**: C@8 perde ~8 pontos de d=1→2 (EN 7,7 / PT 9,4), ~6 de 2→3 (6,0 / 7,8) e ~5 de 3→4 (4,4 / 5,6), sem colapso até d=4 (ainda ~5× o acaso).
- Camadas de origem iniciais (ℓ=0–4) são as piores em qualquer d (ex. EN, ℓ=0: 0,646 / 0,626 / 0,557 / 0,492); as do meio/fim aguentam melhor (ℓ=8–11 com d=2: 0,83–0,87).
- Proxy C continua melhor que A e B em todo d; A e B ficam praticamente iguais entre si.
- **Não responde** se d=2/3 basta: isso depende do tempo de transferência × compute por camada na 3050 (não medido) e de quantos dos preditos já estão no cache. Ver próximo passo (simulação de cache).

### Simulação de cache + prefetch por router lens — OLMoE, mesmos 2 textos (verificado)
`scripts/moe_cache_sim.py`: tokens reexecutados em ordem; LRU por camada com C slots; após a camada ℓ, carrega no cache da camada ℓ+d os top-m experts previstos pelo lens (proxy C). **Mede acertos de demanda e nº de transferências, NÃO tempo** (assume que o prefetch termina antes do uso). As camadas 0..d−1 não recebem prefetch (rodam como LRU puro).

**Autotestes (exatos):** LRU com C=8 reproduz a cobertura do token anterior medida de forma independente (EN 0,465360 = 0,465360; PT 0,412453 = 0,412453); prefetch com o conjunto verdadeiro dá 100,0000% de hit.

C = 16 slots/camada (25% dos 64 experts), m = 8 (= n_expert_used). Valores EN (PT). "Stalls" = misses de demanda por camada-token (carga síncrona); "transferências" = stalls + prefetch carregado:

| d | hit de demanda, camadas ≥ d | LRU puro, mesmas camadas | stalls | stalls LRU | transferências | transf. LRU | hit, todas as camadas |
|---|---|---|---|---|---|---|---|
| 1 | 0,938 (0,939) | 0,689 (0,594) | 0,50 (0,49) | 2,49 (3,25) | 3,32 (4,06) | 2,49 (3,25) | 0,911 (0,910) |
| 2 | 0,905 (0,892) | 0,703 (0,600) | 0,76 (0,86) | 2,38 (3,20) | 3,61 (4,59) | 2,38 (3,20) | 0,854 (0,841) |
| 3 | 0,880 (0,854) | 0,711 (0,602) | 0,96 (1,17) | 2,31 (3,19) | 3,92 (5,13) | 2,31 (3,19) | 0,814 (0,791) |
| 4 | 0,864 (0,828) | 0,717 (0,605) | 1,09 (1,37) | 2,26 (3,16) | 4,13 (5,49) | 2,26 (3,16) | 0,788 (0,754) |

- **Leitura:** com 25% dos experts em cache, o prefetch por lens tira ~80% (d=1) a ~68% (d=2) dos stalls do LRU no EN (85% / 73% no PT) e ainda ~52–57% em d=4. Hit de demanda em **todas** as camadas ≥ 80% até d=2 nos dois textos (d=3 só no EN).
- **Custo:** +25% a +52% de transferências sobre o LRU em d=1–2 (m=8; EN +33% / +52%, PT +25% / +43%). m=12 e m=16 compram poucos pontos de hit por muito mais banda (C=16, d=2, EN: m=8→12 = +3,4 pts de hit por +55% de transferências, 3,61→5,60; m=16: 8,14 transferências, 3,4× o LRU). **m = n_expert_used é o ponto eficiente.** Prefetch usado: 73% (m=8, d=2) vs 55% (m=12).
- **Escala em bytes** (1 expert = 3,89 MiB no OLMoE Q4_K_M): C=16, d=2, m=8, EN, 14 camadas com prefetch → ~197 MiB/token de transferência (LRU: ~130 MiB) e ~10,6 experts no caminho crítico (LRU: ~33). Se o link for o gargalo, os bytes a mais **pioram** a coisa em vez de ajudar: o benefício depende de banda × compute por token, que **só dá para medir na 3050**.
- Cache maior reduz o ganho: C=32 (50%) → LRU já em 0,909 (d=2, EN) e lens m=8 em 0,968.
- O texto PT tem LRU pior (0,59 vs 0,69 em C=16): roteamento menos repetitivo; o prefetch ajuda mais em termos relativos e custa mais transferências.

**Limites:** OLMoE ≠ alvo; 2 textos; ordem de decode do texto fixo (não gerado pelo próprio modelo); LRU puro como política (sem LFU/LRFU do moe-cache real); tempo ideal.

### Políticas de prefetch com tamanho variável (verificado; detalhes em `airllm-integration/`)
`scripts/moe_prefetch_policy.py`: o lens é achatado (prob. média 0,42 nos top-8), então a confiança é um sinal fraco. Por limiar de probabilidade (`theta`), o prefetch tem 5–17% menos stalls que um `fixed m` com as mesmas transferências (C=16, d=2, `theta 0.03` ≈ 6,3 experts: stalls 0,98 / transferências 2,98 no EN; 1,17 / 3,96 no PT), mas por massa acumulada (`tau`) nunca é melhor que `fixed m` (0 de 84 pontos). Ganho **modesto**; não muda a conclusão de que a viabilidade depende da banda real (só medível na 3050). `fixed 8` continua um bom ponto de operação.

### Cold start e adapter online (verificado; detalhes em `airllm-integration/`)
- **Publicado:** branch `moe-predictive` no fork (commit/push autorizados). Corpus byte-exato (`.gitattributes`).
- **Embedding como sinal de cold start (H10):** validado exatamente contra o `attn_norm-0` do llama.cpp (erro 6e-8). Router no embedding: camada 0 = 0,180 / 0,197 @8 (acaso 0,125): fraco. Histórico do mesmo token (não zero-shot): 0,620 / 0,518 nos tokens já vistos. Sugere uma tabela token→experts (H13, não testada).
- **Adapter online do lens (H3):** ridge treinado nos primeiros tokens do fluxo: +0,038/+0,052 (d=1), +0,044/+0,078 (d=2), +0,062/+0,117 (d=3) de cobertura @8; d=2: 0,797→0,842 (EN), 0,780→0,858 (PT). ~Metade do ganho é só popularidade (viés por expert). Não chega a 90% em d=2 com 8 candidatos.

### Próximos passos
- [x] 2ª captura em outro domínio (PT-BR) — feito, acima.
- [x] Lookahead > 1 camada (ℓ→ℓ+2, ℓ→ℓ+3, ℓ→ℓ+4) — feito, acima.
- [x] Simular cache + prefetch offline nos traces — feito, acima.
- [ ] Política que **não** evicta o que o token atual ainda precisa e prefetch adaptativo (m por confiança do lens; o top-8 de baixa margem vs alta margem) — pode cortar transferências sem perder hit.
- [ ] Predição para as camadas 0–1 (sem lens ou com lens fraco): token/embedding como sinal.
- [ ] Captura em **decode** (geração token a token) em vez de só prefill.
- [ ] Modelo com 128 experts (Qwen3-30B-A3B) — não cabe confortável em 16 GB RAM do dev; avaliar quant menor ou fazer na máquina de casa.
- [ ] Patch: contadores por camada no `moe-cache` (compilar aqui, rodar só na 3050).
- [ ] (Casa, RTX 3050) cache **preditivo** + benchmark tok/s; usar `LLAMA_MOE_CACHE_TRACE` lá.
- [ ] Ressalva a manter: OLMoE (64 experts, top-8) ≠ Qwen3-30B-A3B (128 experts, top-8) — números do OLMoE **não** são o resultado do alvo.
