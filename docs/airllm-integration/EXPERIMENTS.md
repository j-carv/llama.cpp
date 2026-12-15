# Diário de experimentos (cronológico)

Todos em **2026-12-15**, na máquina de dev (Dell i7-1355U, CPU-only), salvo indicação. Cada entrada: o que se fez, comando, resultado **medido**, onde estão os dados. Métricas completas: `METRICS.md`. Hipóteses afetadas: `HYPOTHESES.md`.
Paths abaixo usam o junction ASCII `C:\dev\llama` (ver `ENVIRONMENT.md`).

---

## E00. Levantamento do ambiente e do repo
- Hardware lido por PowerShell (`Get-CimInstance`): Dell Inspiron 15 3530, i7-1355U, ~15,7 GB, Intel UHD, sem `nvidia-smi`. (`wmic` não existe no Windows 11 daqui.)
- **Erro inicial:** tratei essa máquina como alvo ("CPU-only, 16 GB é o teto"). O usuário corrigiu: é a máquina de **trabalho**; o alvo é a de casa (RTX 3050 **8 GB** + 16 GB RAM, valores informados, não verificados). O plano (§6) foi corrigido.
- Clone shallow de `https://github.com/j-carv/llama.cpp.git` em `C:\Users\JoãoPedro\llama.cpp` (5232 arquivos); commit `4530d1c`.
- Toolchain presente: git 2.56.1, cmake 4.3.2, MinGW WinLibs (via winget), VS2022 BuildTools.

## E01. Mapeamento do `moe-cache` (leitura de código)
- Cadeia: `llm_graph_context::build_moe_ffn` → `argsort_top_k` → `moe_cache->build_lookup` (`src/llama-moe-cache.cpp:2412`) → `build_experts` (2541) → `copy` (2567; implementação em 1956) → `upload_experts` (2575).
- `build_lookup` só **constrói o grafo**; o hit/miss real acontece no callback `copy` (`slot_map`: slot ≥ 0 = hit, −1 = miss).
- **Já existe** contagem agregada: `struct stats {hits, misses, cpu, bytes}` (l.1045) em `stats_small` (ubatch ≤ 8), `stats_large`, `stats_copy`; `log_stats()` (l.2356) imprime hit rate. No `copy` (l.2016–2076), por camada `il`: `n_hit` vem de `g.lru.plan(il,…)`, misses = `fills.size()+cpu.size()`; só soma no agregado. **Falta granularidade por camada.**
- Trace nativo: `LLAMA_MOE_CACHE_TRACE=<arq>` grava `MCT1` (cabeçalho + por lookup: `i32 camada, experts/token, n_ids, ids`) via `write_trace` (l.1568).
- Flags (docs/moe-cache.md): `-cmoe`, `-ncmoe`, `--moe-cache-mib N`, `--moe-cache-cpu-share F`, `-lm`; `scripts/moe-cache-tune.py`.
- Política atual: LRU/LRFU, **reativa**. A delta do projeto é torná-la preditiva (PLANO §8.3).

## E02. Build com MinGW: falhou no link (diário dos obstáculos)
Em ordem; cada um **diagnosticado por evidência do log**:
1. `cmake -A x64` com Ninja: o Ninja não aceita `-A`. → `-G Ninja -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++`.
2. `fatal error: C:/Users/Jo?oPedro/llama.cpp/src/models/zaya1.cpp: Unknown error`: o "ã" do caminho corrompe os `#include` dos Unity builds. → junction `C:\dev\llama`.
3. `FAILED: [code=1]` em `unity_3/4/5` **sem** `error:`: eram compilações mortas pelo meu `timeout 60`. **Diagnóstico errado antes disso:** suspeitei de OOM com `-j 6` e ~0,6 GB de RAM livre; não era (build limpo com `-j 4` passou sem erros).
4. `'::CreateFile2' has not been declared` (cpp-httplib): testei isolado que `-D_WIN32_WINNT=0x0A00` resolve (`g++ -c` de 7 linhas) antes de tocar o CMake; patch `PRIVATE`.
5. `httplib.h:16: #error "cpp-httplib doesn't support Windows 8 or lower"` em `arg.cpp`: o define precisava ser `PUBLIC`; e o `server-context` (puxado porque `llama-cli` linka `llama-server-impl`) só recebe se `llama-common` linkar `cpp-httplib` como `PUBLIC`.
6. **Link:** `ld: cannot find -lkernel32/-lgcc/…/crtend.o`: o toolchain WinLibs está sob `C:\Users\JoãoPedro\…` (causa **inferida**).
- **Resultado:** `libllama.a` (10.384.870 B, com o `moe-cache`) linkou; `llama-cli.exe` **não**. → E03.

## E03. Build com MSVC: OK
```
cmd.exe /c "C:\dev\msvc_configure.bat"     # cmake -B build-msvc -G Ninja -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CCACHE=OFF
cmd.exe /c "C:\dev\msvc_build.bat"         # cmake --build build-msvc --target llama-cli -j 4
```
- Configure: OpenMP 2.0, AVX2+FMA+F16C (AVX512 não). Build: **196/196, 0 erros**. `llama-cli.exe --version` → `1.1.1-dev (build 0, commit unknown)`, `built with MSVC 19.44.35230.0 for Windows AMD64`.
- Primeira tentativa `cmd //c` abriu um prompt interativo sem rodar o `.bat` (conversão MSYS desligada) → `cmd.exe /c`.

## E04. Sanidade do `llama-cli` em CPU
```
./llama-cli.exe -m C:/dev/models/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf -p "The capital of France is" -n 40 -t 6 -st --simple-io --perf --temp 0 < /dev/null
```
→ "The capital of France is Paris." `[ Prompt: 9.0 t/s | Generation: 10.8 t/s ]`. (`-no-cnv` não existe: `error: invalid argument: -no-cnv`.) Modelo: ver `ENVIRONMENT.md` §4 (SHA256 verificado).

## E05. `moe-cache` em CPU: falha (esperada, agora confirmada)
```
LLAMA_MOE_CACHE_TRACE=C:/dev/trace_test.bin ./llama-cli.exe -m <gguf> -p "…" -n 20 -t 6 -st --simple-io --temp 0 -cmoe --moe-cache-mib 512 -v
```
→ `failed to initialize the context: MoE cache requires a GPU backend`; nenhum arquivo de trace. **Consequência (D5):** captura própria.

## E06. Ferramenta `llama-moe-route-probe`
- `examples/moe-route-probe/{moe-route-probe.cpp,CMakeLists.txt}` + `add_subdirectory` em `examples/CMakeLists.txt`. Molde: `examples/eval-callback`.
- `params.cb_eval` com `ask=true` → `true` só para `ffn_moe_topk-N`, `ffn_moe_logits-N`, `ffn_norm-N`, `ffn_inp-N`, `l_out-N` (nome exato; sufixo `(copy)` é outro tensor); `ask=false` → grava e continua. `ffn_moe_topk` é uma *view* não contígua: leitura linha a linha com `nb[1]`.
- Todos os tokens com `output=true` (`common_batch::add(tok, pos, 0, true)`), senão a última camada é podada às linhas dos outputs.
- Checagem de cobertura no final: cada stream = exatamente 1 linha/token; `meta.txt` e `tokens.bin`.
- Build: `cmd.exe /c "C:\dev\msvc_target.bat llama-moe-route-probe"`: compilou de primeira.

## E07. Captura EN
```
{ head -c 9000 README.md; echo; echo; head -c 9000 docs/build.md; echo; echo; head -c 7000 src/llama-sampler.cpp; echo; echo; head -c 6000 docs/moe-cache.md; } > C:/dev/corpus1.txt   # 27.461 B
PROBE_OUT=C:/dev/probe_olmoe PROBE_MAX_TOKENS=3000 ./llama-moe-route-probe.exe -m <gguf> -f C:/dev/corpus1.txt -t 6 -c 4096
```
- Corpus: 8660 tokens; usados os **primeiros 3000**. 80 arquivos (16 camadas × 5 tensores), 1,2 GB. Tamanhos exatos conferidos (topk 96.000 B = 3000×8×4; logits 768.000 B; hidden 24.576.000 B). Duração 2 min 49 s.
- **Correção (E13):** esses 3000 tokens são o **README inteiro (2414 tokens) + ~586 tokens do início do `docs/build.md`**: **sem código**. Eu os havia descrito como "docs EN + código": incorreto.

## E08. Análise EN (`scripts/moe_route_analysis.py`, passos 0–3)
```
python -I scripts/moe_route_analysis.py --probe C:/dev/probe_olmoe --gguf <gguf> --gguf-py C:/dev/llama/gguf-py
```
- **Passo 0 (gate):** `ffn_norm @ W` (router do GGUF, F32) reproduz os logits gravados (erro máx 7,15e-06) e o **top-k idêntico em 100% dos tokens nas 16 camadas**; `rmsnorm(ffn_inp)·g` reproduz `ffn_norm` (7,63e-06). O script termina com exit 2 se a fração cair abaixo de 0,99.
- Passo 1 (lens ℓ→ℓ+1, proxies A/B/C), passo 2 (baselines temporais), passo 3 (lens ∪ token anterior): `METRICS.md` §2–3.
- Corte de pontuação: tokens ≥ 64 (aquecimento das janelas); mesmos tokens para todos os métodos.

## E09. Captura e análise PT
- Mesma captura sobre `docs/PLANO-motor-moe-preditivo.md` (29.214 B, 10.449 tokens no total; usados os primeiros 3000 = ~30% do documento = **seções 0 a 4.1**). Duração 1 min 30 s. Pipeline check passou de novo (top-k idêntico; erro de logits 5,72e-06).
- Resultado qualitativo: replica o EN (`METRICS.md` §2).

## E10. Lookahead ℓ→ℓ+d, d = 1..4 (passo 4 da análise)
- Hidden de ℓ pelo router de ℓ+d (com o `rmsnorm` de ℓ+d nos proxies B e C). A linha d=1 **reproduz exatamente** o passo 1 (verificação cruzada interna). Resultado e matriz por camada de origem: `METRICS.md` §4.
- Uma afirmação minha foi **corrigida**: escrevi "~7–8 pontos por camada" quando a queda é de ~8, ~6 e ~5 (desacelera).

## E11. Simulação de cache LRU + prefetch (`scripts/moe_cache_sim.py`)
```
python -I scripts/moe_cache_sim.py --probe C:/dev/probe_olmoe --gguf <gguf> --gguf-py C:/dev/llama/gguf-py     # grade: C∈{12,16,24,32}, d∈{1..4}, m∈{8,12,16}
```
- **Autotestes (exatos, gate):** (1) LRU com C=8=K reproduz a cobertura do "token anterior" calculada de forma independente: EN 0,465360 = 0,465360, PT 0,412453 = 0,412453. (2) Prefetch com o conjunto verdadeiro (d=2, C=16) dá 1,000000 de hit.
- Modelo: LRU por camada; após a camada ℓ, prefetch dos top-m do lens para o cache de ℓ+d; camadas < d sem prefetch; conta-se a partir do token 64. **Contagens, não tempo.**
- Resultados: `METRICS.md` §5. Erro corrigido no registro: a faixa de custo de transferências era "+33–50%"; o certo é **+25% a +52%** (EN +33%/+52%, PT +25%/+43% em d=1/2, m=8, C=16).
- Escala em bytes: 1 expert = 3,89 MiB (lido do GGUF).

## E12. Políticas de prefetch com tamanho variável (`scripts/moe_prefetch_policy.py`)
```
python -I scripts/moe_prefetch_policy.py --probe C:/dev/probe_olmoe --gguf <gguf> --gguf-py C:/dev/llama/gguf-py   # C∈{16,24}, d∈{1,2,3}; fixed{2,4,6,8,10,12,16}, theta{.003…0.08}, tau{.3…0.9}
```
- **Verificação cruzada:** o ponto "fixed 8" (C=16, d=2) reproduz **idêntico** o `moe_cache_sim.py` (hit 0,905, stalls 0,76, transferências 3,61, usado 0,728, hit total 0,854).
- Lens achatado: prob. média nos top-8 = 0,416 (EN) / 0,411 (PT); no top-1 = 0,107 / 0,101.
- Resultado: `theta` ganha 5–17% de stalls sobre `fixed m` no mesmo custo (23/48 pontos EN, 24/48 PT com ganho > 0,005); `tau` **nunca** melhor (0/84). `METRICS.md` §6; H6.
- Gate de segurança: `C ≥ --m-max` (um prefetch não pode evictar o que acabou de carregar).

## E13. Cobertura real dos corpora (correção de uma descrição minha)
```
python -I -X utf8 docs/airllm-integration/tools/coverage_tokens.py > docs/airllm-integration/data/corpus-coverage.txt     # usa llama-tokenize (alvo compilado para isso)
```
- EN: 8661 tokens no corpus (a captura contou 8660); 3000 tokens = primeiros ~8283 B (30,2%); README = 2414 tokens, `build.md` = 2660, `llama-sampler.cpp` = 2238, `moe-cache.md` = 1344.
- PT: 10.449 tokens; 3000 = primeiros ~8895 B (30,4%), headings até "4.1 Similaridade de pesos…".
- **Consequência:** os dois conjuntos são **prosa técnica**; "domínios diferentes" era exagero (foi inglês × português). Generalização para código/chat/matemática **não testada**.

## E14. Este registro
- `scripts/moe_docs.py save` (dados pequenos) e `report` (`METRICS.md`). Round-trip verificado: `topk.npy` idêntico aos 16 `.bin` e `tokens.npy` ao `tokens.bin`, nos dois conjuntos.
- SHA256 do modelo calculado localmente = o publicado pelo Hugging Face.
- Python real 3.14.6 (eu havia anotado 3.14.9 do cabeçalho do sistema; corrigido).

## E15. Validação do embedding offline (pré-requisito do cold start)
- **Beco sem saída:** tentei capturar `inp_embd` (probe estendido): 0 camadas capturadas. Lendo `llama-graph.cpp:2854–2984`: `inp_embd` (l.2884) só nomeia o *placeholder de entrada* do caminho de embeddings crus; o embedding de tokens é `embd0 = ggml_get_rows(tok_embd, tokens)` (l.2898), **sem nome**, e o resultado final sai de `ggml_build_forward_select`. Removi esse caso especial da ferramenta.
- **Solução:** `attn_norm-0` = `rmsnorm(embedding)·g` (olmoe.cpp:78) e o lens só precisa de `rmsnorm(embedding)`. A ferramenta ganhou `PROBE_KINDS` (lista de tipos; `attn_norm` só sob pedido, para não somar ~400 MB por captura). Padrão inalterado: regressão com 64 tokens = 82 arquivos (80 + `tokens.bin` + `meta.txt`), 0 `attn_norm`.
```
PROBE_KINDS=attn_norm PROBE_OUT=C:/dev/probe_embd_check PROBE_MAX_TOKENS=200 ./llama-moe-route-probe.exe -m <gguf> -f C:/dev/corpus1.txt -t 6 -c 4096
python -I -X utf8 scripts/moe_check_embedding.py --probe C:/dev/probe_embd_check --gguf <gguf> --gguf-py gguf-py
```
- **Resultado (gate):** `token_embd.weight` é Q4_K; `max |rmsnorm(embedding dequantizado)·g − attn_norm-0 gravado| = 5,96e-08` (relativo 9,2e-08; tolerância aceita 1e-4). Saída em `data/embedding-check.txt`.
- Erro meu no caminho: `moe_check_embedding.py` chamou `read_meta` com o caminho do arquivo em vez do diretório da captura (falhou na 1ª execução; corrigido).

## E16. Cold start: router das camadas 0–3 sobre o embedding (H10)
```
python -I -X utf8 scripts/moe_cold_start.py --probe C:/dev/probe_olmoe --gguf <gguf> --gguf-py gguf-py     # idem probe_olmoe_pt
```
- Compara: `emb` (zero-shot), `prev` (lens de ℓ−1, d=1), `hist` (mesmo token, última vez: **não** zero-shot) e `mix`. 1ª ocorrência do token no fluxo: 24,8% (EN) / 29,3% (PT) dos tokens pontuados.
- Resultado e interpretação: `HYPOTHESES.md` H10, `METRICS.md` §7. Em uma linha: o embedding sozinho é fraco na camada 0 (@8 = 0,180 / 0,197, acaso 0,125); o histórico por token é forte (0,620 / 0,518 nos já vistos). Disso nasce H13.

## E17. Adapter online do lens (H3)
```
python -I -X utf8 scripts/moe_lens_adapter.py --probe C:/dev/probe_olmoe --gguf <gguf> --gguf-py gguf-py      # idem probe_olmoe_pt; ~35 s cada
```
- Treino: tokens pontuados `[64, 64+T)`, T ∈ {256, 512, 1000}; teste: tokens ≥ 1100 (mesmos para todo método); d ∈ {1,2,3}; 42 pares (ℓ→ℓ+d). Força do ridge por hold-out (80/20) dentro da janela de treino.
- Resultado: `HYPOTHESES.md` H3, `METRICS.md` §8. O `raw@8` aqui (EN d=1: 0,874) difere de 0,871 do §2 porque o conjunto de tokens avaliados é outro (≥1100 em vez de ≥64): não é discrepância.

## E18. Publicação no fork
- Branch `moe-predictive` criada a partir de `master` (`4530d1c`), commits separados e revisáveis: (1) fixes de MinGW do `cpp-httplib` (isolados, descartáveis); (2) `llama-moe-route-probe`; (3) scripts de análise/simulação/registro; (4) documentação. Autorizado pelo usuário (commit e push).
- 1º push (`19a0791`) levou o corpus EN **já normalizado para LF (26.882 B, original 27.461)**; o commit `14d1167` (`.gitattributes` + `git add --renormalize`) corrigiu e foi publicado no 2º push. Quem fizer checkout de `19a0791` isolado terá o corpus errado; do `14d1167` em diante está byte-exato (verificado: 27.461 / 29.214 no HEAD).
- 2º push (`19a0791..6b6ba3d`): `git ls-remote` do remoto = `git rev-parse HEAD` local = `6b6ba3d8559189931efb8ead8f3bd6b30e656801`; 0 arquivos pendentes. Sem push forçado; `master` intocada.
- **Erro de processo meu (corrigido antes de publicar):** redigi as tabelas de H10 e os números de E18 a partir de chamadas cuja saída eu ainda **não tinha lido** (só o caminho do arquivo foi devolvido). Conferi depois contra `cold_start.json`, `git` e `tr -cd '\r'`: todos os valores batiam, mas a ordem estava errada. Regra: ler a saída antes de escrever o número.
- Descobertas do commit: os 3 `.bat` de `tools/` eram **ignorados pelo `.gitignore`** (adicionados com `git add -f`); o corpus EN (579 CR, vindo de arquivos CRLF do Windows) teria sido normalizado para LF pelo git → `data/*/corpus.txt -text` em `docs/airllm-integration/.gitattributes`; bytes no commit = originais (27.461 e 29.214).

---

## Registro de erros meus, correções e becos

| # | O que aconteceu | Correção |
|---|---|---|
| 1 | Tratei a máquina de trabalho como o alvo | Usuário corrigiu; plano §6 ajustado |
| 2 | Suspeitei OOM nas falhas do MinGW | Eram (a) caminho acentuado e (b) meu próprio `timeout` matando compilações |
| 3 | Patch `PRIVATE` do `_WIN32_WINNT` | Precisava `PUBLIC` e propagar pelo link do `llama-common` |
| 4 | "Docs EN + código" para o texto EN | README + início do `build.md`; sem código (E13) |
| 5 | "~7–8 pontos por camada" no lookahead | ~8, ~6, ~5; desacelera (E10) |
| 6 | "+33–50% de transferências" | +25% a +52% (E11) |
| 7 | "`tau` pior em 84/84" | `tau` nunca melhor; empata perto de m=16 (E12) |
| 8 | Python 3.14.9 | 3.14.6 (E14) |
| 9 | Numeração do ledger de memória (`[26]` = paper do Fate) | A do ledger/plano vale: Fate = `[11]`, repo FATE = `[25]` |
| 10 | Comandos bloqueados em turnos disparados por notificação (`rm -rf`, `powershell -Command`) | Usar outro comando ou esperar turno do usuário |
| 11 | Supus que o grafo nomeasse o embedding de tokens como `inp_embd` | É só o placeholder do caminho de embeddings crus; usei `attn_norm-0` (E15) |
| 12 | `moe_check_embedding.py` passou o arquivo, não o diretório, ao `read_meta` | Corrigido na 1ª execução |
| 13 | Disse que os `.bat` estavam salvos em `tools/` | Estavam ignorados pelo `.gitignore`; adicionados com `git add -f` (E18) |
| 14 | `corpus.txt` normalizado de CRLF para LF pelo git | `.gitattributes` `-text` (E18) |
| 15 | Lista de ganho por camada do adapter: "camadas finais +0,01 a +0,05" | Só vale no EN; no PT vai a +0,09 (corrigido em H3) |
| 16 | Documentei números de uma saída que eu não tinha lido | Conferidos contra os JSONs/git antes do push (E18); regra na skill `moe-routing-experiments` |
| 17 | 1º push com o corpus EN normalizado para LF | `14d1167` corrige; commit `19a0791` isolado tem o corpus errado (E18) |
