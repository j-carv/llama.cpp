# Plano de Pesquisa e Engenharia — Motor de Inferência MoE Preditivo para llama.cpp

> **Derivado do llama.cpp** (fork: `j-carv/llama.cpp`, base `ggml-org/llama.cpp`, licença MIT).
> Objetivo: rodar modelos MoE grandes em hardware modesto **prevendo quais experts carregar antes de precisar**, sem treino, sem profiling offline, sem histórico de ativação — e **curar a lentidão do streaming tipo AirLLM**.
>
> Status: hipótese v2, groundeda em literatura (2023–2026) e no código real do llama.cpp. Nada aqui é resultado medido ainda — é o plano pra virar resultado.

---

## 0. Sumário executivo (a ideia em uma página)

**O problema.** Modelos MoE (Mixture-of-Experts) têm muitos parâmetros mas ativam só uma fração por token. Isso permite guardá-los fora da memória rápida (RAM/SSD) e carregar só os experts necessários. Mas **saber quais experts são necessários** chega tarde demais: o router só decide quando o hidden state da camada já existe. Sem previsão, o motor trava esperando o carregamento (é o caso AirLLM: 292 s/token).

**A ideia central.** O router de um MoE é um **mapa linear** (`logits = P·h`, top-k). Linearidade ⇒ **hidden states parecidos ativam os mesmos experts** [27]. Então dá pra **prever** os experts da camada seguinte aplicando o router congelado dela ao hidden state da camada atual — o **router lens** — que acerta **~83% sem nenhum treino** [17]. Esse palpite guía um **cache preditivo + prefetch**: mantém os experts quentes residentes e busca os frios antecipadamente, sobrepostos ao compute.

**A inovação (a delta).** O `moe-cache` do llama.cpp hoje é **reativo** (LRU: só cacheia o que já foi usado). Este projeto o torna **preditivo**: router lens + geometria de hidden state + calibração de confiança + alvo no **conjunto de janela** (não na rota exata por passo). Nenhum sistema de offloading em derivado do llama.cpp implementou router lens como predictor de produção.

**O alvo de hardware (corrigido).**
- **Máquina de casa (ALVO):** NVIDIA **RTX 3050 (assumimos 8 GB VRAM)** + **16 GB RAM** → backend **CUDA**. É onde se roda e se mede.
- **Máquina de trabalho (dev):** Dell Inspiron 15 3530, i7-1355U, 16 GB RAM, **sem GPU discreta** (Intel UHD) → **CPU-only**. Serve pra buildar/testar correctness, não pra benchmark.

**A aposta mensurável.** Router lens + geometria + confiança + janela, integrados ao `moe-cache` do llama.cpp, atingem **≥80% de prefetch hit zero-shot** no Qwen3-30B-A3B (classe 8 GB VRAM / 16 GB RAM), superando o cache reativo nativo e a heurística do FATE, **sem treino nem profiling** — e cobrindo o **cold start** (primeiro token / camada 0 / domínio novo), que nenhum sistema público resolve por predição.

---

## 1. A jornada da ideia (evolução — não perder nenhum passo)

A ideia amadureceu em várias correções. registrar todas:

1. **“Miniatura do MoE decide os experts.”** Ideia original: rodar uma versão pequena do modelo pra decidir quais experts chamar. *Correção:* o router já é minúsculo; o gargalo não é decidir, é **onde os pesos moram e o custo de movê-los**. E uma miniatura *separada* não prevê o routing de outro modelo (espaços de routing diferentes) [9].
2. **“Carregar uma pequena fração dos pesos pra decidir” (opção a).** *Refinamento:* a fração que importa é o **router da próxima camada** (linear, minúsculo) aplicado ao hidden state atual → **router lens**. Este é o “small fraction” original, agora correto.
3. **“Prever experts frios por espaço de pesos.”** *Correção dura:* similaridade de pesos FFN/espectral **não** prediz roteamento (ver §4.1). Sinal descartado pra *prever*; sobrevive só como opção arriscada pra *servir* expert frio.
4. **“Decision model (Julia/Jev) como preditor.”** *Correção:* decision models operam sobre **texto/JSON**, não sobre hidden state — ferramenta errada pra prever a rota de um MoE existente [32][36]. Mas o **padrão de saída** deles (probabilidade calibrada + confiança + opção “unsure/abstain”) é exatamente a **linguagem de confiança** do controlador de prefetch. Entram como camada de confiança, não como adivinho.
5. **“Proxy barato do hidden state.”** *Definido:* estados já disponíveis e baratos — camada anterior (cross-layer), token anterior (temporal), pré-attention. O router lens é o proxy cross-layer.
6. **“Rodar o DeepSeek 671B / Kimi K3 em hardware modesto.”** *Correção física:* cabe (AirLLM prova), mas a **velocidade é uma conta de banda** [51]. 671B/2.8T em 8–16 GB → streaming de SSD → ~0,3–0,6 tok/s (671B) ou 292 s/token (Kimi K3) [48]. **A classe usável é 30B-A3B**, não os gigantes.
7. **“Clonar o AirLLM e construir a cura.”** *Correção de base:* a cura (I/O eficiente + cache + predição) exige **I/O de baixo nível** → **llama.cpp (C++)**, não AirLLM (Python, 0,19 GB/s). Pega-se do AirLLM o **conceito** de streaming per-expert, implementado em C++.
8. **Hardware real.** A máquina detectada (Dell, sem GPU) é a de **trabalho**. O alvo é a de **casa: RTX 3050 + 16 GB RAM (CUDA)**. A narrativa “sem GPU / CPU-only” valia pra errado.

---

## 2. Insight central: router lens + geometria de activation space

**Fundamento teórico (comprovado).**
- O router é uma **linear map** `g = P·h`, `P ∈ R^{E×D}`; o top-k dos logits define o subconjunto de experts [27].
- **Prop. 1 de [27]:** similarity de hidden state é **necessária e suficiente** pra explicar similarity de uso de experts (quando a variância dos dados está concentrada nas top-r direções). Logo: **prever uso de expert = prever `h` (ou projetá-lo) e aplicar `P`** — sem precisar que o expert tenha sido ativado antes.
- Consequência: o problema de prever routing **reduz-se** a prever o hidden state (ou suas projeções no row space de `P`). O mapa `P` é exato e grátis.

**O sinal que funciona sem treino: router lens.**
- Aplicar o router **congelado** da camada `ℓ+1` ao hidden state que **entra** na camada `ℓ` acerta **~83% dos experts** da próxima camada (77–89% em 6 modelos), **sem treinar nada** [17].
- Funciona porque hidden states de camadas adjacentes são similares (mesma estrutura cross-layer que o Read-ME observou no Mixtral [15]).
- Já usado de forma dispersa (Mixtral-offloading [16]); **nenhum sistema de offloading em derivado do llama.cpp o implementou como predictor de produção.**

**Teto de previsibilidade (o chão honesto).**
- ~**90%** da ativação de expert é previsível pro **próximo token**; decai pra ~**18%** em 64 steps [17].
- **Janela:** o *conjunto* de experts usados numa janela de 64 tokens é **0,89–0,96** previsível — e é isso que um prefetcher precisa (o working set residente), não a rota exata de cada step.
- Preditor treinado recupera ~metade do teto (κ≈0,55, ~70% recall vs ~95% de um oracle) [17]. Router lens zero-shot dá ~83%.

---

## 3. Estado epistêmico: comprovado vs hipótese

| Afirmação | Status | Confiança |
|---|---|---|
| Router lens ~83% training-free | **Comprovado** [17] | alta |
| Router linear ⇒ hidden-state similarity determina uso | **Comprovado** [27] | alta |
| Peso/espectro **insustentável** pra prever routing | **Comprovado** [28][29][30] | alta |
| Teto ~90%/18%, janela 0,89–0,96 | **Comprovado** [17] | alta |
| Nenhum sistema faz zero-shot cold-start em 8 GB | **Comprovado** (catálogo exaustivo) | alta |
| FATE tem regressão de throughput documentada | **Comprovado** [25] | alta |
| AirLLM: 292 s/token, 3,72 GB VRAM (Kimi K3) | **Comprovado** [48] | alta |
| “Fitting resolvido, velocidade é conta de banda” | **Comprovado** [51] | alta |
| Alvo de hardware usável = classe 30B-A3B | **Comprovado** (orçamento) | alta |
| **Combinação router lens + geometria + confiança + janela ≥80% hit zero-shot no Qwen3-30B-A3B, superando FATE** | **HIPÓTESE** | a validar |
| Adapter online (H3) empurra ~83% → ~90%+ | **HIPÓTESE** | a validar |

**Ressalva de “zero-shot”:** significa **zero-treino + zero-histórico-de-ativação + zero-profiling-offline** — **não** “a partir do nada”. Ainda é preciso o hidden state atual (rodar o modelo até aquela camada). Ninguém prevê do vazio.

---

## 4. Becos fechados (o que NÃO funciona — e por quê)

### 4.1 Similaridade de pesos FFN/espectral pra prever routing — DESCARTADO
Três evidências independentes convergem:
1. **Geometria de pesos ≠ geometria de ativação:** ortogonalidade de pesos e de ativações **sem correlação** (r=−0,293, p=0,523); pesos quase ortogonais mas overlap funcional ~0,6 [28].
2. **Head espectral compartilhado e sintático:** experts compartilham componentes espectrais dominantes (similaridade 0,7–0,9), mas isso codifica features **genéricas/sintáticas**; a informação especialista vive na **tail** (~0,1) [29]. Weight similarity é dominada por componente **sem informação de roteamento**.
3. **Co-ativação é input-dependent:** métodos weight-only ignoram comportamento dependente do input [30].

→ **Veredito:** peso/espectro não prediz co-ativação. Usar só como opção arriscada pra **servir** (não prever) expert frio via surrogate de baixo rank.

### 4.2 “Zero-shot a partir do nada” — IMPOSSÍVEL
Routing depende do hidden state do token em cada camada, que só existe rodando o modelo até lá. Nenhuma primária suporta prever sem nenhum hidden state. O que se consegue: zero-treino, zero-histórico, zero-profiling (§3).

### 4.3 Decision model (Julia/Jev) como preditor da rota — FERRAMENTA ERRADA
Jev/Julia são *decision models* / “System One”: estado (texto/JSON) + perguntas tipadas → probabilidades calibradas [32][33][34]. Operam sobre **texto**, não sobre hidden state. O routing de um MoE é decidido pelo hidden state via mapa linear [27]. → **Não servem como adivinho da rota.** Mas o **padrão de saída** (probabilidade + confiança + “unsure/abstain”) é a **linguagem de confiança** do controlador de prefetch (§8.5). Precedente: o repo *jev-exploration* construiu um MoE cujo router é um gate calibrado estilo Jev [36]; e o llama.cpp já roda decision models (`/v1/systemone`, `Julia-1-GGUF`) [35] — a mecânica de “rodar um modelinho decisor junto” existe no ecossistema.

### 4.4 Rodar 671B / Kimi K3 (2,8T) em 8–16 GB — CABE, MAS NÃO É USÁVEL
- AirLLM roda Kimi K3 (2,8T) em **3,72 GB VRAM**, mas a **292 s/token** (disk-bound), checkpoint ~1,5 TB [48].
- 671B @Q4: não-expert ~8,9 GB (>8 GB VRAM); routed ~368 GB (só SSD); piso via SSD ~0,3–0,6 tok/s.
- **Fitting ≠ runs usably.** A classe usável é **30B-A3B**.

---

## 5. A cura da velocidade (AirLLM e a escada)

**O diagnóstico.** O AirLLM lê os experts ativos por token **do disco, sem cache**, a **0,19 GB/s efetivos** — enquanto uma NVMe Gen4 faz ~7 GB/s. Ele usa **2,7% do disco**. Não está batendo na parede de banda do SSD; está batendo numa parede de **engenharia de I/O** (churn layer-a-layer, prefetch fraco). “Fitting is solved, speed is a bandwidth bill” [51].

**A escada da cura** (Kimi K3, 2,8T, ilustrativo — o alvo real é 30B-A3B):

| Degrau | O que muda | s/token | tok/s |
|---|---|---|---|
| 0. AirLLM hoje | sem cache, I/O a 0,19 GB/s | 292 | 0,003 |
| 1. Só consertar I/O | prefetch/batch, usa a NVMe (7 GB/s), **sem cache** | 7,9 | 0,13 |
| 2a. + cache 50% hit | experts quentes residentes | 3,9 | 0,25 |
| 2b. + cache 90% hit | router lens prevê, cache segura os quentes | 0,79 | **1,27** |
| 2c. + cache 99% hit | como o FATE mediu na classe que cabe | 0,079 | **12,7** |
| 3. Experts em RAM | KTransformers-style: hot-set a ~80 GB/s [18][19] | 0,069 | 14,5 |

- **Degrau 1 é “grátis”** (~37×) — só engenharia de I/O, sem prever nada.
- **Degrau 2 é o projeto:** router lens (~83% [17]) diz **quais** experts; o **cache** segura os quentes; o **prefetch** esconde a leitura dos frios; a **confiança** evita stall.
> **ERRATA (2026-12-15), depois de recalcular com o config oficial do Kimi K3 (93 camadas, 896 experts, 16 ativos, expert ≈ 17,5 MB em MXFP4):** as linhas 2a–2c desta escada (cache com 50/90/99% de hit) **não se sustentam para o K3**. Um cache de 16 GB (VRAM+RAM) guarda ~911 dos 82.432 experts roteados (1,1%; ~10 por camada, contra 16 exigidos por token), e ~29,5 GB por token (atenção, experts compartilhados) nem são roteados, então não se prevê nem se evita lê-los. O 99% do FATE vale para a classe que cabe. Para o K3, o piso realista é o **degrau 1** (leitura do disco em velocidade cheia: ~7,9 s/token a 7 GB/s, estimativa; 292 s hoje é 0,19 GB/s). Detalhes em `airllm-integration/HYPOTHESES.md` (H19, H20).

- **Condicionante:** cache só cura se o **hot-set de reuso couber** em VRAM+RAM. 30B-A3B (working set ~1,4 GB) cabe → cura completa. Gigantes (55 GB ativos/token) → cura parcial, preso na banda do SSD.

**O piso de VRAM (não é o peso — é o runtime).** Num MoE esparsos com streaming, a camada ativa é minúscula (Qwen3-30B-A3B: top-8 experts + atenção ≈ **31 MB @Q4**). Mas o piso practical de VRAM é dado por **contexto CUDA (~250 MB) + KV cache** (50 MB @ctx 512, cresce com o contexto) + activations → **~350 MB–1 GB**. “128 MB de VRAM” não segura nem o runtime.

**Pra velocidade, o gargalo é RAM, não VRAM.** O working set de reuso (1,4 GB) cabe nos 16 GB de RAM → **o cache mora na RAM** (lida a ~80 GB/s). A VRAM só segura a camada atual + runtime. → Com **~2 GB VRAM + 16 GB RAM + a cura**, roda-se o 30B esparsos a dezenas de tok/s.

---

## 6. Hardware real (alvo corrigido)

| Máquina | Hardware | Papel | Backend |
|---|---|---|---|
| **Casa (ALVO)** | **RTX 3050 (assumir 8 GB VRAM)** + 16 GB RAM | rodar + benchmarkar | **CUDA** |
| **Trabalho (dev)** | Dell Inspiron 15 3530, i7-1355U, 16 GB RAM, Intel UHD (sem dGPU) | buildar, correctness, dev | CPU-only |

> ⚠️ **VRAM da 3050:** vem em 4/6/8 GB. Assumimos **8 GB** (o usuário citou “gpu 8gb”). Se for a 6 GB (notebook), o pool de experts encolhe — recalcular §6.1.

> ⚠️ **Onde medir:** o dev está numa máquina **sem GPU NVIDIA**. O benchmark CUDA (tok/s, hit rate) **precisa rodar na máquina de casa (3050)**. Aqui só se escreve o código e se builda CPU-only pra correctness.

### 6.1 Orçamento de memória (alvo: Qwen3-30B-A3B, classe 8 GB VRAM + 16 GB RAM)
- Qwen3-30B-A3B **Q4_K_M ≈ 18,6 GB** total. **Não cabe inteiro nos 16 GB de RAM** → usa **mmap + offloading de experts**: working set (~1,4 GB) + atenção + KV na RAM; experts inativos mmap'd do SSD, paginados sob demanda.
- **VRAM (8 GB):** `moe-cache` (experts quentes, `--moe-cache-mib`) + atenção + KV + activations.
- **RAM (16 GB):** working set + páginas mmap'd + KV + SO.
- **Alavancas de budget:** comprimento de contexto, quantização de KV, tamanho do cache (`--moe-cache-mib`), `--n-cpu-moe`/`-cmoe` (place experts na CPU), `--no-mmap` (pré-requisito do caminho rápido pinned — mmap bloqueia `cudaHostRegister` e derruba H2D de 25→~10 GB/s).
- **Prefill ≠ decode:** prefill/contexto longo densificam a ativação (Qwen3-30B-A3B: 46,9%→96,6% no prefill) → staging de decode não escala pro prefill; estratégia própria por fase.

---

## 7. A hipótese final (v2)

> **Um prefetcher zero-treino / zero-histórico-de-ativação / zero-profiling-offline dentro do llama.cpp, guiado pelo router lens + geometria de hidden state + calibração de confiança, mirando o *conjunto de janela* — que atinge ≥80% de prefetch hit em Qwen3-30B-A3B (classe 8 GB VRAM / 16 GB RAM) sem treino nem profiling, supera o cache reativo nativo do llama.cpp e a heurística do FATE, e cobre o cold start (primeiro token / camada 0 / domínio novo), que nenhum sistema público resolve por predição.**

Componentes, cada um ancorado:

1. **Sinal base — router lens (cross-layer):** router da camada `ℓ+1` sobre o hidden state da camada `ℓ`. ~83%, training-free [17][11]. *É o “small fraction” original.*
2. **Geometria + proxy:** projeções do hidden state no row space de `P` + **next-token distribution** (maior contribuição individual na ablação [17]).
3. **Camada de confiança (estilo decision-model):** o `max-softmax` do router é gauge de confiabilidade (cai em input OOD [27]); o padrão *decision-model* (probabilidade calibrada + “unsure/abstain”) [32][36] vira a regra: **confiança alta → prefetch cirúrgico; perto da fronteira → prefetch da união dos candidatos.**
4. **Mirar a janela, não o passo:** previsibilidade por-step despenca (~90%→~18% em 64 steps), mas o **conjunto de experts numa janela de 64 tokens é 0,89–0,96 previsível** [17] — é o working set a manter residente.
5. **Cold start como contribuição central:** router lens + confiança cobrem primeiro token / camada 0 / domínio novo **por predição**, caindo em on-demand só quando a confiança é baixa — é aqui que se supera o FATE (que erra na camada 0) e os sistemas que exigem warm-up/treino.
6. **Integração + hardware:** dirige o `moe-cache` nativo (hoje só reativo LRU/LRFU); alvo Qwen3-30B-A3B; respeita budget KV-vs-pool, `--no-mmap`, e estratégia separada pra prefill.

---

## 8. Arquitetura: onde plugar no llama.cpp (código real)

### 8.1 O que já existe (o alicerce)
- **`docs/moe-cache.md`** — doc do cache de experts: `--moe-cache-mib` (tamanho do cache na GPU), `--moe-cache-cpu-share` (fração de misses calculada na CPU), caminho de grafo CUDA com host experts em pinned memory, direct I/O pra modelo > RAM, `scripts/moe-cache-tune.py` (tuning de args).
- **`src/llama-moe-cache.cpp` / `.h`** (2647 linhas) — classe `llama_moe_cache`: mantém experts usados recentemente/repetidamente em memória host num buffer de device. **Reativo (LRU):** só cacheia o que já foi usado.
- **`src/llama-graph.cpp`** (4930 linhas) — `llm_graph_context::build_moe_ffn` monta o grafo MoE.
- **`ggml/src/ggml-backend.cpp`** — callbacks de copy do scheduler.
- **Modelos:** `src/models/qwen3moe.cpp`, `deepseek.cpp`, `olmoe.cpp`, `granite-moe.cpp` (alvo 30B já implementado).

### 8.2 O fluxo real do MoE (e onde a predição entra)
Em `llm_graph_context::build_moe_ffn` (`src/llama-graph.cpp`):
1. Router: `selection_probs` → `ggml_argsort_top_k(ctx0, selection_probs, n_expert_used)` → `selected_experts` (linha ~2544, `ffn_moe_topk`).
2. **Cache lookup:** `moe_cache->build_lookup(*this, {il, up_exps, gate_exps, down_exps, gate_up_exps, ...}, selected_experts)` (linha ~2620) → `llama_moe_cache::build_lookup` (`src/llama-moe-cache.cpp:2412`). **Aqui o cache reativo olha quem já está quente.**
3. `moe_cache->build_experts(...)` (linha ~2785) → `llama_moe_cache::build_experts` (`:2541`) — monta os experts do cache + host.
4. Uploads: `llama_moe_cache::copy` (`:2567`, callback do scheduler), `copy_experts` (`:2571`), `upload_experts` (`:2575`, direct I/O), `flush_uploads` (`:2583`, pipelining de reads).

### 8.3 A delta: de reativo pra preditivo
O `moe-cache` atual é **LRU reativo**. A inovação é **preditivo**:

- **Router lens predictor (novo módulo):** mantém, por camada, o router congelado `P_{ℓ+1}`. Ao ter o hidden state da camada `ℓ` (ou os `selection_probs`/`selected_experts` atuais), aplica `P_{ℓ+1}` pra **prever** os experts da camada `ℓ+1` (e/ou do próximo token). Zero treino.
- **Prefetch preditivo:** os experts **previstos** (e ainda não residentes) entram numa **fila de prefetch** que usa `upload_experts`/`flush_uploads` (ou um stream CUDA dedicado) pra carregá-los **antes** de `build_lookup`/`build_experts` precisarem deles. Overlap de I/O com compute.
- **Hook:** o predictor é invocado **antes** de `build_lookup` (ou em paralelo, no grafo), alimentando a fila de prefetch. O `build_lookup` continua existindo (cache reativo como fallback); a predição só **antecipa** o que o LRU faria a posteriori.
- **Confiança:** o `max-softmax` do router (e a distância até a fronteira top-k) vira o score de confiança; abaixo de um cutoff, prefetch da **união** dos candidatos (ou abstain → on-demand).

### 8.4 Arquivos prováveis de mexer
- `src/llama-moe-cache.cpp/.h` — fila de prefetch preditivo + predictor router-lens + score de confiança.
- `src/llama-graph.cpp` — invocar o predictor antes de `build_lookup`; expor o hidden state/probs corrente.
- `src/llama-cparams.h` — params novos (ex.: `--router-lens`, `--prefetch-confidence`, `--window`).
- `ggml/src/ggml-backend.cpp` / `ggml-cuda` — stream de prefetch assíncrono (H2D sobreposto).
- `docs/moe-cache.md` — documentar os args novos.

### 8.5 A camada de confiança (Julia/Jev como linguagem, não como preditor)
O controlador de prefetch fala a **linguagem dos decision models**: para cada previsão, devolve `(expert, probabilidade, confiança, unsure?)`. Confiança alta → prefetch cirúrgico; baixa → união dos candidatos ou abstain (on-demand). O router lens já dá a probabilidade (softmax do router); a calibração (temperature scaling, estilo Jev [36]) transforma em confiança acalibrada. **Não se roda um Julia/Jev pra prever a rota** — usa-se o padrão de saída deles sobre a saída do próprio router.

---

## 9. Plano de experimento

### 9.1 Métricas (o que medir)
- **Prefetch hit rate** (% de accesses de expert servidos do cache/prefetch, sem stall síncrono) — métrica primária.
- **Decode tok/s** (TPOT) e **prefill tok/s**.
- **Cold-start miss rate** (primeiro token, camada 0, domínio novo) — onde se supera o FATE.
- **Bytes lidos do SSD/RAM por token** (a “conta de banda”).
- **Qualidade** (perplexity / benchmarks) — pra garantir que a predição não degrada a saída (deve ser lossless: o router real confirma/corrige).

### 9.2 Baselines (com quem comparar)
- **vanilla llama.cpp** com `-cmoe`/`-ncmoe` + `moe-cache` reativo (LRU) — o estado atual.
- **FATE / llama-moe-cache** (`ongunm/llama-moe-cache`) — heurística zero-shot cross-layer+temporal; 99,5% hit, 64 tok/s no Qwen3-30B-A3B [25]; mas erra na camada 0 e tem regressão documentada.
- **AirLLM** — o caso degenerado (sem cache, 292 s/token no Kimi K3) [48]; pra classe 30B, o piso de streaming.
- **(opcional) HOBBIT** [24] — stacking de gating, mixed precision.

### 9.3 Modelos
- **Primário:** Qwen3-30B-A3B (Q4_K_M, ~18,6 GB) — `src/models/qwen3moe.cpp` já existe; working set ~1,4 GB (cabe no budget).
- **Secundários:** DeepSeek-V2-Lite / OLMoE / Granite-3.1-3B-A800M (menores, pra validar a tendência).
- **(aspiracional, fora do alvo usável):** DeepSeek-V3 671B / Kimi K3 — só pra mostrar a escada, não pra uso.

### 9.4 Hardware (onde rodar)
- **Benchmark:** máquina de casa — **RTX 3050 (8 GB VRAM) + 16 GB RAM, CUDA**.
- **Dev/correctness:** máquina de trabalho (Dell, CPU-only) — buildar e validar correctness, não velocidade.
- **Comandos típicos:** `llama-cli -m qwen3-30b-a3b-q4_k_m.gguf -cmoe --moe-cache-mib N --no-mmap` (+ os args novos do predictor). Usar `scripts/moe-cache-tune.py` como referência de tuning.

### 9.5 Milestones
1. **M0 — Baseline:** buildar llama.cpp (CPU no dev; CUDA em casa), rodar Qwen3-30B-A3B com `-cmoe` + `moe-cache` reativo, medir tok/s e hit rate. Registrar.
2. **M1 — Instrumentação:** logar, por token/camada, quais experts foram selecionados e quais houve miss. Validar a previsibilidade (~83% router lens) no modelo real.
3. **M2 — Router lens predictor:** implementar o predictor (router congelado `P_{ℓ+1}` sobre hidden state da camada `ℓ`), medir o hit rate da predição isoladamente. Meta: ~80%+.
4. **M3 — Prefetch preditivo:** fila de prefetch + upload assíncrono sobreposto; medir tok/s e redução de stall. Meta: superar o baseline reativo.
5. **M4 — Confiança + janela:** score de confiança (max-softmax + calibração) + alvo no conjunto de janela; medir cold-start miss rate. Meta: superar o FATE no cold start.
6. **M5 — Ablação + report:** ablar componente por componente (router lens vs geometria vs confiança vs janela); comparar com FATE/AirLLM/vanilla; escrever o report com a escada de tok/s.

---

## 10. Riscos e problemas em aberto

- **A hipótese de ≥80% hit é não-validada.** Pode ser que no Qwen3-30B-A3B real o router lens dê menos que ~83% (o número vem de [17] em outros modelos). Mitigação: medir no M1/M2 antes de comprometer.
- **Cold start genuíno** (primeiro token de sessão, domínio totalmente novo) pode seguir exigindo on-demand — a predição melhora, mas não zera o miss. Honestidade: o ganho é *reduzir* o cold start, não eliminá-lo.
- **Prefill não resolvido** pela escada de decode (ativação densifica); precisa de estratégia própria (FORA do escopo v1).
- **Qualidade:** a predição deve ser **lossless** (router real confirma). Se algum dia a predição *substituir* o routing (estilo Edge0 “prediction is the routing”), precisa de recovery LoRA/treino — **não é o caminho v1**.
- **VRAM da 3050 incerta** (4/6/8 GB) — recaluar §6.1 se for 6 GB.
- **Benchmark só em casa** — o dev (sem GPU) não mede CUDA; há risco de discrepancy entre dev e alvo.
- **Superfície de competição:** FATE, HOBBIT, Mira, Edge0, Specter, APEX já existem [24][25][44][10][9][23]. A delta é **router lens preditivo + cold start + integração llama.cpp nativa**, não “prefetch” em si.

---

## 11. Sources (ledger de citações)

Cada `[n]` mapeia pra URL no ledger de citações (`sources.py`). Principais:

- **[17]** How Predictable Is Expert Routing in MoE Models? — arxiv.org/abs/2612.13265 (router lens ~83%, teto ~90%/18%, janela 0,89–0,96, κ≈0,55).
- **[27]** The Myth of Expert Specialization in MoEs — arxiv.org/abs/2604.09780 (router linear; hidden-state similarity determina uso; Prop. 1/2).
- **[28]** Geometric Regularization in MoEs — arxiv.org/abs/2601.00457 (weight vs activation disconnect, r=−0,293).
- **[29]** SD-MoE: Spectral Decomposition — arxiv.org/abs/2602.12556 (head espectral compartilhado/sintático).
- **[30]** CMoE — arxiv.org/abs/2502.04416 (co-ativação input-dependent; weight-only falha).
- **[25]** FATE / llama-moe-cache — github.com/ongunm/llama-moe-cache (zero-shot cross-layer+temporal; 99,5% hit; 64 tok/s; regressão documentada; scaling table).
- **[24]** HOBBIT — arxiv.org/abs/2411.01433 (stacking de gating; mixed precision; 9,93×).
- **[48]** AirLLM releases — github.com/lyogavin/airllm/releases (Kimi K3 2,8T em 3,72 GB VRAM; **292 s/token**; DeepSeek-V3 671B em ~12 GB).
- **[49]** Kimi K3 — arxiv.org/abs/2607.24653 (2,8T, 104B ativos, 896 experts, 16 ativos/token).
- **[50]** Kimi K3.1 Pro — kimi.com/en/blog/kimi-k3-1-pro (3T-class, post-trained do K3).
- **[51]** Big models on small machines: fitting is solved, speed is a bandwidth bill — ashishkumar.ai/blog/large-models-small-machines.
- **[52][53]** AirLLM mechanism / honest guide — huggingface.co/blog/lyogavin/airllm; reapi.ai/blog/run-70b-llm-on-4gb-gpu-airllm (streaming layer-wise; por que é lento).
- **[18][19]** KTransformers — noze.it + dl.acm.org/10.1145/3731569.3764843 (671B em GPU 24 GB + RAM; AMX; experts em RAM).
- **[9]** Specter — arxiv.org/abs/2511.14102 (INT4 self-draft; fase Cold Start explícita).
- **[10]** Edge0 — arxiv.org/abs/2609.18063 (prerouter treinado; “prediction is the routing”; SSD streaming).
- **[23]** APEX — arxiv.org/abs/2608.11688 (prefetch router + confidence model).
- **[32][33][34][35][36][37]** Decision models (Jev/Julia): Cloudflare/OpenRouter/HF docs + github.com/pravinrajah14/jev-exploration + llama.cpp decision models.
- **[44]** Mira — arxiv.org/abs/2609.38090 (predictor heads treinados; HOT+STAGE).
- **[45]** Zhu et al. Pre-Attention Expert Prediction — arxiv.org/abs/2511.10676 (“leave the first layer unoptimized”).
- **[46]** DynaExq — arxiv.org/abs/2511.15015 (hotness EMA online; fallback low-precision residente).
- **[47]** Klotski — arxiv.org/abs/2502.06888 (correlation table via pre-run/warm-up).
- **[38]** ProMoE — arxiv.org/abs/2410.22134 (MLP predictor treinado). **[39]** MoE-Beyond — arxiv.org/abs/2508.17137 (predictor treinado, generaliza cross-prompt).
- **[16]** Mixtral-offloading — arxiv.org/abs/2312.17238 (LRU + router lens disperso).
- **[5][6]** MoE-Infinity — arxiv.org/abs/2401.14361 + README (EAM; precisa de histórico observado).
- **[11]** Fate (Fang et al.) — arxiv.org/abs/2502.12224 (cross-layer gate; shallow-favoring cache; 97,15%).
- **[15]** Read-ME — arxiv.org/abs/2410.19123 (router desacoplado / pre-gating).
- **[7]** EdgeMoE — arxiv.org/abs/2308.14352. **[22]** PowerInfer — arxiv.org/abs/2312.12456. **[14]** Survey (ACM) — dl.acm.org/doi/10.1145/3794845.
- **[40]** Pre-gated MoE — arxiv.org/abs/2308.12066. **[41]** SpecPrefetch — arxiv.org/html/2607.24787v2. **[42]** ExFold — arxiv.org/pdf/2608.24938.
- **[43]** moe-routing-predictability code — github.com/DaizeDong/moe-routing-predictability.
- **[1]** llama.cpp — github.com/ggml-org/llama.cpp. **[4]** llama-server manpage (flags `-cmoe`/`-ncmoe`/`-ot`/`--moe-cache-mib`).

---

## 12. Próximos passos (imediato)

1. **Confirmar a VRAM da 3050** (4/6/8 GB) → recalcar §6.1 se necessário.
2. **M0 no dev (CPU-only):** buildar o fork, rodar um MoE pequeno (OLMoE / Granite-3B) com `-cmoe` + `moe-cache`, validar correctness e o logging de hits/misses.
3. **M1:** instrumentar e medir a previsibilidade (router lens ~83%) no modelo real, na máquina de casa (CUDA).
4. **M2–M4:** implementar router lens → prefetch → confiança+janela, medindo a escada de tok/s.
5. **M5:** ablação + report comparando com FATE / AirLLM / vanilla.

> **Lema do projeto:** o AirLLM resolveu *caber*; **este projeto resolve a conta de banda.** Router lens + cache preditivo + prefetch + confiança é a cura — e o cold start é onde ela bate de frente onde todo resto usa fallback.
