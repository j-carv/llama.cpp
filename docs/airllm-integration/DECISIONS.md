# Decisões de projeto

Formato: **decisão**, contexto/motivo, consequência, e o que a reverteria. Datas: 2026-12-15 (sessão de construção), salvo indicação.

---

## D1. Base de código = llama.cpp, não AirLLM
- **Motivo:** a "cura" de velocidade do streaming de experts é engenharia de baixo nível (I/O, cópia assíncrona, cache em device), em C++; o AirLLM é Python e estruturalmente não entrega isso. O llama.cpp já traz MoE nativo e o `moe-cache` (LRU/LRFU, reativo) onde uma predição pluga direto. Licenças: llama.cpp MIT, AirLLM Apache-2.0 (derivar é legalmente limpo).
- **Do AirLLM fica só o conceito** (streaming por camada/expert para casos muito maiores que a RAM), reimplementado em C++.
- **Contexto da escolha:** AirLLM roda o Kimi K3 (2,8T) em ~3,72 GB de pico, mas a **292 s/token** (limitado por disco) [LITERATURA: fonte 48, PLANO §3]; "cabe" não é "usável".
- **Reverter se:** surgir um caminho em Python que alcance o mesmo throughput (improvável).

## D2. Sinal de predição = *router lens* (cross-layer), não pesos nem espectro
- **Motivo:** o router é linear (`top-k(P·h)`), então hidden state parecido implica experts parecidos [LITERATURA: fonte 27, Prop. 1]; usar o router congelado de ℓ+1 sobre o hidden de ℓ não exige treino. Pesos/espectro dos experts são desconectados do roteamento [LITERATURA: fontes 28–30; PLANO §4.1].
- **Consequência:** todo o trabalho medido até aqui usa o lens (3 proxies: A, B, C; o C = `rmsnorm(l_out[ℓ])·g[ℓ+1]` foi o melhor em todas as distâncias, `METRICS.md` §2 e §4).
- **Reverter se:** o lens ficar muito abaixo de ~80% no Qwen3-30B-A3B (H1/H12).

## D3. Divisão de trabalho: codar e validar correção no dev (CPU-only); benchmarkar na 3050
- **Motivo:** só a máquina de casa tem GPU/CUDA. Confirmado com o usuário.
- **Consequência:** tudo o que depende de GPU (cache real, timing, tok/s) fica **pendente**; o que dá para fazer aqui é captura de roteamento e simulação offline sobre os traces.

## D4. Toolchain = MSVC BuildTools, não MinGW
- **Motivo:** o MinGW compilou 100% do código mas falhou no link por causa do caminho acentuado do toolchain (causa inferida), depois de exigir 2 patches de CMake no vendor. O MSVC fechou os 196 objetos sem workaround e ainda achou OpenMP.
- **Consequência:** os patches de CMake do fork (`common/`, `vendor/cpp-httplib/`) **ficaram desnecessários**; decidir se se revertem antes de commitar (`tools/fork-cmake-patches.diff`).

## D5. Captura de roteamento via `cb_eval` (ferramenta própria), não via trace nativo
- **Motivo:** o `LLAMA_MOE_CACHE_TRACE` (formato `MCT1`) só existe quando o cache inicializa, o que exige backend GPU.
- **Consequência:** `llama-moe-route-probe` grava, por camada e token: top-k, logits do router, `ffn_norm`, `ffn_inp`, `l_out`. Todos os tokens são marcados como *output* (senão a última camada é podada às linhas dos outputs).
- **Bônus:** o trace é causal e teacher-forced; ver H11 sobre equivalência com decode.

## D6. Nada é reportado sem passar por verificações exatas
- **Regra:** a análise para (exit 2) se o top-k recomputado do GGUF não reproduzir o top-k gravado; o simulador só roda se (1) o LRU com C=K reproduzir a cobertura do "token anterior" medida independentemente e (2) um prefetch com o conjunto verdadeiro der 100% de hit.
- **Estado:** passaram nos dois conjuntos (`METRICS.md` §1; `EXPERIMENTS.md` E08, E10).

## D7. Ponto de operação provisório do prefetch: m ≈ n_expert_used, com limiar de probabilidade
- **Motivo (SIMULADO, OLMoE):** com m = K=8 a maior parte do ganho já veio; 12 e 16 compram poucos pontos de hit por muitas transferências; a regra por limiar de probabilidade (`theta`) dá 5–17% menos stalls que `fixed m` com as mesmas transferências, e a de massa acumulada (`tau`) nunca é melhor que `fixed m` (`METRICS.md` §5–6).
- **Status:** **provisório**: um modelo, dois textos, contagens sem tempo, LRU. **Reverter se:** o timing na 3050 mostrar outro ponto ótimo, ou o Qwen3-30B-A3B se comportar diferente.

## D8. Registro: `METRICS.md` é gerado; dados pequenos em `.npy`/`.json`
- **Motivo:** nenhum número transcrito à mão; `*.bin` é ignorado pelo `.gitignore`; hidden states (~1,2 GB) ficam fora e são regeneráveis.
- **Consequência:** `scripts/moe_docs.py save|report`.

## D9. Escopo de "zero-shot" e de "hit"
- **Zero-shot** = zero treino + zero histórico de ativação + zero profiling offline; **não** "a partir do nada": o hidden state atual é necessário [PLANO §3].
- **Hit** nas simulações = expert pedido já residente quando a camada o requisita (demanda). "Cobertura" = fração dos experts reais dentro do conjunto previsto. São métricas **diferentes**; não misturar.

## D10. Texto de teste: teacher-forced em prosa técnica (limitação aceita, a ampliar)
- **Motivo:** prefill é barato em CPU e, sendo o modelo causal, o roteamento teacher-forced de um texto é o que um decode daquele mesmo texto veria (ARGUMENTADO, H11).
- **Limitação:** os dois textos são prosa técnica (ver `data/corpus-coverage.txt`); **sem código, chat ou matemática**.

## D11. Qualquer análise que use dados reconstruídos offline tem de ter um gate exato
- **Regra (estende D6):** o embedding lido do GGUF só entra numa análise depois de reproduzir, exatamente, um tensor que o llama.cpp calculou: aqui `rmsnorm(embedding)·g` contra o `attn_norm-0` gravado (erro 6e-8; `scripts/moe_check_embedding.py`). O grafo não dá nome ao embedding de tokens, por isso o gate usa o `attn_norm`.
- **Consequência:** `PROBE_KINDS` na ferramenta de captura (tipos opcionais, sem inflar as capturas normais).

## D13. Dois regimes, duas metas (2026-12-15, a pedido de esclarecimento do usuário)
- **Regime A, "quase cabe"** (Qwen3-30B-A3B na 3050: experts na RAM, gargalo PCIe): onde a predição é a alavanca. Tudo o que foi medido e o handoff de casa são deste regime. Meta: tok/s contra o cache nativo (H18).
- **Regime B, "AirLLM"** (modelo ≫ RAM, ex. Kimi K3 em ~4 GB de VRAM: gargalo é o disco; 292 s/token hoje): onde o objetivo original do usuário está. A conta (H19) diz que o ganho dominante é **I/O em velocidade cheia**, e a predição é secundária. Meta: s/token e GB lidos por token.
- **Falha minha:** o plano já dizia que o K3 era só "ilustração", mas eu conduzi o trabalho e o handoff só para o regime A sem deixar claro que o objetivo do usuário era o B. Corrigido aqui e na errata do plano.
- **Reverter se:** a medição do SSD e do motor de streaming mostrarem que a predição pesa no regime B.
- **CONFIRMADO PELO USUÁRIO (2026-12-15): o foco principal passa a ser o regime B (AirLLM).** O Kimi K3 **não será baixado** (não cabe no disco dele); ele consegue baixar modelos de **30 a 70B**. Modelos candidatos como degrau do regime: ver `data/candidates.txt` (gerado por `tools/candidate_bytes_per_token.py`).

## D14. Generalista: não projetar para o notebook de dev (instrução do usuário, 2026-12-15)
- O notebook de dev (i7-1355U, 16 GB, NVMe Micron 477 GB com ~67 GB livres, sem GPU) é só **um** ponto de medição, **não** o alvo. Nada do que for construído pode assumir esta máquina: ferramentas portáveis (Windows/Linux), hardware como parâmetro (tamanho de bloco, paralelismo, RAM, disco, VRAM), e números sempre rotulados com a máquina onde foram medidos.
- Consequência para o regime B: o teto de I/O (GB/s por tamanho de bloco e nº de leituras em paralelo) tem de ser **medido em cada máquina** e entrar como parâmetro; qualquer conclusão com o disco do notebook vale só para ele.

## D12. Fluxo de repositório
- Trabalho na branch `moe-predictive`, **nunca** direto na `master`; commits pequenos por assunto; os fixes de MinGW num commit isolado e descartável; sem push forçado; arquivos de dados exatos marcados `-text`.
- Push só com autorização do usuário (dada em 2026-12-15 para esta branch).

## D15. O objetivo é o AirLLM sem a lentidão: streaming de camadas + experts, com pesos fora da memória (2026-12-15, decidido pelo usuário)
- **Objetivo (palavras do usuário):** rodar como o AirLLM (modelo muito maior que RAM+VRAM, em hardware pequeno, pesos no disco) e **resolver o problema de velocidade dele**. O alvo final é o Kimi K3 de ~1,56 TB; os modelos de 30 a 35B são degraus.
- **Correção de D13/H19:** dois fluxos de bytes por token, não um. No K3 (MXFP4, `data/candidates.txt`): experts roteados 25,8 GB (poucos por camada, mudam a cada token) e **não roteados 29,5 GB** (atenção, experts compartilhados, saída; os mesmos em todo token). O `moe-cache` do fork só cobre o primeiro. O segundo, em hardware pequeno, não cabe em RAM+VRAM e tem de vir do disco camada a camada: é o mecanismo do AirLLM, e **não existe equivalente no llama.cpp** (só mmap com page fault). Eu tinha dito que isso não importava para MoE e descartado o modelo denso: **errado** para este objetivo.
- **Por que o AirLLM é lento (a conta):** K3, 55,4 GB/token em 292 s/token = ~0,19 GB/s efetivos, uma fração do disco; lê uma camada, calcula, só então lê a próxima. A cura é engenharia de I/O: blocos grandes, leituras paralelas, I/O direto e **pipeline** (a camada ℓ+1 é lida enquanto a ℓ calcula; tempo ~ max(I/O, cálculo)). A ordem das camadas é fixa: para a parte densa **não é preciso prever nada**. Teto realista do K3 em MXFP4: ~8 s/token a 7 GB/s (ARGUMENTADO); continua sendo segundos por token. Só reduzir bytes (quant menor, cache, lote de tokens por passada) passa disso.
- **Consequências:** (1) código principal novo = escalonador de streaming de camadas (buffer duplo, leitura assíncrona com I/O direto, pesos densos não residentes); ponto de apoio possível, NÃO verificado: o `docs/moe-cache.md` diz que o cache aceita buffers de aplicação que leem do arquivo sob demanda; (2) predição de experts passa a ser secundária (esconde latência dos experts); (3) modelos de teste: Qwen3-32B **denso** exercita só o streaming de camadas, Qwen3-30B-A3B só os experts, K3 os dois; (4) o hardware de teste imita o AirLLM, com **pouca VRAM** (RTX 3070 de 8 GB), e o disco é a variável central; (5) o K3 alvo é o `UD-Q8_K_XL` do `unsloth/Kimi-K3-GGUF` (34 partes, 1561,2 GB, medido pela API do Hugging Face), não o de 1 bit: o 1 bit muda bytes por token e roteamento.
- **Reverter se:** a medição do SSD mostrar que o ganho do pipeline é pequeno (disco já saturado pelo caminho atual).
- **CORREÇÃO P01 (2026-12-15, medido, `data/bytes-per-token/`):** a estimativa de "29,5 GB não roteados" (MXFP4, fórmula) estava **errada**: assumia 4,25 bits/peso no não roteado, mas cada quant guarda esses tensores em tipo maior. Medido nos cabeçalhos (gate de igualdade exata): **não roteados por token** = 112,3 GB (`UD-Q8_K_XL`, BF16), 61,0 GB (`UD-Q4_K_XL`, Q8_0), 47,7 GB (`UD-IQ1_S`, Q6_K). O **roteado** (25,8 GB no MXFP4) está confirmado: 25,83 GB no Q8/Q4 (MXFP4 4,25 bits/peso), 9,74 GB no IQ1_S. Totais por token: **138,2 GB (Q8_K_XL)**, 86,8 GB (Q4_K_XL), 57,5 GB (IQ1_S). Consequência: no Q8_K_XL o não roteado é ~81% dos bytes/token, e o piso de leitura a 7 GB/s sobe de ~8 s/token para **~19,7 s/token** (a 3 GB/s, ~46 s). O alvo `UD-Q8_K_XL` é o mais lento por token; o `UD-IQ1_S` (57,5 GB) é o mais rápido, mas é 1-bit. Nenhum dos não roteados cabe em 8/16/24 GB de VRAM (7–21%), então o streaming de camadas é obrigatório em qualquer quant.
