# Literatura (ledger de fontes)

> **Gerado por `tools/make_literature.py` a partir do ledger (`C:\hermes\cache\citations\ledger.json`).** A tabela é lida do ledger; as notas e os números vêm do `PLANO-motor-moe-preditivo.md` (fase de pesquisa anterior) e **não foram reverificados na fase de medição**. Notas **sem** citação de seção do plano são só uma descrição pelo título do ledger, sem leitura do artigo nesta fase. Onde uma medição local se compara a um número da literatura, a comparação e seus limites estão em `HYPOTHESES.md` (H1, H8).
> A numeração é a do **ledger**, a mesma que o plano usa. (Uma lembrança anterior minha tinha numeração diferente, p.ex. Fate como `[26]`; vale a do ledger: Fate = `[11]`.)

## Fontes com papel direto no projeto

- **[2] KTransformers GitHub**: KTransformers: inferência híbrida CPU/GPU (DeepSeek 671B exige ~256 GB de RAM segundo a pesquisa anterior).  
  <https://github.com/kvcache-ai/ktransformers>
- **[5] MoE-Infinity (arXiv HTML)**: MoE-Infinity: offloading de experts ciente de ativação (artigo; README em [6]; arXiv alternativo em [3]).  
  <https://arxiv.org/html/2401.14361v1>
- **[7] EdgeMoE (arXiv)**: EdgeMoE: offloading de MoE em dispositivos de borda.  
  <https://arxiv.org/pdf/2308.14352>
- **[9] Specter: quantized draft for MoE routing (arXiv)**: Specter: rascunho quantizado para o roteamento (concorrente; PLANO §10).  
  <https://arxiv.org/html/2511.14102>
- **[10] Edge0: SSD MoE serving with trained prerouter (arXiv)**: Edge0: serving de MoE a partir de SSD com pré-roteador treinado (concorrente; PLANO §10).  
  <https://arxiv.org/html/2609.18063>
- **[11] Fate: cross-layer gate expert prediction (arXiv)**: Fate: predição de experts por gate cross-layer. Base do FATE [25] (PLANO §9.2).  
  <https://arxiv.org/html/2502.12224v1>
- **[15] Read-ME: router-decoupled MoE (arXiv)**: Read-ME: observou estrutura cross-layer no Mixtral (hidden states de camadas adjacentes similares; PLANO §2).  
  <https://arxiv.org/html/2410.19123v1>
- **[16] Mixtral offloading (Eliseev & Mazur, arXiv)**: Mixtral offloading (Eliseev & Mazur): uso disperso de predição cross-layer (PLANO §2).  
  <https://arxiv.org/html/2312.17238>
- **[17] How Predictable Is Expert Routing in MoE Models? (arXiv)**: **Fonte central do projeto.** Router lens ~83% (77–89% em 6 modelos), training-free, aplicando o router de ℓ+1 ao hidden que *entra* em ℓ. Previsibilidade por passo ~90% no próximo token, decaindo a ~18% em 64 passos; o *conjunto* de experts de uma janela de 64 tokens é 0,89–0,96 previsível; preditor treinado recupera ~metade do teto (κ≈0,55, ~70% recall vs ~95% de um oracle); a distribuição do próximo token é a maior contribuição individual na ablação (PLANO §2, §7). Código: [43].  
  <https://arxiv.org/html/2612.13265v1>
- **[22] PowerInfer (SOSP'24, arXiv)**: PowerInfer: inferência com ativação esparsa em CPU/GPU híbrida.  
  <https://arxiv.org/pdf/2312.12456>
- **[23] APEX: Adaptive Expert Prefetching (arXiv)**: APEX: prefetch adaptativo de experts (concorrente; PLANO §10).  
  <https://arxiv.org/html/2608.11688v1>
- **[24] HOBBIT: Mixed Precision Expert Offloading (arXiv)**: HOBBIT: offloading de experts com precisão mista (referência do usuário para o tipo de trabalho; PLANO §9.2).  
  <https://arxiv.org/html/2411.01433>
- **[25] FATE / llama-moe-cache (llama.cpp zero-shot expert cache)**: FATE / `llama-moe-cache` (`ongunm`): heurística zero-shot cross-layer + temporal sobre llama.cpp. Segundo o PLANO §9.2: 99,5% de hit e 64 tok/s no Qwen3-30B-A3B, mas erra na camada 0 e tem regressão de throughput documentada. **Baseline a comparar na 3050; não reproduzido ainda.**  
  <https://github.com/ongunm/llama-moe-cache>
- **[27] Myth of Expert Specialization: routing reflects geometry (arXiv)**: Roteamento reflete geometria: o router é linear (`g = P·h`) e a Prop. 1 diz que similaridade de hidden state é necessária e suficiente para explicar similaridade de uso de experts; o max-softmax do router cai em entrada fora da distribuição (PLANO §2, §7). Base de H1/D2.  
  <https://arxiv.org/html/2604.09780>
- **[28] Geometric Regularization in MoEs: weight vs activation disconnect (arXiv)**: Desconexão peso×ativação nos MoE. Sustenta o beco fechado de prever roteamento por pesos (PLANO §3, §4.1).  
  <https://arxiv.org/html/2601.00457>
- **[29] SD-MoE: spectral overlap of expert parameters (arXiv)**: Sobreposição espectral dos parâmetros dos experts. Idem [28] (PLANO §4.1).  
  <https://arxiv.org/html/2602.12556>
- **[30] CMoE: weight-based vs co-activation experts (arXiv)**: Experts por pesos vs por co-ativação. Idem [28] (PLANO §4.1).  
  <https://arxiv.org/html/2502.04416>
- **[31] PreScope: expert weight + gating similarity prefetch (arXiv)**: PreScope: prefetch por similaridade de pesos + gating.  
  <https://arxiv.org/html/2509.23638>
- **[32] Jev (TypeSafe decision model) - Cloudflare AI docs**: Jev (modelo de decisão): inspirou só o padrão de camada de confiança, **não** como preditor de rota (PLANO §4.3, §8.5).  
  <https://developers.cloudflare.com/ai/models/typesafe/jev>
- **[34] Julia-1 decision model (SupersonicLabs, HF)**: Julia-1 (modelo de decisão): idem [32].  
  <https://huggingface.co/SupersonicLabs/Julia-1>
- **[38] ProMoE: trained MLP prefetch predictor (arXiv)**: ProMoE: preditor MLP de prefetch **treinado** (concorrente; exige treino).  
  <https://arxiv.org/abs/2410.22134>
- **[39] MoE-Beyond: trained transformer prefetch predictor (arXiv)**: MoE-Beyond: preditor transformer **treinado** (concorrente).  
  <https://arxiv.org/abs/2508.17137>
- **[40] Pre-gated MoE: fine-tuned pre-gate (ISCA 2024)**: Pre-gated MoE: pre-gate com fine-tuning (ISCA 2024) (concorrente).  
  <https://arxiv.org/abs/2308.12066>
- **[41] SpecPrefetch: online parameter-efficient adapter (arXiv)**: SpecPrefetch: adapter online parameter-efficient. Origem de H3 (adapter online por camada nos primeiros ~1K tokens).  
  <https://arxiv.org/html/2607.24787v2>
- **[42] ExFold: training-free spectral surrogate (arXiv)**: ExFold: surrogate espectral training-free.  
  <https://arxiv.org/pdf/2608.24938>
- **[43] moe-routing-predictability code (GitHub)**: Código de [17].  
  <https://github.com/DaizeDong/moe-routing-predictability>
- **[44] Mira: trained predictor heads, HOT+STAGE cache (arXiv)**: Mira: heads preditoras treinadas, cache HOT+STAGE (concorrente; PLANO §10).  
  <https://arxiv.org/abs/2609.38090>
- **[48] AirLLM releases: Kimi K3 2.8T on 3.72GB, 292 s/token**: AirLLM: Kimi K3 (2,8T) em 3,72 GB de pico a **292 s/token** (PLANO §3). Mostra que 'caber' não é 'usável'.  
  <https://github.com/lyogavin/airllm/releases>
- **[51] Big models on small machines: fitting is solved, speed is a bandwidth bill**: 'Fitting is solved, speed is a bandwidth bill': sustenta que o gargalo é banda (PLANO §3). Relacionado a H9.  
  <https://ashishkumar.ai/blog/large-models-small-machines>
- **[52] AirLLM: layer-wise inference (HF blog)**: AirLLM: inferência camada a camada (HF blog).  
  <https://huggingface.co/blog/lyogavin/airllm>
- **[53] AirLLM honest guide: why it is slow**: Guia honesto do AirLLM: por que é lento.  
  <https://reapi.ai/blog/run-70b-llm-on-4gb-gpu-airllm>

## Todas as 53 fontes

| id | título | url | acesso |
|---|---|---|---|
| 1 | llama.cpp GitHub | <https://github.com/ggml-org/llama.cpp> | 2026-12-15 |
| 2 | KTransformers GitHub | <https://github.com/kvcache-ai/ktransformers> | 2026-12-15 |
| 3 | MoE-Infinity paper (arXiv) | <https://arxiv.org/abs/2402.09323> | 2026-12-15 |
| 4 | llama-server manpage (Debian) | <https://manpages.debian.org/unstable/llama.cpp-tools/llama-server.1.en.html> | 2026-12-15 |
| 5 | MoE-Infinity (arXiv HTML) | <https://arxiv.org/html/2401.14361v1> | 2026-12-15 |
| 6 | MoE-Infinity README | <https://raw.githubusercontent.com/EfficientMoE/MoE-Infinity/main/README.md> | 2026-12-15 |
| 7 | EdgeMoE (arXiv) | <https://arxiv.org/pdf/2308.14352> | 2026-12-15 |
| 8 | AdapMoE (arXiv) | <https://arxiv.org/html/2408.10284> | 2026-12-15 |
| 9 | Specter: quantized draft for MoE routing (arXiv) | <https://arxiv.org/html/2511.14102> | 2026-12-15 |
| 10 | Edge0: SSD MoE serving with trained prerouter (arXiv) | <https://arxiv.org/html/2609.18063> | 2026-12-15 |
| 11 | Fate: cross-layer gate expert prediction (arXiv) | <https://arxiv.org/html/2502.12224v1> | 2026-12-15 |
| 12 | EcoSpec: cost-aware speculative decoding for MoE (arXiv) | <https://arxiv.org/html/2607.12696> | 2026-12-15 |
| 13 | Speculating Experts / YALIS prefetching (arXiv) | <https://arxiv.org/html/2603.19289> | 2026-12-15 |
| 14 | Survey: Inference Optimization for MoE (ACM) | <https://dl.acm.org/doi/10.1145/3794845> | 2026-12-15 |
| 15 | Read-ME: router-decoupled MoE (arXiv) | <https://arxiv.org/html/2410.19123v1> | 2026-12-15 |
| 16 | Mixtral offloading (Eliseev & Mazur, arXiv) | <https://arxiv.org/html/2312.17238> | 2026-12-15 |
| 17 | How Predictable Is Expert Routing in MoE Models? (arXiv) | <https://arxiv.org/html/2612.13265v1> | 2026-12-15 |
| 18 | KTransformers hybrid CPU/GPU inference (noze.it) | <https://www.noze.it/en/insights/ktransformers-hybrid-cpu-gpu-inference> | 2026-12-15 |
| 19 | KTransformers paper (ACM SOSP-style) | <https://dl.acm.org/doi/10.1145/3731569.3764843> | 2026-12-15 |
| 20 | SpecMoE (arXiv) | <https://arxiv.org/html/2510.10302> | 2026-12-15 |
| 21 | FloE: on-the-fly MoE inference (arXiv) | <https://arxiv.org/html/2505.05950v1> | 2026-12-15 |
| 22 | PowerInfer (SOSP'24, arXiv) | <https://arxiv.org/pdf/2312.12456> | 2026-12-15 |
| 23 | APEX: Adaptive Expert Prefetching (arXiv) | <https://arxiv.org/html/2608.11688v1> | 2026-12-15 |
| 24 | HOBBIT: Mixed Precision Expert Offloading (arXiv) | <https://arxiv.org/html/2411.01433> | 2026-12-15 |
| 25 | FATE / llama-moe-cache (llama.cpp zero-shot expert cache) | <https://github.com/ongunm/llama-moe-cache> | 2026-12-15 |
| 26 | OD-MoE: On-Demand Expert Loading (arXiv) | <https://arxiv.org/html/2512.03927> | 2026-12-15 |
| 27 | Myth of Expert Specialization: routing reflects geometry (arXiv) | <https://arxiv.org/html/2604.09780> | 2026-12-15 |
| 28 | Geometric Regularization in MoEs: weight vs activation disconnect (arXiv) | <https://arxiv.org/html/2601.00457> | 2026-12-15 |
| 29 | SD-MoE: spectral overlap of expert parameters (arXiv) | <https://arxiv.org/html/2602.12556> | 2026-12-15 |
| 30 | CMoE: weight-based vs co-activation experts (arXiv) | <https://arxiv.org/html/2502.04416> | 2026-12-15 |
| 31 | PreScope: expert weight + gating similarity prefetch (arXiv) | <https://arxiv.org/html/2509.23638> | 2026-12-15 |
| 32 | Jev (TypeSafe decision model) - Cloudflare AI docs | <https://developers.cloudflare.com/ai/models/typesafe/jev> | 2026-12-15 |
| 33 | Jev Documentation (OpenRouter) | <https://openrouter.ai/docs/guides/community/jev> | 2026-12-15 |
| 34 | Julia-1 decision model (SupersonicLabs, HF) | <https://huggingface.co/SupersonicLabs/Julia-1> | 2026-12-15 |
| 35 | New in llama.cpp: Decision Models (HF blog) | <https://huggingface.co/blog/ggml-org/decision-models-in-llamacpp> | 2026-12-15 |
| 36 | jev-exploration: MoE with Jev-style calibrated gate (GitHub) | <https://github.com/pravinrajah14/jev-exploration> | 2026-12-15 |
| 37 | JEV-35B decision model on Qwen3.5-35B-A3B MoE | <https://alphasignal.ai/model/autotrust-ai-s-jev-35b-replaces-entire-routing-pipelines-with-one-204ms> | 2026-12-15 |
| 38 | ProMoE: trained MLP prefetch predictor (arXiv) | <https://arxiv.org/abs/2410.22134> | 2026-12-15 |
| 39 | MoE-Beyond: trained transformer prefetch predictor (arXiv) | <https://arxiv.org/abs/2508.17137> | 2026-12-15 |
| 40 | Pre-gated MoE: fine-tuned pre-gate (ISCA 2024) | <https://arxiv.org/abs/2308.12066> | 2026-12-15 |
| 41 | SpecPrefetch: online parameter-efficient adapter (arXiv) | <https://arxiv.org/html/2607.24787v2> | 2026-12-15 |
| 42 | ExFold: training-free spectral surrogate (arXiv) | <https://arxiv.org/pdf/2608.24938> | 2026-12-15 |
| 43 | moe-routing-predictability code (GitHub) | <https://github.com/DaizeDong/moe-routing-predictability> | 2026-12-15 |
| 44 | Mira: trained predictor heads, HOT+STAGE cache (arXiv) | <https://arxiv.org/abs/2609.38090> | 2026-12-15 |
| 45 | Zhu et al.: Pre-Attention Expert Prediction (arXiv) | <https://arxiv.org/abs/2511.10676> | 2026-12-15 |
| 46 | DynaExq: online hotness EMA precision (arXiv) | <https://arxiv.org/abs/2511.15015> | 2026-12-15 |
| 47 | Klotski: correlation-aware prefetch (arXiv) | <https://arxiv.org/abs/2502.06888> | 2026-12-15 |
| 48 | AirLLM releases: Kimi K3 2.8T on 3.72GB, 292 s/token | <https://github.com/lyogavin/airllm/releases> | 2026-12-15 |
| 49 | Kimi K3: 2.8T MoE, 104B active (arXiv) | <https://arxiv.org/html/2607.24653> | 2026-12-15 |
| 50 | Kimi K3.1 Pro (Moonshot blog) | <https://www.kimi.com/en/blog/kimi-k3-1-pro> | 2026-12-15 |
| 51 | Big models on small machines: fitting is solved, speed is a bandwidth bill | <https://ashishkumar.ai/blog/large-models-small-machines> | 2026-12-15 |
| 52 | AirLLM: layer-wise inference (HF blog) | <https://huggingface.co/blog/lyogavin/airllm> | 2026-12-15 |
| 53 | AirLLM honest guide: why it is slow | <https://reapi.ai/blog/run-70b-llm-on-4gb-gpu-airllm> | 2026-12-15 |
