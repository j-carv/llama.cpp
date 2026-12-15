# Hipóteses: status, evidência e o que muda o status

Rótulos: **SUSTENTADA** (medido/simulado, no escopo indicado), **REFUTADA** (medido, no escopo), **PARCIAL**, **ABERTA** (não testada), **ARGUMENTADA** (raciocínio, não testada).
"Escopo" é sempre OLMoE-1B-7B Q4_K_M, 64 experts, top-8, 2 textos de prosa técnica, CPU, **contagens e não tempo**, salvo indicação. Números: `METRICS.md`.

## Resumo

| ID | Hipótese | Status |
|---|---|---|
| **H0** | ≥80% de prefetch hit, zero-shot, no Qwen3-30B-A3B (8 GB VRAM / 16 GB RAM), superando o cache reativo e o FATE | **ABERTA** (alvo não medido) |
| H1 | O router lens prevê bem os experts sem treino (~83% na literatura) | **SUSTENTADA** (OLMoE) |
| H2 | A precisão do lens cai gradualmente com a distância de lookahead | **SUSTENTADA** (OLMoE) |
| H3 | Adapter online (~1K tokens) leva o lens de ~83% para ~90%+ | **PARCIAL** (medido: +3 a +12 pontos de cobertura; não chega a 90% em d=2 com 8 candidatos) |
| H4 | Prefetch por lens reduz os stalls (misses de demanda) vs LRU com o mesmo cache | **SUSTENTADA em contagem** |
| H5 | Prefetchar ~n_expert_used experts é o ponto eficiente; mais compra pouco | **SUSTENTADA em contagem** |
| H6 | Dimensionar o prefetch pela confiança do lens corta transferências sem perder hit | **PARCIAL** (`theta` sim, modesto; `tau` refutada) |
| H7 | Informação temporal (token anterior) soma ao lens | **REFUTADA** (OLMoE) |
| H8 | O working set de uma janela é muito mais previsível que a rota por passo | **INCONCLUSIVA** (64 experts) |
| H9 | O prefetch é viável em banda na 3050 (bytes extras escondidos pelo compute) | **ABERTA** (decisiva) |
| H10 | O cold start (camadas 0–1, primeiro token) é coberto pelo lens + confiança | **PARCIAL/NEGATIVA** (lens fraco em 0→1; o embedding sozinho é fraco na camada 0; o histórico por token é forte, mas não é zero-shot) |
| H11 | O roteamento teacher-forced equivale ao de um decode real | **ARGUMENTADA** |
| H12 | Os resultados do OLMoE (64 experts) valem para o Qwen3-30B-A3B (128 experts) | **ABERTA** |
| H13 | Uma tabela token→experts derivada só dos pesos do modelo (sem dados) prediz o roteamento das camadas 0–1 | **ABERTA** (ideia nascida do resultado de H10; não testada) |
| H14 | Prefetch em estágios (prever longe, corrigir perto) iguala a cobertura de d=1 com a antecedência de d=3 | **ABERTA** (ideia; testável no simulador) |
| H15 | Orçamento de prefetch por camada (mais candidatos onde o lens é fraco) bate o `m` fixo com as mesmas transferências | **ABERTA** (ideia; testável no simulador) |
| H16 | Evicção ciente da predição (não despejar o que o lens aponta) reduz stalls sobre LRU | **ABERTA** (ideia; testável no simulador) |
| H17 | Com modelo > RAM, o prefetch tem de ser em 2 níveis (disco→RAM longe, RAM→VRAM perto) | **ABERTA** (argumentada; só se mede em casa) |
| H18 | A métrica certa é tok/s contra o cache nativo, não "≥ 80% de hit" | **ABERTA** (decidida pelo T1 do handoff) |
| H19 | No regime gigante (AirLLM: modelo ≫ RAM, ex. Kimi K3), o ganho dominante vem de ler o disco em velocidade cheia, não da predição | **ARGUMENTADA** (contas; nada medido) |
| H20 | Alavancas do regime gigante: motor de streaming de I/O, parte não roteada residente, verificação de vários tokens, descarte de experts pelo peso do router | **ABERTAS** |

---

## H0: hipótese central (PLANO §7)
**Enunciado:** um prefetcher zero-treino/zero-histórico/zero-profiling no llama.cpp, guiado por router lens + geometria + confiança + janela, atinge ≥80% de prefetch hit no Qwen3-30B-A3B, supera o cache reativo nativo e a heurística do FATE, e cobre o cold start.
**Evidência parcial (OLMoE, SIMULADO):** com C=16 slots (25% dos experts), prefetch de 8 e d=2, o hit de demanda nas camadas com prefetch é **0,905 / 0,892** (LRU 0,703 / 0,600); considerando **todas** as camadas, 0,854 / 0,841 (d=2) e 0,911 / 0,910 (d=1). Passa de 80% em todas as camadas até d=2 nos dois textos; d=3 só no EN (0,814 vs 0,791).
**Por que continua aberta:** não é o modelo-alvo; hit simulado não é tempo; o FATE não foi reproduzido como baseline; camadas 0–1 não têm lens.
**Muda o status:** medir no Qwen3-30B-A3B (cobertura do lens e hit com o `moe-cache` real) e o tok/s na 3050.

## H1: o lens prevê sem treino
**Literatura:** ~83% (77–89% em 6 modelos), training-free [fonte 17; PLANO §2], aplicando o router de ℓ+1 ao hidden que **entra** em ℓ.
**Medido (OLMoE):** hidden de ℓ → router de ℓ+1 (d=1), proxy C: cobertura **0,871 / 0,877** com 8 candidatos, 0,955 / 0,961 com 12 (acaso 0,125).
**Comparabilidade:** o hidden que *entra* em ℓ é `l_out[ℓ-1]`, e o alvo é ℓ+1, ou seja **d=2** na notação daqui: **0,794 / 0,783**, dentro da faixa 77–89% da literatura. *Essa correspondência é uma leitura do resumo do plano; confirmar no paper [17] antes de citar.*
**Proxies:** C (`rmsnorm(l_out[ℓ])·g[ℓ+1]`) > A (`ffn_norm[ℓ]` direto) ≈ B (`rmsnorm(ffn_inp[ℓ])·g[ℓ+1]`) em toda distância.
**Verificação:** pipeline check exato nas 16 camadas (`METRICS.md` §1).
**Limite:** um modelo. **Muda o status:** número no Qwen3-30B-A3B abaixo de ~80% (rebaixa para PARCIAL).

## H2: queda gradual com a distância
Cobertura C@8 por distância (EN / PT): d=1 0,871 / 0,877; d=2 0,794 / 0,783; d=3 0,734 / 0,705; d=4 0,690 / 0,649. Queda de ~8, ~6 e ~5 pontos por camada adicional no EN (7,7 / 6,0 / 4,4) e ~9, ~8, ~6 no PT (9,4 / 7,8 / 5,6), **desacelerando**; sem colapso até d=4 (ainda ~5× o acaso). Camadas de origem iniciais (ℓ=0–4) são as piores em qualquer d (`METRICS.md` §4).

## H3: adapter online
Do SpecPrefetch [fonte 41, "online parameter-efficient adapter"] e do PLANO §3 (marcada lá como HIPÓTESE). **Testada (`scripts/moe_lens_adapter.py`, `METRICS.md` §8).** Adapter por par (ℓ, d): correção `S0 + X·Δ` por regressão ridge (forma dual; força escolhida por hold-out *dentro* da janela de treino, nunca no teste), ajustada nos `T` primeiros tokens pontuados e avaliada nos tokens ≥ 1100 (mesmos para todo método). Comparada com o lens cru e com um baseline barato de **viés por expert** (prior de popularidade do fluxo).

Cobertura @8, janela T=1000, EN / PT (cru → viés → ridge):

| d | cru | viés | ridge | ridge−cru |
|---|---|---|---|---|
| 1 | 0,874 / 0,874 | 0,893 / 0,899 | **0,912 / 0,925** | +0,038 / +0,052 |
| 2 | 0,797 / 0,780 | 0,817 / 0,821 | **0,842 / 0,858** | +0,044 / +0,078 |
| 3 | 0,739 / 0,702 | 0,763 / 0,765 | **0,801 / 0,819** | +0,062 / +0,117 |

Com 12 candidatos (T=1000): d=1 0,979 / 0,988; d=2 0,944 / 0,959; d=3 0,916 / 0,930 (cru: 0,957 / 0,909 / 0,861 no EN; 0,960 / 0,901 / 0,831 no PT).
- **Ajuda sempre, e mais onde o lens é fraco:** o ganho cresce com a distância e se concentra nas camadas de origem iniciais (d=2, T=1000, ℓ=0: +0,104 EN / +0,207 PT; camadas de origem 5–13: +0,01 a +0,05 no EN e +0,04 a +0,09 no PT).
- **Poucos tokens bastam:** T=256 já dá a maior parte (d=2 EN: +0,039 com 256 vs +0,044 com 1000); no PT cresce mais com T.
- **Cerca de metade do ganho é só popularidade** (o viés, que um cache por recência/frequência já conhece): d=2 EN viés +0,020 vs ridge +0,044. A parte que depende do hidden state é a diferença ridge−viés.
- **Contra a alegação do plano ("~83% → ~90%+"):** o d=2 é o análogo do lens da literatura (H1); aí o cru é 0,78–0,80 e o ridge chega a 0,84–0,86 com 8 candidatos (0,94–0,96 com 12): sobe bastante, **mas não a 90% com 8 candidatos**. Em d=1 passa de 0,91, mas o cru já era 0,87.
- **Isto não é zero-history:** usa o histórico de ativação *deste* fluxo (D9). É o que o SpecPrefetch [fonte 41] propõe.
- **Custo (ARGUMENTADO, aritmética, não medido):** o ajuste é uma vez por par; ~T²·2048 multiplicações-soma por par só para a matriz de Gram (T=256: ~0,13 G; T=1000: ~2 G; a resolução do sistema soma ~T³/3), 42 pares nos três d; o Δ armazenado é 2048×64 floats = 0,5 MiB por par (~21 MiB no total) e aplicá-lo custa um matvec do tamanho do próprio lens.
**Limites:** um modelo, dois textos, um fluxo contínuo (deriva de distribuição ao longo de um fluxo mais longo não testada), janela de teste logo após a de treino, adapter linear. **Muda o status para SUSTENTADA:** repetir no Qwen3-30B-A3B e em fluxos longos/de outros domínios.

## H4: o prefetch reduz stalls
SIMULADO, C=16 (25%), prefetch de 8, valores EN / PT:

| d | stalls prefetch | stalls LRU | redução |
|---|---|---|---|
| 1 | 0,50 / 0,49 | 2,49 / 3,25 | 80% / 85% |
| 2 | 0,76 / 0,86 | 2,38 / 3,20 | 68% / 73% |
| 3 | 0,96 / 1,17 | 2,31 / 3,19 | 58% / 63% |
| 4 | 1,09 / 1,37 | 2,26 / 3,16 | 52% / 57% |

Com cache maior o ganho encolhe (C=32, 50%: LRU já em 0,909 em d=2 no EN). **Limites:** assume prefetch concluído a tempo; LRU simulado, não o LRFU do `moe-cache`; camadas < d rodam como LRU puro.

## H5: m ≈ n_expert_used é o ponto eficiente
C=16, d=2, EN: m=8→12 compra +3,4 pontos de hit por **+55%** de transferências (3,61→5,60); m=16 chega a 8,14 transferências (3,4× o LRU, 2,3× o m=8) para 0,947 de hit. Prefetch usado: 73% (m=8) vs 55% (m=12) vs 44% (m=16). **Limite:** o "ponto ótimo" depende do custo real da banda (H9).

## H6: tamanho do prefetch por confiança
A distribuição do lens é **achatada** (prob. média 0,416 / 0,411 nos top-8; 0,107 / 0,101 no top-1), então a confiança é um sinal fraco.
- **`theta t`** (prefetchar todo expert com prob. ≥ t): com as **mesmas transferências** de um `fixed m` (interpolado), tem menos stalls. C=16, d=2: `theta 0.03` (≈6,3 experts) 0,98 stalls a 2,98 transferências no EN (ganho +0,16 = 14%) e 1,17 a 3,96 no PT (+0,12 = 9%). Nos 12 casos (C∈{16,24} × d∈{1,2,3}), `theta 0.03` e `0.05` ganham entre **+5% e +17%** de stalls. Ganho em 23 de 48 pontos (EN) e 24 de 48 (PT); nos demais é ~0 (limiares baixos ≈ `fixed 16`) ou levemente negativo (2 e 3 pontos).
- **`tau t`** (massa acumulada): **nunca melhor que `fixed m`**: 0 de 84 pontos (42 por texto) com ganho > 0,005 stalls; piores casos −0,61 (EN) e −0,73 (PT); só empata perto de m=16, onde se confunde com `fixed 16`.
- **Trade-off útil:** `theta 0.03` corta 59% / 63% dos stalls do LRU por +25% / +24% de transferências (C=16, d=2); o `fixed 8` corta 68% / 73% por +52% / +43%. O retorno marginal dos experts extras é baixo.
**Limites:** limiares varridos em grade, não ajustados, mas escolhidos olhando os mesmos dois textos; confirmar fora da amostra.

## H7: temporal soma ao lens (REFUTADA no OLMoE)
Lens C@8 ∪ experts do token anterior: 0,925 (12,5 experts) EN, 0,929 (12,9) PT, **abaixo** do lens sozinho com 12 candidatos (0,955 / 0,961). Num LRU o token anterior já está residente, então prefetchá-lo é redundante.

## H8: previsibilidade da janela (INCONCLUSIVA)
Literatura: o conjunto de experts de uma janela de 64 tokens é 0,89–0,96 previsível [fonte 17]. No OLMoE a janela de 64 tokens cobre 0,985 / 0,986 dos experts do token seguinte, mas com **46,5 / 54,1 dos 64 experts** (73% / 85% de todos eles; acaso nesse tamanho 0,726 / 0,845): com 64 experts por camada o resultado é quase trivial. Janela 16: 0,917 / 0,893 com 33,2 / 38,7 experts (acaso 0,519 / 0,605). **Só um modelo com muito mais experts (128+) testa isto.**

## H9: viabilidade de banda na 3050 (ABERTA, a mais decisiva)
O prefetch **troca stalls por transferências**: no exemplo C=16, d=2, m=8 (EN, 14 camadas com prefetch) ~197 MiB/token contra ~130 MiB do LRU (1 expert = 3,89 MiB no OLMoE), mas só ~10,6 experts no caminho crítico contra ~33. Se o link (PCIe) for o gargalo, os bytes extras pioram em vez de ajudar. ARGUMENTADO: o tempo por token tende a ~`max(compute, transferência) + stalls`. **Estimativa grosseira do plano para o Qwen3-30B-A3B:** transferir ~31 MB/camada ≈ 2–3 ms contra ~1 ms de compute por camada, o que sugere precisar de d>1. **Não medido.** **Muda o status:** medir na 3050 o tempo de cópia de um expert e o compute por camada; ligar o prefetch no `moe-cache` e medir tok/s.

## H10: cold start
O lens não existe para a camada 0 e é o mais fraco em 0→1 (C@8 0,646 / 0,662; a maior perda de d é nas camadas iniciais). O PLANO §7 aposta em lens + confiança para o cold start; **o dado do OLMoE não sustenta isso para as primeiras camadas**.

**Testado o embedding do token como sinal alternativo** (`scripts/moe_cold_start.py`, `METRICS.md` §7). O router da camada t é aplicado a `rmsnorm(embedding)·g[t]` (o embedding é o hidden que entra na camada 0 e é conhecido antes de qualquer cálculo). O embedding offline foi **validado exatamente** contra o `attn_norm-0` que o llama.cpp calculou (erro 6e-8; `data/embedding-check.txt`). Cobertura @8, EN / PT (acaso 0,125):

| Camada | router no embedding | lens da camada anterior (d=1) | histórico do mesmo token (já visto) |
|---|---|---|---|
| 0 | 0,180 / 0,197 | n/a | 0,620 / 0,518 |
| 1 | 0,295 / 0,334 | 0,646 / 0,662 | 0,670 / 0,645 |
| 2 | 0,367 / 0,395 | 0,785 / 0,785 | 0,749 / 0,730 |
| 3 | 0,324 / 0,363 | 0,842 / 0,846 | 0,746 / 0,692 |

- **Camada 0 pelo embedding é fraco:** só ~1,4–1,6× o acaso (@8); em @16, 0,302 / 0,332 contra acaso 0,25. Nas camadas 1–3 o lens da camada anterior é muito melhor que o embedding.
- **O histórico por token é forte na camada 0:** nos tokens cujo id já apareceu no fluxo (75,2% / 70,7% dos tokens pontuados), os experts que o mesmo token usou da última vez cobrem 0,620 / 0,518 dos reais; a política "histórico onde há, senão embedding" dá 0,508 / 0,421 (contra 0,180 / 0,197 só com o embedding). O roteamento da camada 0 é, portanto, muito específico da **identidade do token**, mas o router aplicado ao embedding cru não captura isso.
- **Causa NÃO testada:** uma hipótese é que a atenção da camada 0 altera o residual antes do router (a entrada do router é `norm(emb + attn(emb))`, não `norm(emb)`), mas isso não foi medido.
- **Histórico não é zero-shot** (D9): serve como referência e como pista (H13).
**Conclusão:** para as camadas 0–1 o dado do OLMoE **não** sustenta "lens + confiança cobre o cold start"; a única fonte forte encontrada é a identidade do token via memória do fluxo.

## H11: teacher-forced ≈ decode (ARGUMENTADA)
O modelo é causal: o hidden e o roteamento do token t dependem só dos tokens ≤ t, logo reexecutar o texto em ordem dá o roteamento que um decode produziria **para esses mesmos tokens** (a menos de diferenças numéricas entre kernels de prefill em lote e decode incremental, não verificadas). **Não cobre** o texto gerado pelo próprio modelo, cuja distribuição pode diferir. **Muda o status:** captura durante geração real e comparação.

## H12: transferência para o Qwen3-30B-A3B
O alvo tem 128 experts/camada (vs 64): o acaso em top-8 cai de 12,5% para 6,25%, e a janela deixa de ser quase "todos os experts". Pode ir para qualquer lado. **Não medido.** Não cabe confortavelmente nos 16 GB do dev; fazer em casa ou com quant menor.

---

## H13: tabela token→experts derivada só dos pesos (ABERTA; ideia)
**Motivação:** o histórico por token prediz a camada 0 (H10: 0,62 / 0,52 quando já visto) mas exige ter visto o token. Se o roteamento do modelo *para cada token do vocabulário, isolado* (rodar as primeiras camadas num contexto de 1 token) predisser o roteamento em contexto, uma tabela de ~50 mil tokens × top-8 (~0,4 MB por camada em ids de 1 byte) viria só dos pesos, **sem dados**. Fronteira da definição de zero-shot (D9): é um pré-cálculo do próprio modelo, não profiling de dados; teria de ser rotulada assim.
**Não testada.** Como testar aqui: modo da ferramenta de captura que roda cada token distinto como sequência de 1 token (limpando a KV entre eles) e compara o top-k isolado com o top-k em contexto, camada a camada. **Muda o status:** cobertura em contexto da tabela isolada, por camada.

## H14–H18: alavancas para chegar à meta (ideias, **nenhuma testada**; nascidas dos resultados acima e da leitura do `moe-cache`)

**H14. Prefetch em estágios.** A predição melhora conforme a camada de origem se aproxima: no OLMoE, cobertura @8 de 0,87 (d=1) contra 0,73 (d=3). Em vez de escolher uma distância fixa, prever em d=3 (dá tempo de copiar) e **corrigir** em d=2 e d=1, copiando só a diferença e cancelando o que ainda não saiu. Custo: transferências desperdiçadas dos palpites errados. Teste no dev: estender `moe_cache_sim.py` com uma fila de prefetch por estágios e comparar stalls × transferências com `fixed 8` em d=2 e d=3. **Muda o status:** stalls de d=3 caírem para perto dos de d=1 sem somar transferências demais.

**H15. Orçamento por camada.** O lens é desigual: 0,65 em 0→1 contra 0,95 em 12→13 (EN, d=1). Um `m` fixo gasta transferências onde a predição já é boa e falta onde é fraca. Teste: `m` por camada proporcional à incerteza medida (ex.: menor cobertura ⇒ maior `m`) com o mesmo total de transferências do `fixed 8`. Relaciona-se com H6 (`theta`, que decide por confiança por token e deu 5–17%).

**H16. Evicção ciente da predição.** O LRU simulado pode despejar um expert que o lens acabou de apontar para as próximas camadas. Teste: proteger do despejo os experts previstos para as camadas seguintes (e comparar com LRU puro). O cache real usa LRFU (`src/llama-moe-cache.cpp`), então o ganho real pode ser outro: confirmar contra o hit rate nativo do T1.

**H17. Dois níveis de memória.** O Qwen3-30B-A3B Q4_K_M (18,56 GB) não cabe nos 16 GB de RAM: parte dos misses vem do **disco**, bem mais lento que a RAM. O simulador tem um nível de cache só. Lens a distâncias maiores (menos preciso, mas com mais tempo) serviria o nível disco→RAM, e o lens curto o nível RAM→VRAM. A `docs/moe-cache.md` já tem I/O direto para o caso modelo > RAM, mas **sem predição**. Só se mede em casa.

**H18. A métrica.** "≥ 80% de hit" não é velocidade: um miss custa ~(bytes do expert)/(banda), e hit rate depende do tamanho do cache. O FATE reporta 99,5% de hit na classe de hardware que quase comporta o modelo [fonte 25; não reproduzido]. O critério que importa ao usuário é **tok/s** com o mesmo hardware, contra o cache nativo reativo; o hit serve de diagnóstico. **Muda o status:** T1 do handoff (hit rate e tok/s do cache nativo no Qwen3).

## H19–H20: o regime gigante (a motivação original: AirLLM roda o Kimi K3 em ~4 GB de VRAM a 292 s/token)

**Por que isto está separado:** tudo o que medi (OLMoE em CPU) e o teste de casa (Qwen3-30B-A3B na 3050) são do regime "o modelo quase cabe": os experts estão na RAM e o gargalo é o PCIe. O AirLLM está noutro regime: o modelo é **muito maior que a RAM** e o gargalo é o **disco**. O plano já tratava o K3 só como ilustração ("a classe usável é 30B-A3B", §3.6 e §4.4); o objetivo do usuário é acelerar justamente o regime do AirLLM. **Os testes atuais medem só o regime do 30B.**

**H19. Contas (config oficial do K3 em HF `moonshotai/Kimi-K3` e arXiv 2607.24653; bits e divisão são minha suposição; NADA foi medido):**

| Item | Valor |
|---|---|
| Camadas / experts roteados por camada / ativos por token | 93 (1 densa + 92 MoE) / 896 / 16 (+ 2 compartilhados) |
| Um expert (3 matrizes 3584×3072, MXFP4 a 4,25 bpw) | 33,0 M parâmetros ≈ **17,5 MB** |
| Experts roteados no modelo | 82.432 ≈ 1,45 TB (confere com o checkpoint de ~1,5 TB) |
| Lidos por token: experts roteados ativos | 92 × 16 × 17,5 MB ≈ **25,8 GB** |
| Lidos por token: o resto ativo (atenção, compartilhados, projeções) | 104,2 B − 48,6 B = 55,6 B params ≈ **29,5 GB** (não roteado: não se prevê nem se evita) |
| Total por token | ≈ 55 GB (o plano já dizia ~55 GB) |
| Tempo só de leitura a 0,19 / 3 / 7 GB/s | 291 s / 18 s / 7,9 s |

- **292 s/token é 0,19 GB/s** (55 GB ÷ 292 s; é conta do plano, não medição independente). O ganho de ~37× do "degrau 1" vem de ler a 7 GB/s: engenharia de I/O, **sem prever nada**.
- **Predição não reduz bytes.** Ela só esconde latência, e aqui o compute (~208 GFLOP por token; centésimos de segundo) é desprezível frente a ~8 s de I/O; então o que há para esconder é pouco (limite superior = compute ÷ I/O; compute **não medido**). E um palpite errado **gasta banda de disco**, que é o recurso escasso: nesse regime o prefetch pode piorar.
- **Cache não resolve:** 16 GB guardam 911 dos 82.432 experts roteados (1,1%), ~10 por camada contra 16 exigidos por token. Por isso as linhas 2a–2c da escada do plano para o K3 estão erradas (errata no plano). A localidade temporal do OLMoE (token anterior cobre ~0,41–0,47) **não** pode ser extrapolada para 896 experts sem medir.
- **Existe suporte no fork:** `src/models/kimi-k3.cpp` e `kimi-k31.cpp` (`LLM_ARCH_KIMI_K3`, `KIMI_K31`). Não testei se carregam nem se existe um GGUF do K3. **O checkpoint tem ~1,5 TB: é preciso espaço em disco para testar** (e há degraus intermediários, MoE de dezenas a ~100+ GB, com o mesmo regime).
- **Muda o status:** medir a leitura real do SSD com leituras de ~17 MB em paralelo (o teto de tudo isto); implementar o motor de streaming e medir s/token num MoE ≫ RAM.

**Candidatos de 30 a 70B para o regime** (conta a partir dos configs oficiais e dos tamanhos de GGUF do Hugging Face, em `data/candidates.txt`; nada medido): o que importa é (a) o arquivo ser bem maior que a RAM (senão o cache do SO esconde o disco), (b) a parecença com o K3 (esparsidade K/E de ~2%, experts pequenos), (c) o suporte no fork. `qwen3next` e `glm4-moe` existem em `src/models/`. Pela tabela: Qwen3-Next-80B-A3B (512 experts, 10 ativos, arquivo ~48 GB) e gpt-oss-120b (~63 GB, 4 de 128) são os mais parecidos em esparsidade; GLM-4.5-Air (~73 GB) lê ~11 GB por token, ~4× mais, e é o que mais se aproxima do regime pesado. Escolha final depende do disco livre do usuário.

**H20. Alavancas do regime gigante, em ordem do que a conta sugere (tudo ABERTO, nada testado):**
1. **Motor de streaming de I/O** (C++, leitura direta e paralela só dos experts ativos, memória pinned para o upload, sobreposto à GPU): ~37× na conta acima. É o que o AirLLM não faz. O `moe-cache` do fork já tem I/O direto para modelo > RAM (`docs/moe-cache.md`), mas sem predição e sem medição para este caso.
2. **Parte não roteada residente:** os ~29,5 GB por token de atenção/compartilhados cabem melhor com mais RAM; cada GB residente sai da conta do disco.
3. **Verificar vários tokens por leitura** (decodificação especulativa / MTP): amortiza os ~29,5 GB não roteados; os experts roteados quase não se amortizam (a união esperada de 8 tokens × 16 de 896 é ≈ 120 experts contra 128 separados, se o roteamento for ~uniforme; cálculo, não medição). Ganho ≤ ~2× na conta; aceitação do rascunho não medida.
4. **Descartar experts de menor peso do router** (por exemplo, usar 12 de 16 quando a confiança for alta): corta bytes, mas **muda a saída do modelo** (perda de qualidade a medir).
5. **Hardware:** SSD mais rápido ou 2 em paralelo; mais RAM.
6. **Predição (o que construí):** secundária neste regime; seu valor principal é o regime do 30B (PCIe/RAM), e como ferramenta para decidir *o que não ler*.

**Alavancas fora da predição (já existem no repositório; medir no T1):** `--moe-cache-cpu-share` (a CPU computa parte dos misses em vez de esperar o upload) e experts em memória pinned (`-lm none`/`mlock`) para o upload em velocidade cheia (`docs/moe-cache.md`).

---

## Caminhos fechados pela literatura (não testados aqui)
- **Pesos/espectro dos experts para prever o roteamento:** desconexão peso×ativação [fontes 28–30; PLANO §4.1]. Fica só como opção arriscada para *servir* expert frio, fora do núcleo.
- **"Zero-shot a partir do nada":** impossível; o hidden state atual é sempre necessário [PLANO §4.2].
- **Decision model (Julia/Jev) como preditor de rota:** ferramenta errada; vale só como padrão de camada de confiança [PLANO §4.3, §8.5].

## Riscos transversais
Um modelo e dois textos de prosa técnica; contagens sem tempo; LRU em vez do LRFU real; ordem de decode fixa; limiares escolhidos nos mesmos textos em que são avaliados.
