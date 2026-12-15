# Hipóteses: status, evidência e o que muda o status

Rótulos: **SUSTENTADA** (medido/simulado, no escopo indicado), **REFUTADA** (medido, no escopo), **PARCIAL**, **ABERTA** (não testada), **ARGUMENTADA** (raciocínio, não testada).
"Escopo" é sempre OLMoE-1B-7B Q4_K_M, 64 experts, top-8, 2 textos de prosa técnica, CPU, **contagens e não tempo**, salvo indicação. Números: `METRICS.md`.

## Resumo

| ID | Hipótese | Status |
|---|---|---|
| **H0** | ≥80% de prefetch hit, zero-shot, no Qwen3-30B-A3B (8 GB VRAM / 16 GB RAM), superando o cache reativo e o FATE | **ABERTA** (alvo não medido) |
| H1 | O router lens prevê bem os experts sem treino (~83% na literatura) | **SUSTENTADA** (OLMoE) |
| H2 | A precisão do lens cai gradualmente com a distância de lookahead | **SUSTENTADA** (OLMoE) |
| H3 | Adapter online (~1K tokens) leva o lens de ~83% para ~90%+ | **ABERTA** (não testada) |
| H4 | Prefetch por lens reduz os stalls (misses de demanda) vs LRU com o mesmo cache | **SUSTENTADA em contagem** |
| H5 | Prefetchar ~n_expert_used experts é o ponto eficiente; mais compra pouco | **SUSTENTADA em contagem** |
| H6 | Dimensionar o prefetch pela confiança do lens corta transferências sem perder hit | **PARCIAL** (`theta` sim, modesto; `tau` refutada) |
| H7 | Informação temporal (token anterior) soma ao lens | **REFUTADA** (OLMoE) |
| H8 | O working set de uma janela é muito mais previsível que a rota por passo | **INCONCLUSIVA** (64 experts) |
| H9 | O prefetch é viável em banda na 3050 (bytes extras escondidos pelo compute) | **ABERTA** (decisiva) |
| H10 | O cold start (camadas 0–1, primeiro token) é coberto pelo lens + confiança | **PARCIAL/NEGATIVA** (lens fraco em 0→1) |
| H11 | O roteamento teacher-forced equivale ao de um decode real | **ARGUMENTADA** |
| H12 | Os resultados do OLMoE (64 experts) valem para o Qwen3-30B-A3B (128 experts) | **ABERTA** |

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
Do SpecPrefetch [fonte 41, "online parameter-efficient adapter"] e do PLANO §3 (marcada lá como HIPÓTESE). **Não implementada nem testada.** Seria o caminho para subir a cobertura em d ≥ 2 (onde a queda dói). **Muda o status:** treinar um adapter por camada nos primeiros ~1K tokens e medir a cobertura nos seguintes.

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
O lens não existe para a camada 0 e é o mais fraco em 0→1 (C@8 0,646 / 0,662; a maior perda de d é nas camadas iniciais). O PLANO §7 aposta em lens + confiança para o cold start; **o dado do OLMoE não sustenta isso para as primeiras camadas**. Sinal alternativo (embedding do token, histórico curto) é próximo passo.

## H11: teacher-forced ≈ decode (ARGUMENTADA)
O modelo é causal: o hidden e o roteamento do token t dependem só dos tokens ≤ t, logo reexecutar o texto em ordem dá o roteamento que um decode produziria **para esses mesmos tokens** (a menos de diferenças numéricas entre kernels de prefill em lote e decode incremental, não verificadas). **Não cobre** o texto gerado pelo próprio modelo, cuja distribuição pode diferir. **Muda o status:** captura durante geração real e comparação.

## H12: transferência para o Qwen3-30B-A3B
O alvo tem 128 experts/camada (vs 64): o acaso em top-8 cai de 12,5% para 6,25%, e a janela deixa de ser quase "todos os experts". Pode ir para qualquer lado. **Não medido.** Não cabe confortavelmente nos 16 GB do dev; fazer em casa ou com quant menor.

---

## Caminhos fechados pela literatura (não testados aqui)
- **Pesos/espectro dos experts para prever o roteamento:** desconexão peso×ativação [fontes 28–30; PLANO §4.1]. Fica só como opção arriscada para *servir* expert frio, fora do núcleo.
- **"Zero-shot a partir do nada":** impossível; o hidden state atual é sempre necessário [PLANO §4.2].
- **Decision model (Julia/Jev) como preditor de rota:** ferramenta errada; vale só como padrão de camada de confiança [PLANO §4.3, §8.5].

## Riscos transversais
Um modelo e dois textos de prosa técnica; contagens sem tempo; LRU em vez do LRFU real; ordem de decode fixa; limiares escolhidos nos mesmos textos em que são avaliados.
