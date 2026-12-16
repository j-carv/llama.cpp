# ESPEC — Motor de streaming de camadas + experts (P05)

**Estado:** proposta de desenho (Tech Lead). Não implementado. **Depende de:** D15 (objetivo), P01 (bytes/token medidos), P02-pod (teto de disco ~3 GB/s).
**Fora de escopo:** prefetch preditivo de experts (secundário desde D15; entra depois, se o streaming de camadas não bastar).

## 1. Objetivo (D15, resumo)
Rodar como o AirLLM (modelo muito maior que RAM+VRAM, pesos no disco) sem a lentidão dele. O AirLLM faz 292 s/token no K3 porque lê uma camada, calcula, e só então lê a próxima (~0,19 GB/s efetivos). A cura é engenharia de I/O: blocos grandes, leituras paralelas, I/O direto e **pipeline** — ler a camada ℓ+1 enquanto a ℓ calcula. Tempo alvo: ~`max(I/O, cálculo)` por camada. A ordem das camadas densas é fixa: **não é preciso prever nada** para a parte densa.

## 2. Os dois fluxos de bytes (P01 medido, K3 `UD-Q8_K_XL`)
| Fluxo | GB/token | Comportamento |
|---|---|---|
| Experts roteados | 25,8 | Poucos por camada (16 de 896), mudam a cada token. Hoje cobertos pelo `moe-cache` (reativo). |
| Não roteados | 112,3 | Atenção, shared experts, saída, projeções do MoE latente. **Os mesmos em todo token.** Hoje: só mmap (falha de página). **É o alvo deste motor.** |

Total: 138,2 GB/token. A 3 GB/s (teto medido no pod): ~46 s/token só de leitura. O motor não muda os bytes; muda a **vazão efetiva** (chegar perto do teto) e a **sobreposição** (esconder I/O atrás de cálculo).

## 3. Requisitos
- **R1.** Pesos não roteados **não residentes**: nunca manter o tensor denso inteiro em RAM/VRAM; só a janela de trabalho (camada atual + próxima).
- **R2.** Leitura com **I/O direto** (sem cache do SO), blocos grandes (≥3 MiB, tamanho de expert), múltiplas leituras em paralelo. Reuso do caminho validado pelo `llama-moe-io-bench` (P02).
- **R3.** **Pipeline**: a leitura da camada ℓ+1 (densa) começa assim que a ℓ começa a calcular; a ℓ+1 tem de estar pronta quando a ℓ termina (ou o stall é contabilizado).
- **R4.** Experts continuam no `moe-cache` existente (reativo) nesta fase; o motor não pode piorar o hit rate dele.
- **R5.** Saída idêntica ao baseline com temperatura 0 (P08): o streaming não pode mudar nenhum byte calculado.
- **R6.** Hardware como parâmetro (D14): tamanho de bloco, paralelismo, profundidade do pipeline e tamanho do cache vêm de medição (`moe-io-bench`), nunca hardcoded para uma máquina.
- **R7.** Fallback seguro: se o I/O direto falhar no FS, erro claro (não cair para mmap silenciosamente); se o modelo couber em RAM, o motor desliga e usa o caminho atual.

## 4. Arquitetura
```
Disco --(I/O direto, N paralelas)--> buffer pinned duplo [A|B] (host)
        camada ℓ em A calculando na GPU/CPU  ||  camada ℓ+1 sendo lida em B
        troca A<->B a cada camada (pipeline)
Experts: moe-cache existente (GPU), misses via I/O direto (caminho atual, docs/moe-cache.md)
```

- **Janela de trabalho densa:** 2 camadas (atual + próxima). Nada além disso residente.
- **Granularidade de leitura:** por tensor denso da camada (atenção Q/K/V/O, FFN denso, normas), em blocos alinhados a 4096, com as mesmas regras de alinhamento do bench.
- **Paralelismo:** N leituras concorrentes (padrão = nº de threads do `moe-cache`, 8; calibrar com o bench).
- **Sincronização:** a camada ℓ+1 só é entregue ao cálculo quando todos os seus bytes verificados estão no buffer (checksum do GGUF por tensor, se disponível; senão, contagem de bytes + offsets).
- **Evicção:** ao trocar A<->B, o buffer da camada ℓ-1 é liberado imediatamente (ou reutilizado para ℓ+2). Sem LRU para densos: a ordem é conhecida.

## 5. Integração com o llama.cpp (a verificar no código antes de implementar)
- **Carregamento (`-lm`):** os tensores densos das camadas MoE devem ser abertos em modo que **não** os torne residentes (nem mmap com page-cache quente, nem mlock). Ponto de apoio possível, NÃO verificado: `docs/moe-cache.md` diz que o cache aceita buffers de aplicação que leem do arquivo sob demanda — verificar se serve para densos ou se é só para experts.
- **Grafo (`llama-graph`):** inserir a barreira "camada ℓ+1 pronta" antes do cálculo de cada camada densa; disparar a leitura de ℓ+2 ao iniciar ℓ+1.
- **K3:** atenção híbrida (MLA+KDA) e MoE latente passam por `build_moe_ffn` (verificado em `src/models/kimi-k3.cpp`), então o caminho de experts vale; a parte densa do K3 (atenção + `ffn_routed_*` + shared) é o que este motor cobre.
- **Não mexer:** política de evicção do `moe-cache`, seleção de experts, quantização. Só o caminho de leitura dos densos.

## 6. Calibração (sem chute)
Antes de codar o motor, rodar `llama-moe-io-bench` na máquina-alvo e fixar: tamanho de bloco (o que sustenta o teto), paralelismo (onde o ganho satura) e latência p99 (para dimensionar a profundidade do pipeline). Esses três números entram no README da medição e são repetidos a cada máquina nova.

## 7. Validação (na ordem, cada etapa com ≥3 repetições)
1. **Equivalência (P08):** mesmos tokens que o baseline, temperatura 0, prompt curto, Qwen3-32B denso. Qualquer divergência aborta.
2. **Denso (Qwen3-32B):** s/token e GB/s efetivos vs baseline mmap; fração do teto do disco atingida.
3. **MoE (Qwen3-30B-A3B):** idem; o ganho vem dos densos, os experts ficam no `moe-cache` reativo.
4. **K3 completo:** baseline vs motor, mesma máquina, mesmo disco.
5. **AirLLM executado:** mesma máquina, mesmo modelo (P07) — única comparação direta válida.

## 8. Riscos e questões abertas
- Se o cálculo por camada for mais lento que a leitura, o pipeline não ganha nada (o tempo vira cálculo). Medir `max(I/O, cálculo)` por camada no baseline antes de prometer.
- `OVERLAPPED` no Windows vs `io_uring` no Linux para a fila de leitura: começar com threads bloqueantes (como o bench e o `moe-cache`); `io_uring` só se medição mostrar gargalo.
- Atenção com KV gigante: o KV do decode também compete por RAM; dimensionar a janela (2 camadas) contra o KV do contexto-alvo.
- Se o FS não suportar I/O direto (ex.: overlay em alguns setups), o motor recusa e usa o caminho atual (R7) — sem fallback silencioso.
