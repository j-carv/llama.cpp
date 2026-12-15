# airllm-integration — registro do motor MoE preditivo (llama.cpp)

Pasta de rastreabilidade do projeto: **tudo o que foi medido, decidido, hipotetizado e tentado**, para não perdermos o fio.

> O nome da pasta foi escolhido pelo usuário. O conteúdo é o motor de inferência MoE **preditivo, derivado do llama.cpp**, que reimplementa em C++ a ideia de *streaming por camada/expert* do AirLLM; **não usa o código do AirLLM** (ver `DECISIONS.md`, D1).
> Plano original: [`../PLANO-motor-moe-preditivo.md`](../PLANO-motor-moe-preditivo.md). Diário curto: [`../PROGRESS.md`](../PROGRESS.md).

**Regra de manutenção:** toda medição nova entra aqui no mesmo dia: dados em `data/`, comando em `EXPERIMENTS.md`, hipótese afetada em `HYPOTHESES.md`, e `METRICS.md` regerado (nunca editado à mão).

---

## 1. Estado em 2026-12-15

- **Objetivo:** rodar modelos MoE grandes em hardware modesto (alvo: RTX 3050 8 GB VRAM + 16 GB RAM) prevendo **quais experts carregar antes de precisarem**, sem treino, sem histórico de ativação e sem profiling offline (*zero-shot*, definição em `DECISIONS.md` D10).
- **Feito e verificado:** build do llama.cpp (fork `j-carv/llama.cpp`) com MSVC; ferramenta de captura de roteamento (`llama-moe-route-probe`); análise offline do *router lens*; simulação de cache LRU com prefetch; políticas de prefetch com tamanho variável; teste do embedding do token como sinal de cold start; adapter online do lens. Tudo no **OLMoE-1B-7B** (64 experts, top-8) em CPU.
- **Hipótese central (H0) continua ABERTA.** O alvo é o Qwen3-30B-A3B (128 experts) na 3050; só o OLMoE foi medido, e **nada foi medido em GPU, em tempo ou em tok/s**.
- **O que o OLMoE sustenta até aqui:** o router lens prevê bem sem treino; um prefetch guiado por ele reduz muito as cargas síncronas **em contagem**, ao custo de mais transferências. Se esse custo de banda compensa é a pergunta decisiva e só a 3050 responde (H9).
- **Código e documentação commitados e publicados** na branch `moe-predictive` do fork `j-carv/llama.cpp` (ver §5).

## 2. Resultados-chave (OLMoE-1B-7B Q4_K_M, 3000 tokens por texto; EN / PT)

Fonte de cada número: `METRICS.md` (seção entre parênteses). **Os dois textos são prosa técnica** (README+início do `build.md` em inglês; seções 0–4.1 do plano em português), **sem código nem chat**: generalização entre domínios **não foi testada** (ver `data/corpus-coverage.txt`).

| Medida | EN / PT | Seção |
|---|---|---|
| Pipeline: top-k recomputado == gravado | 100% dos tokens, 16 camadas, ambos | §1 |
| Router lens ℓ→ℓ+1, cobertura dos 8 experts reais com 8 candidatos (acaso 12,5%) | 0,871 / 0,877 | §2 |
| Idem com 12 candidatos | 0,955 / 0,961 | §2 |
| Lens a **d=2** camadas (≈ o "lens" do paper, ver H1) com 8 candidatos | 0,794 / 0,783 | §4 |
| Lens a d=4, 8 candidatos | 0,690 / 0,649 | §4 |
| Pior par de camadas (0→1), 8 candidatos | 0,646 / 0,662 | §2 |
| Token anterior sozinho (8 experts) | 0,465 / 0,412 | §3 |
| Cache LRU C=16 slots (25%), d=2, prefetch de 8: hit de demanda nas camadas ≥2 | 0,905 / 0,892 (LRU: 0,703 / 0,600) | §5 |
| Mesmo caso: stalls por camada-token | 0,76 / 0,86 (LRU: 2,38 / 3,20) | §5 |
| Mesmo caso: transferências por camada-token | 3,61 / 4,59 (LRU: 2,38 / 3,20) | §5 |
| Política `theta 0.03` (≈6,3 experts), C=16, d=2: stalls / transferências | 0,98 / 2,98 e 1,17 / 3,96 | §6 |
| `theta` vs `fixed m` com as mesmas transferências | 14% / 9% menos stalls (faixa nos 12 casos: 5–17%) | §6 |
| `tau` (massa acumulada) vs `fixed m` | nunca melhor: 0 de 84 pontos com ganho > 0,005 (só empata perto de m=16) | §6 |
| **Cold start**, camada 0 pelo router no embedding do token, 8 candidatos (acaso 0,125) | 0,180 / 0,197 (fraco; embedding validado, erro 6e-8) | §7 |
| Camada 0 pelo histórico do mesmo token (**não** zero-shot), tokens já vistos | 0,620 / 0,518 | §7 |
| **Adapter online** (ridge, T=1000), cobertura @8 em d=2: cru → adapter | 0,797 → 0,842 / 0,780 → 0,858 | §8 |
| Mesmo adapter, d=1 e d=3 (ganho sobre o cru) | +0,038 / +0,052 e +0,062 / +0,117 | §8 |
| Parte do ganho do adapter que é só popularidade (viés por expert), d=2 | +0,020 / +0,041 de +0,044 / +0,078 | §8 |

**Contagens, não tempo.** A simulação assume que o prefetch termina antes do uso e não mede banda real.

## 3. Mapa de arquivos

| Arquivo | Conteúdo |
|---|---|
| `README.md` | este índice, estado e como reproduzir |
| `METRICS.md` | **todas** as tabelas de métricas, **geradas** de `data/` por `scripts/moe_docs.py report` |
| `HYPOTHESES.md` | hipóteses H0–H12 com status, evidência e o que mudaria o status |
| `EXPERIMENTS.md` | diário cronológico: comandos exatos, entradas, saídas, durações, erros e correções |
| `DECISIONS.md` | decisões de projeto (D1–D10) com motivo e consequência |
| `ENVIRONMENT.md` | máquinas, toolchain, caminhos, proveniência do repo e do modelo, armadilhas do Windows |
| `LITERATURE.md` | as 53 fontes do ledger e o que o projeto tira de cada uma |
| `data/<conjunto>/` | dados pequenos e reproduzíveis de cada captura (abaixo) |
| `data/corpus-coverage.txt` | quanto de cada texto os 3000 tokens realmente cobrem |
| `data/embedding-check.txt` | validação exata do embedding offline (erro 6e-8 contra o `attn_norm-0` do llama.cpp) |
| `.gitattributes` | mantém os `corpus.txt` byte-exatos (o EN tem CRLF) |
| `tools/` | scripts `.bat` de build (antes só em `C:\dev`), diff dos patches no fork, script de cobertura do corpus |

`data/olmoe-en/` e `data/olmoe-pt/` contêm: `meta.txt`, `topk.npy` (int16 `[camada, token, expert]`, os experts escolhidos), `tokens.npy` (ids), `corpus.txt` (o texto de entrada completo), `analysis.json`/`cache_sim.json`/`policy_sim.json` (resultados) e `analysis.txt`/`cache_sim.txt`/`policy_sim.txt` (a saída literal dos scripts).
**Não guardados:** os hidden states (`l_out`, `ffn_inp`, `ffn_norm`, ~1,2 GB por captura) e os logits do router. Regenerar com `llama-moe-route-probe` (~1,5–3 min por 3000 tokens). `*.bin` é ignorado pelo `.gitignore` do repo, por isso `.npy`.

## 4. Como reproduzir

Pré-requisitos e armadilhas: `ENVIRONMENT.md`. A partir da raiz do repo (`C:\dev\llama`, junction ASCII):

```bash
# build do alvo (MSVC; a shell é git-bash, use cmd.exe /c e NÃO cmd //c)
cmd.exe /c "C:\dev\msvc_target.bat llama-moe-route-probe"

# 1. captura (teacher-forced, sem amostragem)
cd /c/dev/llama/build-msvc/bin
PROBE_OUT=C:/dev/probe_olmoe PROBE_MAX_TOKENS=3000 ./llama-moe-route-probe.exe \
  -m C:/dev/models/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf -f <texto> -t 6 -c 4096

# 2. análises (o script para se o pipeline check ou os autotestes falharem)
G=C:/dev/models/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf
python -I scripts/moe_route_analysis.py  --probe C:/dev/probe_olmoe --gguf $G --gguf-py gguf-py
python -I scripts/moe_cache_sim.py       --probe C:/dev/probe_olmoe --gguf $G --gguf-py gguf-py
python -I scripts/moe_prefetch_policy.py --probe C:/dev/probe_olmoe --gguf $G --gguf-py gguf-py
python -I -X utf8 scripts/moe_cold_start.py   --probe C:/dev/probe_olmoe --gguf $G --gguf-py gguf-py
python -I -X utf8 scripts/moe_lens_adapter.py --probe C:/dev/probe_olmoe --gguf $G --gguf-py gguf-py

# (uma vez) validar o embedding offline: captura de 200 tokens só com attn_norm, e a checagem
PROBE_KINDS=attn_norm PROBE_OUT=C:/dev/probe_embd_check PROBE_MAX_TOKENS=200 ./llama-moe-route-probe.exe -m $G -f <texto> -t 6 -c 4096
python -I -X utf8 scripts/moe_check_embedding.py --probe C:/dev/probe_embd_check --gguf $G --gguf-py gguf-py

# 3. registrar
python -I scripts/moe_docs.py save --probe C:/dev/probe_olmoe --name <conjunto> --corpus <texto> \
  --out docs/airllm-integration/data --extra <saida.txt>:analysis.txt
python -I scripts/moe_docs.py report --data docs/airllm-integration/data --out docs/airllm-integration/METRICS.md
```

## 5. Estado do código (branch `moe-predictive`, publicada no fork)

Base: commit `4530d1c836d84d77a9956e2f2d7d575cf0ccb0b2` (2026-12-15, "cuda : keep MUL_MAT_ID tiles contiguous per expert (#34805)"), branch `master`, remoto `origin = j-carv/llama.cpp`.

| Arquivo | Estado | O que é |
|---|---|---|
| `common/CMakeLists.txt` | modificado | `cpp-httplib` linkado `PUBLIC` (necessário só para o MinGW; irrelevante com MSVC) |
| `vendor/cpp-httplib/CMakeLists.txt` | modificado | `_WIN32_WINNT=0x0A00` `PUBLIC` no MinGW (idem) |
| `examples/CMakeLists.txt` | modificado | `add_subdirectory(moe-route-probe)` |
| `examples/moe-route-probe/` | novo | `llama-moe-route-probe` (captura de roteamento via `cb_eval`) |
| `scripts/moe_route_analysis.py` | novo | pipeline check, router lens, baselines, lookahead |
| `scripts/moe_cache_sim.py` | novo | simulação LRU + prefetch, com 2 autotestes exatos |
| `scripts/moe_prefetch_policy.py` | novo | políticas de tamanho variável |
| `scripts/moe_docs.py` | novo | `save`/`report` desta pasta |
| `scripts/moe_check_embedding.py` | novo | valida o embedding offline contra o `attn_norm-0` gravado (gate) |
| `scripts/moe_cold_start.py` | novo | router das camadas 0–3 sobre o embedding; baseline de histórico por token |
| `scripts/moe_lens_adapter.py` | novo | adapter online (viés e ridge) do lens |
| `docs/PLANO-…`, `docs/PROGRESS.md`, `docs/airllm-integration/` | novos | documentação |

Commits separados e revisáveis (`git log moe-predictive`); os fixes de MinGW (`common/`, `vendor/cpp-httplib/`) estão num commit próprio, **descartável** (desnecessários com MSVC, D4). `master` não foi tocada. `tools/fork-cmake-patches.diff` guarda esses patches. Push feito com autorização do usuário.

## 6. Próximos passos (por valor)

**DECIDIDO PELO USUÁRIO (2026-12-15): o foco principal é o regime AirLLM** (D13), com modelos de **30 a 70B** no disco dele (o K3 não cabe), e **generalista**, não só o notebook de dev (D14). Candidatos e bytes por token: `data/candidates.txt`. **Ainda não implementado:** o benchmark de I/O portátil (`llama-moe-io-bench`: GB/s por tamanho de bloco × leituras em paralelo, sem cache do SO), que substitui o T5 com DiskSpd do handoff (flags de memória, não testados).

**Atenção ao regime (D13, H19):** o que foi medido e o handoff são do regime "quase cabe" (30B). O objetivo original, **acelerar o regime AirLLM** (modelo ≫ RAM, ex. Kimi K3 em 292 s/token), é outro: pela conta, o ganho dominante ali é ler o disco em velocidade cheia (~37× no papel), e a predição é secundária. Próximo passo desse regime: medir a leitura real do SSD (leituras de ~17 MB em paralelo) e o motor de streaming.

**Teste em casa: roteiro completo, comandos e critérios em [`../handoff.md`](../handoff.md).** Ideias de melhoria ainda não testadas: H14–H18 em `HYPOTHESES.md` (H14–H16 se testam no simulador do dev, sem GPU).

1. **3050 (casa):** timing real: transferência de experts × compute por camada; patch de hit/miss por camada no `moe-cache` (compila aqui, só roda com GPU); `LLAMA_MOE_CACHE_TRACE` nativo. Responde H9.
2. **Modelo com 128 experts** (Qwen3-30B-A3B no alvo): H12.
3. **Captura em decode** (geração token a token) e **textos de outros domínios** (código, chat, matemática): H11 e generalização.
4. **Camadas 0–1:** o embedding sozinho foi fraco (H10); testar a tabela token→experts derivada dos pesos, rodando cada token do vocabulário isolado (H13).
5. Confiança por **margem entre scores** em vez de probabilidade absoluta (a distribuição do lens é achatada: prob. média 0,42 nos top-8).
6. Política de cache real (LRFU do `moe-cache`) no lugar do LRU simulado.
7. Repetir o adapter online (H3) e a simulação de cache em fluxos mais longos e de outros domínios (deriva), e medir o custo real do ajuste.

## 7. Convenções

Rótulos de status usados em todos os arquivos: **MEDIDO** (executado e verificado aqui), **SIMULADO** (calculado offline sobre dados medidos; contagens, sem tempo), **LITERATURA** (vem de uma fonte do ledger; não reverificado nesta fase), **ARGUMENTADO** (raciocínio, não testado), **HIPÓTESE** (aberta). Decimais: prosa em vírgula, tabelas geradas em ponto.
