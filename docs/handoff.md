# HANDOFF — teste em casa (RTX 3050 8 GB + 16 GB RAM)

Do notebook de dev para a máquina de casa. **Tudo o que eu medi até aqui foi em CPU, no OLMoE (64 experts), contando eventos e não tempo.** Em casa se mede o que o notebook não consegue: o modelo-alvo, a velocidade real e o cache nativo.

- Branch: `moe-predictive` em `https://github.com/j-carv/llama.cpp.git` (clone raso basta: `--depth 1`).
- Registro completo do projeto: [`airllm-integration/README.md`](airllm-integration/README.md). Hipóteses: `airllm-integration/HYPOTHESES.md`.
- **Âmbito:** este roteiro testa o regime "o modelo quase cabe" (Qwen3-30B-A3B: experts na RAM, gargalo PCIe). O objetivo original, **acelerar o regime do AirLLM** (modelo ≫ RAM, ex. Kimi K3 a 292 s/token, gargalo no disco), é outro e tem as suas contas em `airllm-integration/HYPOTHESES.md` (H19, H20): lá o teto é a leitura do SSD. O passo opcional **T5** (fim do §6) mede esse teto.
- Legenda dos passos: ✅ = **verificado no notebook de dev** (o mesmo comando rodou lá); ⚠️ = **NÃO testado** (precisa de GPU/CUDA, que o dev não tem). Se um ⚠️ falhar, a falha é informação: me mande a saída, não force.

---

## 1. O que cada teste decide

| # | Teste | Pergunta que responde | Hipótese |
|---|---|---|---|
| T1 | Baseline do cache **nativo** (reativo) no Qwen3-30B-A3B: tok/s e hit rate | Qual é o número a bater? | meta (H0) |
| T2 | Velocidade real do link (upload GiB/s, CPU GiB/s, PCIe) | O prefetch cabe na banda? | H9 (decisiva) |
| T3 | Roteamento do Qwen3 (128 experts) + as mesmas análises do OLMoE | O lens funciona com 128 experts? | H12, H1, H2, H4 |
| T4 | Mesmo T3 com um texto de **código** | Vale fora de prosa técnica? | generalização |

**Ordem:** T1 → T2 (saem do mesmo comando) → T3 → T4. Não rode T1 e T3 ao mesmo tempo: os dois brigam por RAM e disco.
**Se tiver só 1 hora:** faça os passos 0–3 (T1+T2). Sem o baseline não dá para dizer se a predição ganha de alguma coisa.

---

## 2. Passo 0 — repositório e ferramentas

```bash
git clone --depth 1 --branch moe-predictive https://github.com/j-carv/llama.cpp.git C:/dev/llama
cd C:/dev/llama
pip install numpy          # os scripts de análise; se faltar outro módulo (pyyaml, tqdm), instale
```

**Caminho tem de ser ASCII** (sem acento): o MinGW quebrou com `JoãoPedro`; se o seu usuário do Windows tiver acento, clone em `C:\dev\llama` como acima ou crie um junction. ✅ (lição do dev)

Precisa de: Visual Studio Build Tools (MSVC), **CUDA Toolkit**, CMake, Ninja, Python 3.

---

## 3. Passo 1 — build com CUDA ⚠️

No dev usei os `.bat` de [`airllm-integration/tools/`](airllm-integration/tools/) (`msvc_configure.bat`, `msvc_target.bat`): copie e **ajuste o caminho do `vcvars64.bat`** (aqui era `...\2022\BuildTools\VC\Auxiliary\Build\`). A diferença para o build de CPU é só `-DGGML_CUDA=ON`:

```bat
call "<caminho>\vcvars64.bat"
cd /d C:\dev\llama
cmake -B build-cuda -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DGGML_CCACHE=OFF
cmake --build build-cuda --target llama-cli llama-server llama-moe-route-probe llama-tokenize -j 6
```

- `llama-server` é exigido pelo `moe-cache-tune.py` (passo 4); no dev ele não foi compilado.
- O build CUDA demora; **não medi** quanto. Se faltar RAM na compilação, baixe o `-j`.
- Com o padrão (`native`) o CMake escolhe a arquitetura da sua GPU sozinho (`docs/build.md`).
- Conferir: `build-cuda\bin\llama-cli.exe --version` e, no log de uma execução, a linha com `CUDA` e o nome da placa.

---

## 4. Passo 2 — registrar o ambiente (cole a saída no resultado)

```bash
R=C:/dev/llama/docs/airllm-integration/home-results/AAAA-MM-DD     # troque pela data
mkdir -p $R
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current --format=csv > $R/env_gpu.txt
nvidia-smi >> $R/env_gpu.txt
git -C C:/dev/llama rev-parse HEAD > $R/env_git.txt
```

- **PCIe:** o `gen.current` cai em repouso (economia de energia); o que vale é o `*.max` e o valor **durante** a geração (rode `nvidia-smi` de novo numa outra janela enquanto o passo 4 roda e anexe).
- Anote à mão (ou cmd: `systeminfo | findstr /C:"Physical Memory"`): RAM total e **livre**, tipo do disco onde fica o modelo (NVMe/SATA/HDD), nº de threads da CPU.

---

## 5. Passo 3 — modelo

Arquivo oficial da Qwen (conferido na API do Hugging Face em 2026-12-15): **`Qwen3-30B-A3B-Q4_K_M.gguf`, 18.556.685.824 bytes (18,56 GB)**, sha256:

```
0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5
```

```bash
mkdir -p C:/dev/models
curl -L --fail -o C:/dev/models/Qwen3-30B-A3B-Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf
certutil -hashfile C:/dev/models/Qwen3-30B-A3B-Q4_K_M.gguf SHA256      # compare com o hash acima
```

**Atenção ao tamanho:** 18,56 GB **não cabe nos 16 GB de RAM**. O cache nativo trata isso (lê experts do disco com I/O direto quando o modelo passa de ~1,2× a memória livre; `docs/moe-cache.md`), então o **disco entra na conta** e o resultado depende do seu SSD. Guarde as linhas de log com `direct I/O` / `pinn`.
Alternativa se o disco for lento: `unsloth/Qwen3-30B-A3B-Q3_K_M.gguf` (14,71 GB). **Mas outra quantização muda um pouco o roteamento: não misture números dos dois arquivos.**

Dados do modelo (config oficial, verificado): 48 camadas, **todas MoE**, 128 experts, 8 por token, `hidden_size` 2048, `moe_intermediate_size` 768 ⇒ **4,72 M de parâmetros por expert** (~2,65 MB a 4,5 bpw, ~3,9 MB a 6,56 bpw; o Q4_K_M mistura os dois, então ~2,9 MB é a minha estimativa, **a confirmar no GGUF**).

---

## 6. Passo 4 — T1 + T2: baseline do cache nativo e velocidade do link ⚠️

Todos os flags abaixo existem no binário do dev (`--help` conferido) e na `docs/moe-cache.md`; **nenhum foi executado com GPU**.

```bash
G=C:/dev/models/Qwen3-30B-A3B-Q4_K_M.gguf
B=C:/dev/llama/build-cuda/bin
P="Explain, step by step, how a hash table handles collisions."
T=<threads>    # nº de núcleos físicos da CPU de casa

# A. referência "padrão": experts na CPU, sem cache
$B/llama-cli.exe -m $G -p "$P" -n 256 -t $T -ngl 99 -cmoe -st --simple-io --perf --temp 0 > $R/t1_nocache.txt 2>&1

# B. cache NATIVO (reativo, LRFU), três tamanhos em MiB — ajuste ao que couber na VRAM livre
for MIB in 2048 4096 5120; do
  $B/llama-cli.exe -m $G -p "$P" -n 256 -t $T -ngl 99 -cmoe --moe-cache-mib $MIB -st --simple-io --perf --temp 0 > $R/t1_cache_$MIB.txt 2>&1
done

# C. o melhor tamanho com parte dos misses computada na CPU
$B/llama-cli.exe -m $G -p "$P" -n 256 -t $T -ngl 99 -cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0.5 -st --simple-io --perf --temp 0 > $R/t1_cache_4096_share05.txt 2>&1

# extrair o que importa
grep -a "Generation:" $R/t1_*.txt
grep -a "llama_moe_cache:" $R/t1_*.txt        # hit rate, hits, misses, MiB enviados. Se não sair, rode de novo com -lv 4
grep -aiE "direct I/O|pinn|free memory" $R/t1_*.txt
```

- A linha `llama_moe_cache: ... hit rate = X%, uploaded = Y MiB` é o **hit rate do cache reativo**: é o número que a predição tem de superar.
- Se der `MoE cache requires a GPU backend`, o build não pegou CUDA (foi o que aconteceu no dev, que não tem GPU).
- **Se faltar VRAM:** reduza `--moe-cache-mib` ou `-c`.

**T2: o ajuste automático do próprio repositório mede o link:**

```bash
python -I -X utf8 C:/dev/llama/scripts/moe-cache-tune.py --out $R/tune -- \
  $B/llama-server.exe -m $G -cmoe -t $T -c 4096 > $R/t2_tune.txt 2>&1
```

Ele roda 6 configurações (**vários minutos**, o modelo é carregado a cada uma; não medi) e imprime, entre outras coisas, `machine: uploads X GiB/s, CPU Y GiB/s, ...` e a tabela `cache MiB | share | t/s | hits`. **Guarde o arquivo inteiro:** os GiB/s são o que me permite converter as minhas contagens em tempo (H9). O script é do upstream e **não sei se roda direto no Windows** (`python3` na doc); se falhar, me mande o erro e fique com os resultados manuais do bloco B/C.

**T5 (opcional, mas é o teto do regime AirLLM): velocidade real de leitura do SSD com leituras grandes e paralelas** ⚠️. Um expert do Kimi K3 tem ~17,5 MB (conta, ver H19), então o teste certo é leitura **aleatória de ~16 MB, sem cache do sistema, com várias leituras em paralelo**. Use o **DiskSpd** (ferramenta da Microsoft; **não está instalado no dev e os flags abaixo são de memória, não testados**) ou o CrystalDiskMark com bloco de 16 MiB:

```bat
diskspd.exe -c8G -b16M -r -Sh -d30 -t1 -o1  C:\dev\models\teste.dat
diskspd.exe -c8G -b16M -r -Sh -d30 -t1 -o16 C:\dev\models\teste.dat
```

Anote os MB/s (ou GB/s) com 1 e com 16 leituras em paralelo e o modelo do SSD. Esse número, dividido pelos ~55 GB por token do K3, dá o tempo mínimo por token naquele disco (H19). Apague o `teste.dat` depois.

---

## 7. Passo 5 — T3: roteamento do Qwen3 e análise ✅/⚠️

A **captura** é feita em CPU (`-ngl 0`), como no dev, para ser idêntica à do OLMoE e não depender de GPU. O roteamento não depende do backend a não ser por ruído numérico (não verificado para o Qwen3).

```bash
cd C:/dev/llama
export PROBE_MAX_TOKENS=2000

# captura EN (mesmo texto do dev, para comparar). Ajuste -t. Pode levar vários minutos (modelo 18,6 GB > RAM: leitura de disco)
PROBE_OUT=C:/dev/probe_qwen3_en $B/llama-moe-route-probe.exe -m $G -f docs/airllm-integration/data/olmoe-en/corpus.txt -t $T -c 4096 -ngl 0 > $R/t3_probe_en.out 2> $R/t3_probe_en.err
```

- Tamanho: ~2,4 GB de `.bin` para 2000 tokens (conta: 3 tensores de hidden × 48 camadas × 2048 × 4 B × 2000). Apague depois do `moe_docs.py save` (abaixo).
- **Se a máquina engasgar** (swap, ou horas sem terminar): `PROBE_MAX_TOKENS=1200`, e no adapter use `--windows 256 512 --test-from 800` (o padrão assume ≥ 2000 tokens: com 1200 sobrariam só 100 tokens de teste).
- Nomes de tensor conferidos no código do Qwen3-MoE (`ffn_inp`, `ffn_norm`, `l_out`, `ffn_gate_inp`) ✅. O `ffn_moe_topk`/`ffn_moe_logits` vem do mesmo `build_moe_ffn` do OLMoE ✅.

**Análise.** Com 128 experts, os tamanhos de cache dos scripts precisam ser **dobrados** (o padrão é para 64 experts): `--caps 24 32 48 64` ≈ 19, 25, 38, 50% dos experts, as mesmas frações do dev.

```bash
A="--probe C:/dev/probe_qwen3_en --gguf $G --gguf-py gguf-py"
python -I -X utf8 scripts/moe_route_analysis.py  $A --max-dist 4        > $R/t3_analysis.txt 2>&1
python -I -X utf8 scripts/moe_cache_sim.py       $A --caps 24 32 48 64  > $R/t3_cache_sim.txt 2>&1
python -I -X utf8 scripts/moe_prefetch_policy.py $A --caps 32 48        > $R/t3_policy_sim.txt 2>&1
python -I -X utf8 scripts/moe_lens_adapter.py    $A                     > $R/t3_adapter.txt 2>&1
python -I -X utf8 scripts/moe_cold_start.py      $A                     > $R/t3_cold_start.txt 2>&1
```

**PARE se o passo 0 da análise falhar** (`pipeline check`, exit 2): significa que o roteamento recomputado não bate com o gravado e **nenhum número depois dele vale**. Me mande `t3_analysis.txt` inteiro. Os scripts foram feitos para parar nesse caso. ✅

Gate do embedding (necessário para o `cold_start` valer), captura curta e checagem:

```bash
PROBE_KINDS=attn_norm PROBE_OUT=C:/dev/probe_qwen3_embd PROBE_MAX_TOKENS=200 $B/llama-moe-route-probe.exe -m $G -f docs/airllm-integration/data/olmoe-en/corpus.txt -t $T -c 4096 -ngl 0 > $R/t3_embd_probe.out 2>&1
python -I -X utf8 scripts/moe_check_embedding.py --probe C:/dev/probe_qwen3_embd --gguf $G --gguf-py gguf-py > $R/t3_embd_check.txt 2>&1
```
(`attn_norm` do Qwen3-MoE não foi conferido no código; se a captura vier vazia, é por isso: me avise.)

**Salvar nos dados do repositório** (e depois apagar os `.bin`):

```bash
python -I -X utf8 scripts/moe_docs.py save --probe C:/dev/probe_qwen3_en --name qwen3-30b-a3b-en \
  --corpus docs/airllm-integration/data/olmoe-en/corpus.txt --out docs/airllm-integration/data \
  --extra $R/t3_analysis.txt:analysis.txt $R/t3_cache_sim.txt:cache_sim.txt $R/t3_policy_sim.txt:policy_sim.txt $R/t3_adapter.txt:adapter.txt $R/t3_cold_start.txt:cold_start.txt
```
(Os `.json` de resultado ficam dentro da pasta da captura; o `save` os copia. ⚠️ O `moe_docs.py report` foi feito só com o OLMoE; se der erro com 48 camadas, me mande o traceback.)

**T4 (código):** repita a captura com `-f src/llama-sampler.cpp` (o `PROBE_MAX_TOKENS` corta nos 2000 primeiros tokens), `PROBE_OUT=C:/dev/probe_qwen3_code`, e as mesmas análises.

---

## 8. Números do OLMoE para você comparar de olho (dev, medido)

Inglês / português, cobertura dos 8 experts reais com 8 candidatos (acaso 0,125 no OLMoE; **0,0625 no Qwen3**):

| Medida | OLMoE |
|---|---|
| lens, 1 camada à frente (d=1) | 0,871 / 0,877 |
| lens, d=2 | 0,794 / 0,783 |
| lens, d=4 | 0,690 / 0,649 |
| camada 0 pelo embedding | 0,180 / 0,197 |
| cache de 25% dos experts, d=2, prefetch de 8: hit de demanda | 0,905 / 0,892 (LRU: 0,703 / 0,600) |
| mesmo caso: stalls por camada-token | 0,76 / 0,86 (LRU: 2,38 / 3,20) |
| mesmo caso: transferências por camada-token | 3,61 / 4,59 (LRU: 2,38 / 3,20) |

Tudo em `airllm-integration/METRICS.md`.

---

## 9. Como interpretar (critérios fixados ANTES de ver os dados; são proposta minha, ajustáveis)

| Medida | Resultado | Leitura |
|---|---|---|
| **H12**: lens d=2, C@8 no Qwen3 (§2 do `t3_analysis`) | ≥ 0,75 | H1 se sustenta com 128 experts: seguir para o prefetch real |
| | 0,55 a 0,75 | só viável com o adapter (`t3_adapter.txt`); decidir olhando o ganho |
| | < 0,55 | o lens não basta em 128 experts: preciso de outro sinal antes de gastar engenharia |
| **Baseline reativo** (hit rate do `llama_moe_cache`) | ≥ 0,90 | o cache nativo já passa de 80%: o ganho possível é só em tok/s, e a meta precisa ser reformulada |
| | < 0,80 | há espaço para a predição; a simulação (`t3_cache_sim`) diz quanto |
| **T2**: tempo de upload de 8 experts = 8 × (bytes do expert) ÷ (GiB/s do tuner) | maior que o compute de uma camada | o prefetch de 1 camada não esconde a transferência: precisa de d ≥ 2 (ver `t3_cache_sim`, linhas de d) |

**Conta para o tempo por token** (ARGUMENTADO; só os GiB/s vêm de medição futura): um token lê 48 camadas × 8 experts ≈ 384 experts ≈ 1,1 GB (a ~2,9 MB cada, **estimativa**). O que sobra de miss é (1 − hit) × 1,1 GB por token; o teto só do upload é `GiB/s ÷ ((1 − hit) × 1,1)` tok/s. Isto ignora compute, CPU share e disco: é um limite superior, não uma previsão.

---

## 10. O que me devolver

Pasta `docs/airllm-integration/home-results/AAAA-MM-DD/` com: `env_gpu.txt`, `env_git.txt`, `t1_*.txt`, `t2_tune.txt` (+ a pasta `tune/`), `t3_*.txt` (e os de T4), e as anotações manuais (RAM, disco, threads, qualquer coisa estranha). Depois:

```bash
cd C:/dev/llama
git checkout -b home-results
git add docs/airllm-integration/home-results docs/airllm-integration/data
git commit -m "docs : home test results (RTX 3050)"
git push -u origin home-results
```

Não commite o modelo nem os `.bin` (o `.gitignore` já ignora `*.bin`). Se preferir, apague a pasta `C:/dev/probe_qwen3_*` depois do `save`.

---

## 11. Se algo falhar

| Sintoma | Causa provável | O que fazer |
|---|---|---|
| `MoE cache requires a GPU backend` | build sem CUDA, ou `-ngl 0` | refazer o build com `-DGGML_CUDA=ON`; no T3 isto é esperado e irrelevante |
| `Unknown error` / `fatal error` em `#include` de `.cpp` | caminho com acento | clonar em `C:\dev\llama` ✅ |
| Termina com 0 camadas capturadas | nome de tensor não casou | me mande o `.err` do probe |
| `pipeline check` falhou (exit 2) | recomputo ≠ gravado | **pare**; me mande o `t3_analysis.txt` |
| Falta de VRAM / OOM | cache ou contexto grande | `--moe-cache-mib` e `-c` menores |
| Captura "trava" ou swap sem parar | modelo > RAM | `PROBE_MAX_TOKENS=1200`, ou o Q3_K_M (e anote que mudou) |
| `ModuleNotFoundError` | falta pacote Python | `pip install numpy pyyaml tqdm` |
| Caracteres quebrados na saída do Windows | codificação | use `python -I -X utf8` (já nos comandos) ✅ |
| `cmd //c` abre um prompt sem rodar | git-bash converte o caminho | use `cmd.exe /c "script.bat"` ✅ |

---

## 12. Limites (para não superinterpretar)

- Os números do dev são do **OLMoE** (64 experts, 16 camadas) e de **dois textos de prosa técnica**: não valem automaticamente para o Qwen3.
- As simulações **contam eventos, não tempo**, e supõem que o prefetch termina antes do uso.
- A captura é **teacher-forced** (lê texto pronto), não geração real; a equivalência é argumentada, não medida (H11).
- A meta "≥ 80% de hit" ainda é uma **hipótese**. O FATE (`ongunm/llama-moe-cache`) reporta 99,5% de hit e 64 tok/s no Qwen3-30B-A3B, mas na classe de hardware em que o cache quase comporta tudo; **não reproduzi isso e não sei como o hit é definido lá**. Por isso o T1 vem primeiro.
