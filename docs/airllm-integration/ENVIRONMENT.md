# Ambiente, proveniência e armadilhas

Tudo aqui foi **verificado na sessão de 2026-12-15**, exceto onde marcado.

## 1. Máquinas

| | Dev (onde codamos) | Alvo (benchmarks) |
|---|---|---|
| Máquina | Dell Inspiron 15 3530 (notebook de trabalho) | PC de casa |
| CPU | Intel Core i7-1355U (13ª gen, série U) | não informado |
| RAM | ~15,7 GB | 16 GB (informado pelo usuário, **não verificado**) |
| GPU | Intel UHD integrada; **sem NVIDIA/CUDA** (`nvidia-smi` ausente) | RTX 3050 **8 GB VRAM** (informado pelo usuário, **não verificado**) |
| SO | Windows 11 Pro 10.0.26300 | não informado |
| Papel | build, correção, captura de roteamento, análise offline | **timing**, tok/s, `moe-cache` real |

Consequência: **o `moe-cache` do llama.cpp não inicializa na máquina de dev** (`failed to initialize the context: MoE cache requires a GPU backend`; EXPERIMENTS E03). Código que toca o cache compila aqui e só roda na 3050.

## 2. Toolchain (dev)

| Item | Versão / local |
|---|---|
| Compilador usado | **MSVC** `cl` 19.44.35230.0 (toolset 14.44.35207), BuildTools em `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` |
| Windows SDK | 10.0.26100.0 |
| CMake / gerador | 4.3.2 / Ninja (do PATH) |
| git | 2.56.1.windows.1 |
| Python / numpy | 3.14.6 / 2.5.4 (verificado com `python --version`); `gguf-py` do próprio repo (`gguf-py/`) |
| MinGW (descartado) | WinLibs UCRT via winget, g++ 16.1.0, em `C:\Users\JoãoPedro\AppData\Local\Microsoft\WinGet\Packages\…` |
| Versão do llama.cpp buildado | `1.1.1-dev (build 0, commit unknown)` (clone shallow) |

Configure usado (MSVC, CPU-only; `tools/msvc_configure.bat`):

```
cmake -B build-msvc -S . -G Ninja -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CCACHE=OFF
```

Detectado pelo configure: OpenMP 2.0, AVX2 + FMA + F16C (AVX512 ausente). **Nunca** passar `-DGGML_CUDA=ON` na máquina de dev.

## 3. Caminhos

| O quê | Onde |
|---|---|
| Repo real (clone shallow de `j-carv/llama.cpp`) | `C:\Users\JoãoPedro\llama.cpp` |
| **Junction ASCII usado para tudo** | `C:\dev\llama` → repo real |
| Build MSVC (completo) | `C:\dev\llama\build-msvc\bin\` (`llama-cli.exe`, `llama-moe-route-probe.exe`, `llama-tokenize.exe`) |
| Build MinGW (parcial, descartado) | `C:\dev\llama\build\` (só `libllama.a` linkou) |
| Modelo | `C:\dev\models\OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` |
| Capturas completas (~1,2 GB cada, **não** versionadas) | `C:\dev\probe_olmoe\` (EN), `C:\dev\probe_olmoe_pt\` (PT) |
| Corpus EN usado | `C:\dev\corpus1.txt` (cópia em `data/olmoe-en/corpus.txt`) |
| Scripts `.bat` | `C:\dev\msvc_configure.bat`, `msvc_build.bat`, `msvc_target.bat` (cópias em `tools/`) |
| Logs soltos | `C:\dev\*.log`, `C:\dev\run*.{out,err}`, `C:\dev\probe*.{out,err}`, `C:\dev\sim_*.txt`, `C:\dev\policy_*.txt`, `C:\dev\analysis_*.txt` |

`C:\dev` **não está sob controle de versão**: o que importa está copiado em `docs/airllm-integration/`.

## 4. Proveniência

**Repo:** `https://github.com/j-carv/llama.cpp.git`, branch `master`, commit base `4530d1c836d84d77a9956e2f2d7d575cf0ccb0b2` (2026-12-15, "cuda : keep MUL_MAT_ID tiles contiguous per expert (#34805)"). Lista de arquivos alterados/novos: `README.md` §5; diff dos patches de CMake: `tools/fork-cmake-patches.diff`.

**Modelo:** `allenai/OLMoE-1B-7B-0125-Instruct-GGUF`, arquivo `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf`, 4.213.512.192 bytes, **SHA256 `4ddc0e53159ed512b8dd67914a66e27bc618f694672ba43a9a0454eabd9c684f`** (calculado localmente; idêntico ao `lfs.oid` publicado pelo Hugging Face na listagem `…/api/models/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/tree/main`).
Download: `curl -L --fail -o C:/dev/models/<arquivo> https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/resolve/main/<arquivo>`.

Estrutura (lida do GGUF): 16 camadas MoE (nenhuma densa), 64 experts/camada, 8 usados por token, `n_embd` 2048. Tensores de experts na camada 0: `ffn_gate_exps` Q4_K (75.497.472 B), `ffn_up_exps` Q4_K (75.497.472 B), `ffn_down_exps` **Q6_K** (110.100.480 B). **1 expert = 4.079.616 B = 3,89 MiB**; 261.095.424 B de experts por camada. O router (`ffn_gate_inp`) e as normas são F32.

## 5. Desempenho observado em CPU (i7-1355U, 6 threads, OLMoE Q4_K_M)

| Medida | Valor | Observação |
|---|---|---|
| `llama-cli`, prompt "The capital of France is", `-n 40` | geração **10,8 t/s**, prompt 9,0 t/s | prompt de 5 tokens: o t/s do prompt **não** é representativo |
| Captura de 3000 tokens (EN) | 2 min 49 s | tempo do log do llama.cpp; todo o grafo com `cb_eval` em 5 tensores/camada |
| Captura de 3000 tokens (PT) | 1 min 30 s | mesma máquina, arquivo já em cache de página |

## 6. Armadilhas do Windows (detalhe e receitas: skill `windows-cpp-builds`)

1. **Caminho com "ã"** (`JoãoPedro`): o MinGW/CMake geram `#include` quebrado nos Unity builds (`Unknown error`). Solução: junction ASCII `C:\dev\llama`.
2. **MinGW compila tudo mas falha no link** (`ld: cannot find -lkernel32 / -lgcc / crtend.o`) porque o **toolchain** mora sob o caminho acentuado. Causa **inferida** pelo sintoma (junction do toolchain não foi testado). Solução adotada: **MSVC BuildTools** (caminho ASCII).
3. `cpp-httplib` exige `_WIN32_WINNT >= 0x0A00` em toda TU que inclua `httplib.h`; no MinGW o define tem que ser `PUBLIC` e o link do `cpp-httplib` no `llama-common` também. Com MSVC nada disso é necessário.
4. Um `timeout N cmake --build` mata compilações em andamento e elas aparecem como `FAILED: [code=1]` **sem** `error:` do compilador. Não é erro de código.
5. Na git-bash daqui a conversão de caminho MSYS está desligada: use `C:/…` para programas nativos, `cmd.exe /c "C:\x.bat"` (o `cmd //c` abre um prompt interativo sem rodar o script), e crie arquivos com `write_file` (heredoc multi-linha falha em silêncio).
6. `-no-cnv` não existe neste fork do `llama-cli`: use `-st/--single-turn` com `-p`.
7. Comandos "perigosos" (`rm -rf`, `powershell -Command`) são bloqueados em turnos iniciados por notificação de processo em background e passam em turno normal do usuário.

## 7. Scripts de build (cópia literal em `tools/`)

`msvc_configure.bat`: `call vcvars64.bat` → `cd /d C:\dev\llama` → `cmake -B build-msvc …` (flags acima).
`msvc_target.bat <alvo>`: `call vcvars64.bat` → `cd /d C:\dev\llama` → `cmake --build build-msvc --target %1 -j 4`.
`msvc_build.bat`: o mesmo, fixo em `llama-cli`.
