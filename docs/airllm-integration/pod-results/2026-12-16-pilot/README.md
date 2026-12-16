# Piloto RunPod 2026-12-16 (A4000, Secure) — execução única, validação do caminho Linux

**Estado:** pilotos, não afirmação do artigo (1 execução; o artigo exige ≥3 repetições).

## Máquina
- Pod `moe-pilot` (apagado após a sessão): RTX A4000 16 GB, Secure Cloud, US$ 0,25/h; imagem `runpod/pytorch:2.4.0-...-devel-ubuntu22.04`.
- SO: Ubuntu 22.04.5 LTS / Linux 6.8.0-155-generic; CPU Xeon Gold 6133 (80 threads lógicos vistos no container); RAM do host 314 GiB (limite do pod via cgroup não medido aqui).
- Disco: container disk 30 GB, filesystem `overlay` em `/`; arquivo de teste de 8 GiB criado e removido ao fim.
- Custo da sessão: ~US$ 0,10 (GPU) + disco desprezível.

## O que foi validado (tudo MEDIDO, 1 execução)
1. **Build em Linux:** `g++ -O2 -std=c++17 -pthread moe-io-bench.cpp -o bench` — exit 0, sem warnings novos. Binário de 123 KB.
2. **`--selftest` PASS em Linux:** 12/12 verificações (inclui recusar sobrescrita, O_DIRECT com offset/tamanho/buffer não alinhados rejeitados, leitura alinhada OK, verificação de 64 blocos com 0 mismatches e detecção de 1 byte corrompido). **Isto prova que o caminho `O_DIRECT` do bench funciona no disco do pod.**
3. **Teto de leitura aleatória (8 GiB, I/O direto, 5 s/célula + 1 s warm-up):** melhor célula `random 16M par 16 = 3,08 GB/s` (p50 73 ms, p99 197 ms). Com 3M: 3,06 GB/s (par 16). Com 1M: 2,20 GB/s (par 16). Sequencial 16M: 2,86 GB/s.
4. **Projeção só-leitura p/ K3 `UD-Q8_K_XL` (138,175 GB/token, medido em `data/bytes-per-token/`):** melhor célula = **~44,9 s/token** (16M par 16). A 3 GB/s, o K3 de 1,5 TB é dezenas de segundos por token só de leitura — sem contar cálculo.
5. **Download pod → Hugging Face (1,07 GB via Range, 1 execução): 11 MB/s (0,09 Gbps).** Projetado: 594 GB em ~14,5h; 1561 GB em ~38h. **Inviável para o K3 neste pod/DC.** O teste de confirmação com `curl` sem `-L` foi inválido (não seguiu redirect; ignorado).

## Limites deste piloto (não citar como teto final)
- 1 execução: sem repetição, sem dispersão.
- Disco de container (overlay) em host compartilhado Secure: representativo de pod, não do NVMe de casa.
- Download medido 1 vez, 1 arquivo, 1 DC (o pod estava em EUR-IS-1 pela A4000; DC exato não registrado — ver `list_gpu_types`). Outra máquina/DC pode dar outro número.
- SSH usado foi o direto (`root@IP -p PORTA`); o proxy `ssh.runpod.io` exige PTY e não serve para automação.

## Arquivos
- `io_bench_a4000_secure.json`: saída completa do bench (10 células + metadados + `verify: 0 mismatches`).
