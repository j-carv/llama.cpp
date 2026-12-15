"""Regenerates docs/airllm-integration/LITERATURE.md from the citation ledger.

    python -I -X utf8 docs/airllm-integration/tools/make_literature.py

The numbers quoted in NOTES come from docs/PLANO-motor-moe-preditivo.md (the earlier research phase) and were NOT re-verified in
the measurement phase; the table of sources is read from the ledger, never typed.
"""
import json
import os

LEDGER = "C:/hermes/cache/citations/ledger.json"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "LITERATURE.md")

NOTES = {
    17: "**Fonte central do projeto.** Router lens ~83% (77–89% em 6 modelos), training-free, aplicando o router de ℓ+1 ao hidden que *entra* em ℓ. Previsibilidade por passo ~90% no próximo token, decaindo a ~18% em 64 passos; o *conjunto* de experts de uma janela de 64 tokens é 0,89–0,96 previsível; preditor treinado recupera ~metade do teto (κ≈0,55, ~70% recall vs ~95% de um oracle); a distribuição do próximo token é a maior contribuição individual na ablação (PLANO §2, §7). Código: [43].",
    27: "Roteamento reflete geometria: o router é linear (`g = P·h`) e a Prop. 1 diz que similaridade de hidden state é necessária e suficiente para explicar similaridade de uso de experts; o max-softmax do router cai em entrada fora da distribuição (PLANO §2, §7). Base de H1/D2.",
    28: "Desconexão peso×ativação nos MoE. Sustenta o beco fechado de prever roteamento por pesos (PLANO §3, §4.1).",
    29: "Sobreposição espectral dos parâmetros dos experts. Idem [28] (PLANO §4.1).",
    30: "Experts por pesos vs por co-ativação. Idem [28] (PLANO §4.1).",
    11: "Fate: predição de experts por gate cross-layer. Base do FATE [25] (PLANO §9.2).",
    25: "FATE / `llama-moe-cache` (`ongunm`): heurística zero-shot cross-layer + temporal sobre llama.cpp. Segundo o PLANO §9.2: 99,5% de hit e 64 tok/s no Qwen3-30B-A3B, mas erra na camada 0 e tem regressão de throughput documentada. **Baseline a comparar na 3050; não reproduzido ainda.**",
    41: "SpecPrefetch: adapter online parameter-efficient. Origem de H3 (adapter online por camada nos primeiros ~1K tokens).",
    24: "HOBBIT: offloading de experts com precisão mista (referência do usuário para o tipo de trabalho; PLANO §9.2).",
    48: "AirLLM: Kimi K3 (2,8T) em 3,72 GB de pico a **292 s/token** (PLANO §3). Mostra que 'caber' não é 'usável'.",
    51: "'Fitting is solved, speed is a bandwidth bill': sustenta que o gargalo é banda (PLANO §3). Relacionado a H9.",
    52: "AirLLM: inferência camada a camada (HF blog).",
    53: "Guia honesto do AirLLM: por que é lento.",
    22: "PowerInfer: inferência com ativação esparsa em CPU/GPU híbrida.",
    7: "EdgeMoE: offloading de MoE em dispositivos de borda.",
    5: "MoE-Infinity: offloading de experts ciente de ativação (artigo; README em [6]; arXiv alternativo em [3]).",
    38: "ProMoE: preditor MLP de prefetch **treinado** (concorrente; exige treino).",
    39: "MoE-Beyond: preditor transformer **treinado** (concorrente).",
    40: "Pre-gated MoE: pre-gate com fine-tuning (ISCA 2024) (concorrente).",
    10: "Edge0: serving de MoE a partir de SSD com pré-roteador treinado (concorrente; PLANO §10).",
    9: "Specter: rascunho quantizado para o roteamento (concorrente; PLANO §10).",
    23: "APEX: prefetch adaptativo de experts (concorrente; PLANO §10).",
    44: "Mira: heads preditoras treinadas, cache HOT+STAGE (concorrente; PLANO §10).",
    31: "PreScope: prefetch por similaridade de pesos + gating.",
    42: "ExFold: surrogate espectral training-free.",
    15: "Read-ME: observou estrutura cross-layer no Mixtral (hidden states de camadas adjacentes similares; PLANO §2).",
    16: "Mixtral offloading (Eliseev & Mazur): uso disperso de predição cross-layer (PLANO §2).",
    2: "KTransformers: inferência híbrida CPU/GPU (DeepSeek 671B exige ~256 GB de RAM segundo a pesquisa anterior).",
    43: "Código de [17].",
    32: "Jev (modelo de decisão): inspirou só o padrão de camada de confiança, **não** como preditor de rota (PLANO §4.3, §8.5).",
    34: "Julia-1 (modelo de decisão): idem [32].",
}


def main():
    sources = json.load(open(LEDGER, encoding="utf-8"))["sources"]
    lines = [
        "# Literatura (ledger de fontes)",
        "",
        "> **Gerado por `tools/make_literature.py` a partir do ledger (`C:\\hermes\\cache\\citations\\ledger.json`).** A tabela é lida do ledger; as notas e os números vêm do `PLANO-motor-moe-preditivo.md` (fase de pesquisa anterior) e **não foram reverificados na fase de medição**. Notas **sem** citação de seção do plano são só uma descrição pelo título do ledger, sem leitura do artigo nesta fase. Onde uma medição local se compara a um número da literatura, a comparação e seus limites estão em `HYPOTHESES.md` (H1, H8).",
        "> A numeração é a do **ledger**, a mesma que o plano usa. (Uma lembrança anterior minha tinha numeração diferente, p.ex. Fate como `[26]`; vale a do ledger: Fate = `[11]`.)",
        "",
        "## Fontes com papel direto no projeto",
        "",
    ]
    for i in sorted(NOTES):
        s = next(x for x in sources if x["id"] == i)
        lines.append(f"- **[{i}] {s['title']}**: {NOTES[i]}  \n  <{s['url']}>")
    lines += ["", f"## Todas as {len(sources)} fontes", "", "| id | título | url | acesso |", "|---|---|---|---|"]
    for s in sources:
        lines.append(f"| {s['id']} | {s['title']} | <{s['url']}> | {s['accessed']} |")
    lines.append("")
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(f"wrote {os.path.abspath(OUT)} ({len(sources)} sources, {len(NOTES)} annotated)")


if __name__ == "__main__":
    main()
