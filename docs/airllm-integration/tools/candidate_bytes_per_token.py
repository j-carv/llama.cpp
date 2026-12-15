"""Bytes read per token of candidate MoE models for the AirLLM regime (model >> RAM), from the official configs.

    python -I -X utf8 docs/airllm-integration/tools/candidate_bytes_per_token.py > docs/airllm-integration/data/candidates.txt

Everything is arithmetic from public numbers (HF config.json, HF safetensors.total, HF GGUF file sizes); nothing is measured.
  routed active   = moe_layers * K * (3 * hidden * moe_intermediate) params, read per token
  non-routed      = total params - all routed experts - input embedding; every token uses it (attention, shared experts, head)
  bits per weight = GGUF file size * 8 / total params (4.85 if the file is not found)
Kimi K3 is the ruler (official config, MXFP4 = 4.25 bpw; non-routed = 104.2 B active - routed active).
"""
import json
import urllib.request


def get(u):
    r = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(r, timeout=40) as f:
        return json.load(f)


def gguf_size(repo, pats):
    """sum of the .gguf files (subfolders included) whose path has one of the patterns"""
    try:
        top = get("https://huggingface.co/api/models/%s/tree/main" % repo)
    except Exception as e:
        return None, "failed: %s" % e
    files = []
    for f in top:
        if f["type"] == "directory" and any(p.lower() in f["path"].lower() for p in pats):
            try:
                files += [x for x in get("https://huggingface.co/api/models/%s/tree/main/%s" % (repo, f["path"])) if x["type"] == "file"]
            except Exception:
                pass
        elif f["type"] == "file":
            files.append(f)
    sel = [f for f in files if f["path"].endswith(".gguf") and any(p.lower() in f["path"].lower() for p in pats)]
    if not sel:
        return None, "no file with %s" % pats
    return sum(f["size"] for f in sel), ", ".join(sorted(f["path"] for f in sel))[:110]


# name, total params (HF safetensors.total), hidden, layers, dense layers, E, K, params per expert, vocab, GGUF repo, file patterns
M = [("Qwen3-30B-A3B", 30.5e9, 2048, 48, 0, 128, 8, 3 * 2048 * 768, 151936, "Qwen/Qwen3-30B-A3B-GGUF", ["Q4_K_M"]),
     ("Qwen3-Next-80B-A3B", 81.3e9, 2048, 48, 0, 512, 10, 3 * 2048 * 512, 151936, "unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF", ["Q4_K_M"]),
     ("gpt-oss-120b", 116.8e9, 2880, 36, 0, 128, 4, 3 * 2880 * 2880, 201088, "ggml-org/gpt-oss-120b-GGUF", ["mxfp4"]),
     ("GLM-4.5-Air", 110.5e9, 4096, 46, 1, 128, 8, 3 * 4096 * 1408, 151552, "unsloth/GLM-4.5-Air-GGUF", ["Q4_K_M"]),
     ("Mixtral-8x7B", 46.7e9, 4096, 32, 0, 8, 2, 3 * 4096 * 14336, 32000, "TheBloke/Mixtral-8x7B-v0.1-GGUF", ["Q4_K_M"])]

rows = []
for name, tot, h, L, Ld, E, K, p, V, repo, pats in M:
    Lm = L - Ld
    fsize, info = gguf_size(repo, pats)
    bpw = (fsize * 8 / tot) if fsize else 4.85
    routed_total = Lm * E * p
    routed_act = Lm * K * p
    nonrouted = tot - routed_total - V * h
    by = lambda n: n * bpw / 8 / 1e9
    rows.append((name, tot / 1e9, Lm, E, K, p * bpw / 8 / 1e6, by(routed_total), by(routed_act), by(nonrouted), (fsize / 1e9 if fsize else None), bpw, info))

p = 3 * 3584 * 3072
Lm = 92
rows.append(("Kimi K3 (ruler)", 2780, Lm, 896, 16, p * 4.25 / 8 / 1e6, Lm * 896 * p * 4.25 / 8 / 1e9, Lm * 16 * p * 4.25 / 8 / 1e9,
             (104.2e9 - Lm * 16 * p) * 4.25 / 8 / 1e9, 1500, 4.25, "(from the plan)"))

print("%-20s %7s %4s %9s %7s | %9s %9s | %8s %8s %8s | %7s %6s %8s" % ("model", "tot B", "Lmoe", "E x K", "K/E", "exp MB", "rout.tot", "rout.act", "non-rout", "GB/tok", "file GB", "bpw", "file/16GB"))
for name, tot, Lm, E, K, expmb, rtot, ract, nr, fs, bpw, info in rows:
    print("%-20s %7.1f %4d %4d x %-3d %6.1f%% | %9.1f %9.0f | %8.1f %8.1f %8.1f | %7s %6.2f %8s" % (
        name, tot, Lm, E, K, 100 * K / E, expmb, rtot, ract, nr, ract + nr, ("%.1f" % fs) if fs else "?", bpw, ("%.1fx" % (fs / 16)) if fs else "?"))
print()
print("rout.act = routed experts read per token; non-rout = attention, shared experts, head (used by every token); GB/tok = sum; sizes in GB")
print("share of the bytes per token that is routed, and seconds per token of READING ONLY if everything came from the disk:")
for name, tot, Lm, E, K, expmb, rtot, ract, nr, fs, bpw, info in rows:
    print("  %-20s routed=%3.0f%%  %6.1f s at 3 GB/s   %6.1f s at 7 GB/s   (routed only: %5.1f s / %5.1f s)" % (
        name, 100 * ract / (ract + nr), (ract + nr) / 3, (ract + nr) / 7, ract / 3, ract / 7))
print()
for r in rows:
    print("  file:", r[0], "->", r[11])
