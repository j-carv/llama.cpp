"""How much of each corpus do the first 3000 tokens cover? Uses llama-tokenize with the model's own vocabulary."""
import re
import subprocess
import sys

TOK = "C:/dev/llama/build-msvc/bin/llama-tokenize.exe"
MODEL = "C:/dev/models/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf"


def count(data: bytes) -> int:
    p = subprocess.run([TOK, "-m", MODEL, "--stdin", "--show-count"], input=data, capture_output=True, timeout=120)
    out = (p.stdout + p.stderr).decode("utf-8", "replace")
    m = re.search(r"Total number of tokens:\s*(\d+)", out)
    if not m:
        sys.exit("no count in output:\n" + out[-600:])
    return int(m.group(1))


def prefix_for(data: bytes, target: int) -> int:
    """smallest byte length whose token count reaches target (cut on a character boundary)"""
    lo, hi = 0, len(data)
    while lo < hi:
        mid = (lo + hi) // 2
        while mid < len(data) and (data[mid] & 0xC0) == 0x80:
            mid += 1
        if count(data[:mid]) >= target:
            hi = mid
        else:
            lo = mid + 1 if mid == lo else mid
    return lo


en = open("C:/dev/corpus1.txt", "rb").read()
print(f"EN corpus: {len(en)} bytes, {count(en)} tokens in total (the probe reported 8660)")
L = prefix_for(en, 3000)
print(f"EN: the first 3000 tokens end at byte ~{L} ({100 * L / len(en):.1f}% of the corpus)")
# the corpus is README[:9000] + blank lines + build.md[:9000] + blank lines + llama-sampler.cpp[:7000] + blank lines + moe-cache.md
readme = open("C:/dev/llama/README.md", "rb").read()[:9000]
build = open("C:/dev/llama/docs/build.md", "rb").read()[:9000]
sampler = open("C:/dev/llama/src/llama-sampler.cpp", "rb").read()[:7000]
moe = open("C:/dev/llama/docs/moe-cache.md", "rb").read()[:6000]
for name, part in (("README.md[:9000]", readme), ("docs/build.md[:9000]", build), ("src/llama-sampler.cpp[:7000]", sampler), ("docs/moe-cache.md[:6000]", moe)):
    print(f"  {name:<30s} {len(part):6d} bytes  {count(part):5d} tokens")
print(f"  README ends at byte {len(readme)}; build.md ends at byte ~{len(readme) + 2 + len(build)}; sampler ends at byte ~{len(readme) + 2 + len(build) + 2 + len(sampler)}")

pt = open("C:/dev/llama/docs/PLANO-motor-moe-preditivo.md", "rb").read()
print(f"\nPT corpus: {len(pt)} bytes, {count(pt)} tokens in total")
L = prefix_for(pt, 3000)
print(f"PT: the first 3000 tokens end at byte ~{L} ({100 * L / len(pt):.1f}% of the document)")
head = pt[:L].decode("utf-8", "replace")
heads = re.findall(r"^#{1,3} .*$", head, flags=re.M)
print("PT: headings inside the first 3000 tokens:")
for h in heads:
    print("   ", h)
