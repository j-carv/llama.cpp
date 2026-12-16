"""Bytes read per token of a (sharded) MoE GGUF on Hugging Face, from the REAL tensor headers (HTTP Range; weights are never downloaded).

    python -I gguf_remote_bytes.py --repo unsloth/Kimi-K3-GGUF --subdir UD-Q8_K_XL [--out-json P] [--out-txt P]
    python -I gguf_remote_bytes.py --repo Qwen/Qwen3-30B-A3B-GGUF --file Qwen3-30B-A3B-Q4_K_M.gguf

What it does
  1. lists the .gguf parts through the HF tree API (size = lfs.size or size, sorted by name);
  2. per part, fetches bytes 0..N with a Range request (4 MiB, doubled up to 512 MiB, bytes already read are kept)
     until every tensor info of that part parses;
  3. own GGUF v3 parser (little endian); tensor sizes from the repo's gguf-py (GGML_QUANT_SIZES):
     bytes = prod(dims) // block_size * type_size;
  4. GATE (exit 2 on failure; nothing is then reported as measured), per part:
        data_start + sum(align(tensor bytes)) == file size from the API, tolerance 0 bytes,
        offsets inside the part contiguous (each = previous offset + aligned previous size, first = 0) and aligned,
     plus: split.count == number of parts listed, split.tensors.count == tensors found, no duplicate tensor names,
     Content-Range total == API size. data_start = end of the tensor infos rounded up to general.alignment (default 32).
     Padding: gguf-py / llama.cpp pad EVERY tensor to the alignment, the last one included, hence the exact equality.
  5. classification BY TENSOR NAME (rule below), then
        read/token = non_routed_without_token_embd + routed_total * expert_used / expert_count
     MEASURED : tensor names, types, sizes, offsets, metadata (they come from the real headers).
     ARGUMENTED: the expectation "1 token selects expert_used of the expert_count experts of every MoE layer"
                (it is the mean; a real token reads exactly expert_used per layer, but WHICH ones varies, and the
                bytes are equal only if the experts of a layer have equal size, which is checked) and the disk speeds.

Classification rule (first match wins; the tensor name is the only input)
  routed      : name contains ffn_gate_exps | ffn_up_exps | ffn_down_exps | ffn_gate_up_exps
  not routed  : EVERYTHING else, in groups:
     token_embd  : name starts with token_embd           (a gather: one row per token, NOT the whole tensor)
     output      : name starts with output.              (output.weight = LM head, fully read every token)
     shexp       : name contains _shexp                  (shared experts + their gate)
     router      : ffn_gate_inp | ffn_routed | exp_probs_b   (router, latent-MoE projections/norms, router bias)
     norms       : name contains norm
     attn        : name contains attn or ssm_  (ssm_* = linear-attention/SSM tensors of hybrid models such as Kimi K3; their ssm_norm is in norms)
     nextn       : name contains nextn                   (multi-token-prediction layers; kept in the totals, shown apart)
     other       : the rest (dense FFN of the leading dense layers ffn_gate/up/down, *_res_score, rope freqs, ...)
"""
import argparse
import json
import math
import os
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# gguf-py of THIS repo (path derived from __file__: <repo>/docs/airllm-integration/tools/this_file.py)
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "gguf-py"))
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402

HF = "https://huggingface.co"
START_BYTES = 4 << 20
MAX_BYTES = 512 << 20
UA = "Mozilla/5.0 (gguf_remote_bytes)"
GB = 1e9  # decimal GB, as in candidates.txt
ROUTED_PATS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps")
GROUPS = ("token_embd", "output", "shexp", "router", "norms", "attn", "nextn", "other")
SPEEDS = (1, 2, 3, 7)  # GB/s, disk read speeds (ARGUMENTED)
BUDGETS = (8, 16, 24)  # GB


class NeedMore(Exception):
    """the buffer ended before the header did"""


class GateError(Exception):
    pass


# ---------------------------------------------------------------- HTTP
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


_opener = urllib.request.build_opener(_NoRedirect)
_dl_lock = threading.Lock()
downloaded = {"bytes": 0, "requests": 0}


def _token():
    return os.environ.get("HF_TOKEN")


def http_open(url, headers, retries=4):
    """GET following redirects by hand; the Authorization header goes only to huggingface.co (never to the CDN). Returns the response."""
    last = None
    for attempt in range(retries):
        try:
            u = url
            for _ in range(8):
                h = dict(headers)
                h["User-Agent"] = UA
                host = urllib.parse.urlparse(u).hostname or ""
                if _token() and host == "huggingface.co":
                    h["Authorization"] = "Bearer " + _token()
                try:
                    return _opener.open(urllib.request.Request(u, headers=h), timeout=60)
                except urllib.error.HTTPError as e:
                    if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                        u = urllib.parse.urljoin(u, e.headers["Location"])
                        e.close()
                        continue
                    raise
            raise RuntimeError("too many redirects: " + url)
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (401, 403, 404, 416):  # not transient
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
        time.sleep(1.5 * (attempt + 1))
    raise last


def api_json(url):
    with http_open(url, {"Accept": "application/json"}) as r:
        return json.loads(r.read())


def fetch_range(repo, path, start, end_incl, expect_total):
    """bytes [start, end_incl] of the file. Refuses a 200 (server ignored Range = would send the whole file)."""
    url = "%s/%s/resolve/main/%s" % (HF, repo, urllib.parse.quote(path))
    r = http_open(url, {"Range": "bytes=%d-%d" % (start, end_incl)})
    try:
        if r.status != 206:
            raise RuntimeError("%s: expected 206 to the Range request, got %s (aborted, nothing read)" % (path, r.status))
        cr = r.headers.get("Content-Range", "")
        m = re.match(r"bytes (\d+)-(\d+)/(\d+)$", cr)
        if not m or int(m.group(1)) != start or int(m.group(3)) != expect_total:
            raise RuntimeError("%s: Content-Range %r does not match start=%d / API size=%d" % (path, cr, start, expect_total))
        data = r.read()
    finally:
        r.close()
    want = int(m.group(2)) - start + 1
    if len(data) != want:
        raise RuntimeError("%s: short read %d of %d" % (path, len(data), want))
    with _dl_lock:
        downloaded["bytes"] += len(data)
        downloaded["requests"] += 1
    return data


# ---------------------------------------------------------------- GGUF parser
_FIXED = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
          6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}
MAX_KEEP_STR = 1 << 16


class Buf:
    def __init__(self, data):
        self.b = data
        self.p = 0

    def need(self, n):
        if self.p + n > len(self.b):
            raise NeedMore()

    def unpack(self, fmt, n):
        self.need(n)
        v = struct.unpack_from(fmt, self.b, self.p)[0]
        self.p += n
        return v

    def string(self, keep=True):
        n = self.unpack("<Q", 8)
        self.need(n)
        s = bytes(self.b[self.p:self.p + n]).decode("utf-8", "replace") if keep and n <= MAX_KEEP_STR else None
        self.p += n
        return s if s is not None else ("<%d bytes>" % n)

    def skip_string(self):
        n = self.unpack("<Q", 8)
        self.need(n)
        self.p += n


def read_value(r, vt, keep_arrays=False):
    if vt in _FIXED:
        f, n = _FIXED[vt]
        return r.unpack(f, n)
    if vt == 8:
        return r.string()
    if vt == 9:
        et = r.unpack("<I", 4)
        cnt = r.unpack("<Q", 8)
        if et in _FIXED:  # skip without materialising
            n = _FIXED[et][1] * cnt
            r.need(n)
            r.p += n
            return "<array %s x %d>" % (et, cnt)
        if et == 8:
            for _ in range(cnt):
                r.skip_string()
            return "<array str x %d>" % cnt
        if et == 9:
            for _ in range(cnt):
                read_value(r, 9)
            return "<array array x %d>" % cnt
        raise ValueError("unknown array element type %d" % et)
    raise ValueError("unknown GGUF value type %d" % vt)


def parse_header(data):
    """-> dict(version, kv, tensors[list of dict], end_of_infos, alignment, data_start). Raises NeedMore if the buffer is too short."""
    r = Buf(data)
    if len(data) < 4:
        raise NeedMore()
    if bytes(data[:4]) != b"GGUF":
        raise ValueError("bad magic %r (not a GGUF)" % bytes(data[:4]))
    r.p = 4
    ver = r.unpack("<I", 4)
    if ver not in (2, 3):
        raise ValueError("GGUF version %d not supported (v2/v3 only)" % ver)
    ntens = r.unpack("<Q", 8)
    nkv = r.unpack("<Q", 8)
    kv = {}
    for _ in range(nkv):
        key = r.string()
        vt = r.unpack("<I", 4)
        kv[key] = read_value(r, vt)
    tensors = []
    for _ in range(ntens):
        name = r.string()
        nd = r.unpack("<I", 4)
        if nd > 8:
            raise ValueError("tensor %s: n_dims=%d implausible" % (name, nd))
        dims = [r.unpack("<Q", 8) for _ in range(nd)]
        ty = r.unpack("<I", 4)
        off = r.unpack("<Q", 8)
        tensors.append({"name": name, "dims": dims, "type": ty, "offset": off})
    align = kv.get("general.alignment", 32)
    if not isinstance(align, int) or align <= 0:
        raise ValueError("bad general.alignment %r" % (align,))
    end = r.p
    return {"version": ver, "tensor_count": ntens, "kv": kv, "tensors": tensors, "end_of_infos": end,
            "alignment": align, "data_start": (end + align - 1) // align * align}


def tensor_bytes(t):
    try:
        qt = GGMLQuantizationType(t["type"])
    except ValueError:
        raise ValueError("tensor %s: unknown ggml type id %d (gguf-py of this repo does not know it)" % (t["name"], t["type"]))
    if qt not in GGML_QUANT_SIZES:
        raise ValueError("tensor %s: type %s has no entry in GGML_QUANT_SIZES" % (t["name"], qt.name))
    bs, ts = GGML_QUANT_SIZES[qt]
    n = math.prod(t["dims"])
    if t["dims"][0] % bs:
        raise ValueError("tensor %s: ne0=%d not a multiple of the block size %d (%s)" % (t["name"], t["dims"][0], bs, qt.name))
    return n // bs * ts, qt.name


# ---------------------------------------------------------------- per-part header download
def read_part_header(repo, path, size):
    """doubles the Range window until parse_header succeeds; returns (header, bytes_downloaded_for_this_part)"""
    have = b""
    want = START_BYTES
    while True:
        want = min(want, size)
        if want > len(have):
            have += fetch_range(repo, path, len(have), want - 1, size)
        try:
            return parse_header(have), len(have)
        except NeedMore:
            if want >= size or want >= MAX_BYTES:
                raise RuntimeError("%s: header not complete within %d bytes (cap %d MiB)" % (path, len(have), MAX_BYTES >> 20))
            want *= 2


def list_parts(repo, subdir, file):
    if subdir:
        url = "%s/api/models/%s/tree/main/%s" % (HF, repo, urllib.parse.quote(subdir.strip("/")))
    else:
        url = "%s/api/models/%s/tree/main" % (HF, repo)
    items = api_json(url)
    parts = []
    for it in items:
        if it.get("type") != "file" or not it["path"].endswith(".gguf"):
            continue
        if file and it["path"] != file:
            continue
        size = (it.get("lfs") or {}).get("size", it.get("size"))
        parts.append({"path": it["path"], "size": int(size)})
    parts.sort(key=lambda x: x["path"])
    if not parts:
        raise SystemExit("no .gguf found (%s %s)" % (subdir or "", file or ""))
    return parts


# ---------------------------------------------------------------- gate
def gate_part(idx, part, h):
    """returns (list of tensor dicts with bytes/aligned, dict of gate facts). Raises GateError."""
    al = h["alignment"]
    up = lambda x: (x + al - 1) // al * al
    ts = []
    for t in h["tensors"]:
        nb, tn = tensor_bytes(t)
        ts.append(dict(t, bytes=nb, type_name=tn))
    listed_monotone = all(ts[i]["offset"] < ts[i + 1]["offset"] for i in range(len(ts) - 1))
    order = sorted(ts, key=lambda t: t["offset"])
    run = 0
    for t in order:
        if t["offset"] != run:
            raise GateError("%s: tensor %s offset %d != expected %d (hole/overlap/misaligned)" % (part["path"], t["name"], t["offset"], run))
        run = up(run + t["bytes"])
    expected = h["data_start"] + run
    facts = {"path": part["path"], "api_size": part["size"], "alignment": al, "end_of_infos": h["end_of_infos"], "data_start": h["data_start"],
             "tensors": len(ts), "sum_aligned_tensor_bytes": run, "expected_size": expected, "listed_order_monotone": listed_monotone,
             "diff": part["size"] - expected}
    if expected != part["size"]:
        raise GateError("%s: data_start %d + aligned tensors %d = %d != API size %d (diff %+d bytes)" % (
            part["path"], h["data_start"], run, expected, part["size"], part["size"] - expected))
    return ts, facts


# ---------------------------------------------------------------- classification
def classify(name):
    """-> (is_routed, group). See the module docstring."""
    if any(p in name for p in ROUTED_PATS):
        return True, "routed"
    if name.startswith("token_embd"):
        return False, "token_embd"
    if name.startswith("output."):
        return False, "output"
    if "_shexp" in name:
        return False, "shexp"
    if "ffn_gate_inp" in name or "ffn_routed" in name or "exp_probs_b" in name:
        return False, "router"
    if "norm" in name:
        return False, "norms"
    if "attn" in name or "ssm_" in name:
        return False, "attn"
    if "nextn" in name:
        return False, "nextn"
    return False, "other"


def layer_of(name):
    m = re.match(r"blk\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def meta_by_suffix(kv, suffix):
    arch = kv.get("general.architecture")
    hits = {k: v for k, v in kv.items() if k.endswith(suffix)}
    if arch and (arch + suffix) in hits:
        return hits[arch + suffix], hits
    if len(hits) == 1:
        return next(iter(hits.values())), hits
    return None, hits


# ---------------------------------------------------------------- report
def build_report(repo, selector, parts, headers, gates, tensors, meta, dl_total, dl_parts, elapsed):
    L = []
    P = L.append
    kv0 = meta["kv"]
    E, hitsE = meta_by_suffix(kv0, ".expert_count")
    K, hitsK = meta_by_suffix(kv0, ".expert_used_count")
    NB, _ = meta_by_suffix(kv0, ".block_count")
    ND, hitsD = meta_by_suffix(kv0, ".leading_dense_block_count")

    tot_files = sum(p["size"] for p in parts)
    tot_tensor = sum(t["bytes"] for t in tensors)
    routed = [t for t in tensors if t["routed"]]
    nonr = [t for t in tensors if not t["routed"]]
    R = sum(t["bytes"] for t in routed)
    N_all = sum(t["bytes"] for t in nonr)
    emb = sum(t["bytes"] for t in nonr if t["group"] == "token_embd")
    N = N_all - emb
    moe_layers = sorted({layer_of(t["name"]) for t in routed if layer_of(t["name"]) is not None})
    Lm = len(moe_layers)
    warns = []
    if routed and (E is None or K is None):
        raise GateError("routed tensors found but expert_count/expert_used_count not in the metadata")
    if NB is not None:
        expect_lm = NB - (ND or 0)
        if expect_lm != Lm:
            warns.append("MoE layers with routed tensors = %d but block_count - leading_dense = %d - %s = %d (nextn/MTP layers? check the group 'nextn' and 'blk.N' indices)" % (
                Lm, NB, ND if ND is not None else "(no key; 0)", expect_lm))
    # expert size uniformity: every routed tensor must have expert_count as the last dim
    bad_e = [t["name"] for t in routed if t["dims"][-1] != E]
    if bad_e:
        warns.append("%d routed tensors do not have expert_count=%s as last dim (e.g. %s): expert bytes = R/E may be wrong" % (len(bad_e), E, bad_e[0]))
    per_layer = {}
    for t in routed:
        per_layer[layer_of(t["name"])] = per_layer.get(layer_of(t["name"]), 0) + t["bytes"]
    uniform = len(set(per_layer.values())) <= 1
    frac = (K / E) if routed else 0.0
    routed_tok = R * frac
    per_tok = N + routed_tok
    per_exp = (R / (Lm * E)) if routed and Lm else 0

    P("# gguf_remote_bytes  repo=%s  %s" % (repo, selector))
    P("# MEASURED = from the real GGUF headers (HTTP Range); ARGUMENTED = expectation over experts / disk speed. GB = 1e9 bytes.")
    P("")
    P("== metadata (part 1) MEASURED ==")
    P("general.architecture = %s | general.name = %s" % (kv0.get("general.architecture"), kv0.get("general.name")))
    P("expert_count = %s %s | expert_used_count = %s %s | block_count = %s | leading_dense_block_count = %s" % (
        E, dict(hitsE) if len(hitsE) > 1 else "", K, dict(hitsK) if len(hitsK) > 1 else "", NB, ND if ND is not None else "(absent)"))
    P("parts = %d | tensors = %d | files total = %d bytes (%.3f GB) | tensor bytes = %d (%.3f GB) | headers+padding = %d bytes" % (
        len(parts), len(tensors), tot_files, tot_files / GB, tot_tensor, tot_tensor / GB, tot_files - tot_tensor))
    P("MoE layers (distinct blk.N with routed tensors) = %d (first %s, last %s)%s" % (
        Lm, moe_layers[0] if moe_layers else None, moe_layers[-1] if moe_layers else None, "" if uniform else "  [NOT uniform bytes per layer]"))
    for w in warns:
        P("WARNING: " + w)
    P("")
    P("== GATE (per part, exact) ==")
    P("%-4s %-52s %14s %14s %5s  %s" % ("part", "file", "API size", "hdr+tensors", "tens", "result"))
    for i, g in enumerate(gates):
        P("%-4d %-52s %14d %14d %5d  %s" % (i + 1, os.path.basename(g["path"])[:52], g["api_size"], g["expected_size"], g["tensors"], "OK" if g["diff"] == 0 else "FAIL"))
    P("GATE PASSED: %d/%d parts exact (tolerance 0 bytes); offsets contiguous+aligned; split.count/tensors.count/duplicates/Content-Range checked" % (len(gates), len(gates)))
    P("")
    P("== bytes per group x quantization type (MEASURED) ==")
    by = {}
    for t in tensors:
        g = "routed" if t["routed"] else t["group"]
        d = by.setdefault(g, {})
        e = d.setdefault(t["type_name"], [0, 0])
        e[0] += t["bytes"]
        e[1] += 1
    order = ["routed"] + list(GROUPS)
    P("%-12s %14s %9s  %s" % ("group", "bytes", "GB", "types: bytes (tensors, %)"))
    for g in order:
        if g not in by:
            continue
        tot = sum(v[0] for v in by[g].values())
        ty = "; ".join("%s: %d (%d, %.1f%%)" % (n, v[0], v[1], 100 * v[0] / tot) for n, v in sorted(by[g].items(), key=lambda x: -x[1][0]))
        P("%-12s %14d %9.3f  %s" % (g, tot, tot / GB, ty))
    P("%-12s %14d %9.3f" % ("TOTAL", tot_tensor, tot_tensor / GB))
    P("")
    P("== split ==")
    P("routed (ffn_*_exps)                  : %14d bytes = %9.3f GB" % (R, R / GB))
    P("not routed WITH token_embd            : %14d bytes = %9.3f GB" % (N_all, N_all / GB))
    P("not routed WITHOUT token_embd (used)  : %14d bytes = %9.3f GB   (token_embd = %d bytes = %.3f GB)" % (N, N / GB, emb, emb / GB))
    P("  why without: token_embd is a gather, 1 row (ne0 elements) per token, not the whole tensor; the LM head (output.weight) is a matmul and IS read whole.")
    if routed:
        P("routed per MoE layer (mean)           : %14.0f bytes = %9.3f GB%s" % (R / Lm, R / Lm / GB, "" if uniform else " (mean only)"))
        P("bytes per expert (per layer, mean)    : %14.0f bytes = %9.3f MB  [= routed / (MoE layers x expert_count)]" % (per_exp, per_exp / 1e6))
        P("bytes per token, routed (ARGUMENTED)  : %14.0f bytes = %9.3f GB  [= routed x %d/%d = %.4f%%]" % (routed_tok, routed_tok / GB, K, E, 100 * frac))
    P("")
    P("== bytes per decoded token ==")
    P("  routed experts   (ARGUMENTED expectation) : %9.3f GB" % (routed_tok / GB))
    P("  not routed       (MEASURED, no embedding) : %9.3f GB   (read in EVERY token)" % (N / GB))
    P("  TOTAL per token                           : %9.3f GB   (%.1f%% routed)" % (per_tok / GB, 100 * routed_tok / per_tok if per_tok else 0))
    P("  model size on disk                        : %9.3f GB   -> a token reads %.2f%% of it" % (tot_files / GB, 100 * per_tok / tot_files))
    P("  read-only time per token (ARGUMENTED: ignores compute, disk at a constant speed; routed experts as one block):")
    for s in SPEEDS:
        P("    %d GB/s : %8.2f s/token   (routed only: %7.2f s)" % (s, per_tok / GB / s, routed_tok / GB / s))
    P("")
    P("== how much of the not-routed (no embedding, %.3f GB) fits in a budget (sum of tensors, MEASURED) ==" % (N / GB))
    budget_rows = []
    for b in BUDGETS:
        fit = min(b * GB, N)
        budget_rows.append((b, fit))
        P("  %2d GB : %s  (%.1f%% of it, %.3f GB stay on disk)" % (b, "fits ALL" if N <= b * GB else "does NOT fit", 100 * fit / N if N else 100, (N - fit) / GB))
    P("")
    P("limits: a real token reads exactly %s experts per layer, WHICH changes per token; the expectation is exact only for equal-size experts per layer (uniform=%s)." % (K, uniform))
    P("traffic: headers only, %d bytes downloaded in %d Range requests (%.3f GB; parts: min %d, max %d bytes) in %.0f s" % (
        dl_total, downloaded["requests"], dl_total / GB, min(dl_parts), max(dl_parts), elapsed))

    js = {
        "repo": repo, "selector": selector, "parts": [dict(g) for g in gates], "gate": {"passed": True, "tolerance_bytes": 0},
        "metadata": {"general.architecture": kv0.get("general.architecture"), "general.name": kv0.get("general.name"),
                     "expert_count": E, "expert_used_count": K, "block_count": NB, "leading_dense_block_count": ND,
                     "alignment": meta["alignment"]},
        "model_bytes_on_disk": tot_files, "tensor_bytes": tot_tensor, "tensor_count": len(tensors),
        "moe_layers": Lm, "moe_layer_indices": moe_layers, "routed_bytes_uniform_per_layer": uniform, "warnings": warns,
        "routed_bytes": R, "nonrouted_bytes_with_token_embd": N_all, "nonrouted_bytes_without_token_embd": N, "token_embd_bytes": emb,
        "bytes_per_expert_mean": per_exp, "routed_bytes_per_token_expected": routed_tok, "expert_fraction_used": frac,
        "bytes_per_token_total": per_tok,
        "bytes_per_token_label": "routed = ARGUMENTED expectation; non-routed = MEASURED (without token_embd)",
        "seconds_per_token_read_only_ARGUMENTED": {"%d_GBps" % s: per_tok / GB / s for s in SPEEDS},
        "nonrouted_fit_budget_bytes": {"%d_GB" % b: int(fit) for b, fit in budget_rows},
        "groups": {g: {"bytes": sum(v[0] for v in by[g].values()), "types": {n: {"bytes": v[0], "tensors": v[1]} for n, v in by[g].items()}} for g in by},
        "download": {"bytes_total": dl_total, "requests": downloaded["requests"], "bytes_per_part": dl_parts},
        "tensors": [{"name": t["name"], "type": t["type_name"], "dims": t["dims"], "bytes": t["bytes"], "group": "routed" if t["routed"] else t["group"],
                     "part": t["part"], "file_offset": t["file_offset"]} for t in tensors],
    }
    return "\n".join(L) + "\n", js


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--subdir")
    g.add_argument("--file", help="single .gguf at the repo root")
    ap.add_argument("--out-json")
    ap.add_argument("--out-txt")
    a = ap.parse_args()
    t0 = time.time()

    parts = list_parts(a.repo, a.subdir, a.file)
    print("listed %d part(s), %.3f GB" % (len(parts), sum(p["size"] for p in parts) / GB), file=sys.stderr)

    def work(ip):
        i, p = ip
        h, n = read_part_header(a.repo, p["path"], p["size"])
        print("  part %d/%d %s: header in %d bytes (%d tensors)" % (i + 1, len(parts), os.path.basename(p["path"]), n, len(h["tensors"])), file=sys.stderr)
        return h, n

    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(work, enumerate(parts)))
    except Exception as e:  # network / parse problem before the gate: no result either
        print("ERROR reading headers: %s: %s\nNothing is reported as measured (downloaded %d bytes)." % (type(e).__name__, e, downloaded["bytes"]), file=sys.stderr)
        sys.exit(1)
    headers = [r[0] for r in res]
    dl_parts = [r[1] for r in res]

    gates, tensors = [], []
    try:
        names = set()
        for i, (p, h) in enumerate(zip(parts, headers)):
            ts, facts = gate_part(i, p, h)
            facts["header_bytes_downloaded"] = dl_parts[i]
            gates.append(facts)
            for t in ts:
                if t["name"] in names:
                    raise GateError("duplicate tensor name %s (part %s)" % (t["name"], p["path"]))
                names.add(t["name"])
                r, grp = classify(t["name"])
                tensors.append(dict(t, routed=r, group=grp, part=os.path.basename(p["path"]), file_offset=h["data_start"] + t["offset"]))
        kv0 = headers[0]["kv"]
        sc = kv0.get("split.count")
        if sc is not None and sc != len(parts):
            raise GateError("split.count = %s but %d parts listed" % (sc, len(parts)))
        stc = kv0.get("split.tensors.count")
        if stc is not None and stc != len(tensors):
            raise GateError("split.tensors.count = %s but %d tensors found" % (stc, len(tensors)))
        if sc is not None:
            for i, h in enumerate(headers):
                if h["kv"].get("split.no") != i:
                    raise GateError("part %d has split.no=%s (expected %d)" % (i + 1, h["kv"].get("split.no"), i))
        txt, js = build_report(a.repo, ("--subdir " + a.subdir) if a.subdir else ("--file " + a.file), parts, headers, gates, tensors,
                               dict(headers[0], kv=kv0), sum(dl_parts), dl_parts, time.time() - t0)
    except (GateError, ValueError, RuntimeError) as e:
        print("GATE FAILED / ERROR: %s\nNothing is reported as measured." % e, file=sys.stderr)
        print("downloaded %d bytes before stopping" % downloaded["bytes"], file=sys.stderr)
        sys.exit(2)

    sys.stdout.write(txt)
    for path, content in ((a.out_txt, txt), (a.out_json, json.dumps(js, indent=1) + "\n")):
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(content)


if __name__ == "__main__":
    main()
