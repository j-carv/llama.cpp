// moe-route-probe: teacher-forced capture of the MoE routing and the hidden states of every layer.
//
// Feeds a text through the model (prompt processing, no sampling) and, through the scheduler's eval
// callback, appends these tensors of every layer to <out>/<kind>-<il>.bin, one row per token:
//
//   ffn_moe_topk    i32 [n_expert_used]  experts selected by the layer
//   ffn_moe_logits  f32 [n_expert]       router logits
//   ffn_norm        f32 [n_embd]         input of the router of the layer
//   ffn_inp         f32 [n_embd]         residual stream after the attention of the layer
//   l_out           f32 [n_embd]         residual stream after the layer
//   attn_norm       f32 [n_embd]         input of the attention of the layer; NOT captured by default (see PROBE_KINDS).
//                                        At layer 0 it is rmsnorm(token embedding) * g, which validates an offline embedding.
//
// plus <out>/tokens.bin (i32) and <out>/meta.txt (key=value).
// The offline analysis (router lens, temporal baselines) is scripts/moe_route_analysis.py.
//
//   PROBE_OUT         output directory (default: moe_probe_out)
//   PROBE_MAX_TOKENS  limit of the tokens fed to the model (default: 4096)
//   PROBE_KINDS       comma-separated kinds to capture (default: ffn_moe_topk,ffn_moe_logits,ffn_norm,ffn_inp,l_out)
//
//   llama-moe-route-probe -m model.gguf -f text.txt -t 6

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

const char * const kinds[] = { "ffn_moe_topk", "ffn_moe_logits", "ffn_norm", "ffn_inp", "l_out", "attn_norm" };

// captured when PROBE_KINDS is not set (attn_norm only on request: it is one more hidden state per layer)
const char * const default_kinds[] = { "ffn_moe_topk", "ffn_moe_logits", "ffn_norm", "ffn_inp", "l_out" };

struct capture {
    std::string dir;
    std::set<std::string> enabled;          // the kinds to capture
    std::map<std::string, FILE *>  files;   // "kind-il" -> file
    std::map<std::string, int64_t> rows;    // "kind-il" -> rows written
    std::map<std::string, int64_t> width;   // "kind-il" -> elements per row
    std::vector<uint8_t> buf;
    int64_t n_embd   = 0;
    int64_t n_expert = 0;
    int64_t n_used   = 0;
    std::string error;                      // first error met in the callback, checked at the end
};

// "ffn_norm-3" -> kind "ffn_norm", il 3. Names with a suffix, e.g. "ffn_norm-3 (copy)", are not ours.
bool parse_name(const char * name, std::string & kind, int & il) {
    for (const char * k : kinds) {
        const size_t n = strlen(k);
        if (strncmp(name, k, n) != 0 || name[n] != '-' || name[n + 1] == '\0') {
            continue;
        }
        char * end = nullptr;
        const long v = strtol(name + n + 1, &end, 10);
        if (*end != '\0') {
            return false;
        }
        kind = k;
        il   = (int) v;
        return true;
    }
    return false;
}

bool capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * c = (capture *) user_data;

    std::string kind;
    int il = -1;
    if (!parse_name(t->name, kind, il) || c->enabled.count(kind) == 0) {
        return !ask; // do not ask for the data of the others, so the graph is not split around them
    }
    if (ask) {
        return true;
    }

    const bool        is_ids    = kind == "ffn_moe_topk";
    const ggml_type   want_type = is_ids ? GGML_TYPE_I32 : GGML_TYPE_F32;
    if (t->type != want_type || t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != ggml_type_size(t->type)) {
        if (c->error.empty()) {
            c->error = std::string("unexpected layout for ") + t->name + ": type " + ggml_type_name(t->type);
        }
        return true;
    }

    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const std::string key = kind + "-" + std::to_string(il);

    auto it = c->files.find(key);
    if (it == c->files.end()) {
        const std::string path = c->dir + "/" + key + ".bin";
        FILE * f = fopen(path.c_str(), "wb");
        if (f == nullptr) {
            if (c->error.empty()) {
                c->error = "cannot open " + path;
            }
            return true;
        }
        it = c->files.emplace(key, f).first;
        c->width[key] = ne0;
        c->rows[key]  = 0;
    } else if (c->width[key] != ne0) {
        if (c->error.empty()) {
            c->error = "the width of " + key + " changed";
        }
        return true;
    }

    if (kind == "ffn_moe_topk")   { c->n_used   = ne0; }
    if (kind == "ffn_moe_logits") { c->n_expert = ne0; }
    if (kind == "ffn_norm")       { c->n_embd   = ne0; }

    // the rows of a view (the top-k of the router is one) are not contiguous, read them one by one
    const size_t row_bytes = (size_t) ne0*t->nb[0];
    c->buf.resize(row_bytes);
    for (int64_t r = 0; r < ne1; ++r) {
        ggml_backend_tensor_get(t, c->buf.data(), (size_t) r*t->nb[1], row_bytes);
        fwrite(c->buf.data(), 1, row_bytes, it->second);
    }
    c->rows[key] += ne1;

    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    capture cap;
    cap.dir = getenv("PROBE_OUT") != nullptr ? getenv("PROBE_OUT") : "moe_probe_out";
    const size_t max_tokens = getenv("PROBE_MAX_TOKENS") != nullptr ? (size_t) atoll(getenv("PROBE_MAX_TOKENS")) : 4096;

    if (const char * env = getenv("PROBE_KINDS"); env != nullptr && *env != '\0') {
        std::string s = env;
        for (size_t pos = 0; pos <= s.size();) {
            const size_t end = std::min(s.find(',', pos), s.size());
            cap.enabled.insert(s.substr(pos, end - pos));
            pos = end + 1;
        }
        for (const std::string & k : cap.enabled) {
            if (std::find(std::begin(kinds), std::end(kinds), k) == std::end(kinds)) {
                LOG_ERR("%s: unknown kind '%s' in PROBE_KINDS\n", __func__, k.c_str());
                return 1;
            }
        }
    } else {
        for (const char * k : default_kinds) {
            cap.enabled.insert(k);
        }
    }

    std::error_code ec;
    std::filesystem::create_directories(cap.dir, ec);
    if (ec) {
        LOG_ERR("%s: cannot create %s: %s\n", __func__, cap.dir.c_str(), ec.message().c_str());
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    params.cb_eval           = capture_cb;
    params.cb_eval_user_data = &cap;
    params.warmup            = false;

    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s: failed to init\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) {
        LOG_ERR("%s: there are no input tokens (give a text with -f or -p)\n", __func__);
        return 1;
    }

    const size_t limit = std::min<size_t>(max_tokens, (size_t) llama_n_ctx(ctx) - 1);
    if (tokens.size() > limit) {
        LOG_WRN("%s: %zu tokens, keeping the first %zu (PROBE_MAX_TOKENS / context size)\n", __func__, tokens.size(), limit);
        tokens.resize(limit);
    }
    const int32_t n_tokens = (int32_t) tokens.size();

    // every token is an output, else the last layer only keeps the rows of the outputs
    common_batch batch(ctx);
    for (int32_t i = 0; i < n_tokens; ++i) {
        batch.add(tokens[i], i, 0, true);
    }

    const int32_t chunk = std::min<int32_t>(512, params.n_batch);
    for (int32_t off = 0; off < n_tokens; off += chunk) {
        const int32_t n = std::min(chunk, n_tokens - off);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(off, n))) {
            LOG_ERR("%s: failed to eval the tokens %d..%d\n", __func__, off, off + n);
            return 1;
        }
        LOG_INF("%s: %d / %d tokens\n", __func__, off + n, n_tokens);
    }

    for (auto & kv : cap.files) {
        fclose(kv.second);
    }

    // coverage check: every captured stream must have exactly one row per token
    int bad = 0;
    std::map<std::string, int> layers_per_kind;
    std::vector<int> moe_layers;
    for (const auto & kv : cap.rows) {
        if (kv.second != n_tokens) {
            LOG_ERR("%s: %s has %lld rows, expected %d\n", __func__, kv.first.c_str(), (long long) kv.second, n_tokens);
            bad++;
        }
        const size_t dash = kv.first.rfind('-');
        layers_per_kind[kv.first.substr(0, dash)]++;
        if (kv.first.compare(0, dash, "ffn_moe_topk") == 0) {
            moe_layers.push_back(atoi(kv.first.c_str() + dash + 1));
        }
    }
    std::sort(moe_layers.begin(), moe_layers.end());

    if (!cap.error.empty()) {
        LOG_ERR("%s: %s\n", __func__, cap.error.c_str());
        bad++;
    }

    {
        const std::string path = cap.dir + "/tokens.bin";
        FILE * f = fopen(path.c_str(), "wb");
        if (f != nullptr) {
            fwrite(tokens.data(), sizeof(llama_token), tokens.size(), f);
            fclose(f);
        }
    }
    {
        const std::string path = cap.dir + "/meta.txt";
        FILE * f = fopen(path.c_str(), "w");
        if (f != nullptr) {
            fprintf(f, "model=%s\n", params.model.path.c_str());
            fprintf(f, "n_layer=%d\n", llama_model_n_layer(model));
            fprintf(f, "n_embd=%lld\n", (long long) cap.n_embd);
            fprintf(f, "n_expert=%lld\n", (long long) cap.n_expert);
            fprintf(f, "n_expert_used=%lld\n", (long long) cap.n_used);
            fprintf(f, "n_tokens=%d\n", n_tokens);
            fprintf(f, "moe_layers=");
            for (size_t i = 0; i < moe_layers.size(); ++i) {
                fprintf(f, "%s%d", i ? "," : "", moe_layers[i]);
            }
            fprintf(f, "\n");
            fclose(f);
        }
    }

    LOG_INF("\n%s: %d tokens, n_embd = %lld, n_expert = %lld, n_expert_used = %lld, %zu MoE layers\n", __func__,
            n_tokens, (long long) cap.n_embd, (long long) cap.n_expert, (long long) cap.n_used, moe_layers.size());
    for (const char * k : kinds) {
        if (cap.enabled.count(k)) {
            LOG_INF("%s:   %-15s %d layers\n", __func__, k, layers_per_kind[k]);
        }
    }
    LOG_INF("%s: written to %s%s\n", __func__, cap.dir.c_str(), bad ? " WITH ERRORS" : "");

    llama_backend_free();

    return bad ? 1 : 0;
}
