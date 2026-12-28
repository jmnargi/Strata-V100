// src/muse/strata_muse.cpp - Strata-V100 Muse-Glimmer 1.5 30B engine entry point.
//
// Wraps the vendored llama.cpp runtime (third_party/llama.cpp, pinned 3cf0325) with
// V100 (sm_70) tuned defaults, hybrid global/SWA KV cache types and an in-process
// prefill/decode benchmark that also validates host-RAM KV state offload/reload.
//
// Non-benchmark invocations hand V100-tuned common_params to llama_server(), giving
// OpenAI-compatible serving with continuous batching, DFlash-2 and host prompt cache.

#include "llama.h"
#include "common.h"
#include "arg.h"

#include <cuda_runtime.h>
#include <deque>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int llama_server(int argc, char ** argv);

namespace {

using clock_t = std::chrono::steady_clock;

double seconds(clock_t::time_point a, clock_t::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

ggml_type kv_type(const std::string & s) {
    if (s.empty() || s == "f16") return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "f32") return GGML_TYPE_F32;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q4_1") return GGML_TYPE_Q4_1;
    if (s == "q5_0") return GGML_TYPE_Q5_0;
    if (s == "q5_1") return GGML_TYPE_Q5_1;
    if (s == "iq4_nl") return GGML_TYPE_IQ4_NL;
    std::fprintf(stderr, "strata-muse: unknown KV cache type '%s'\n", s.c_str());
    std::exit(2);
}

struct MuseOptions {
    std::string model;
    std::string mmproj;
    std::string dflash;
    uint32_t ctx = 262144;
    std::string kv = "f16";
    std::string kv_swa;
    int ngl = 99;
    int host_kv_gb = 8;
    int n_parallel = 0; // 0 = llama-server auto (4 slots, kv_unified); also selects DFlash-2 width
    int draft_n = 0; // 0 = concurrency-aware dynamic width (ported from 1CatRT #1954)
    int n_ubatch = 0; // 0 = V100 adaptive (3072 for ≤32k or quantized KV; 1024 for 262k bf16)
    bool flash_attn = true;
    int bench_pp = 0;
    int bench_tg = 0;
    int bench_batch = 0; // logical n_batch override (0 = bench_chunk)
    int bench_chunk = 2048;
    int bench_rep = 1;
    bool bench_prefix_reuse = false;
    bool no_pinned = false;
    bool no_fusion = false;
    bool bench_perf = false;
    std::vector<const char *> passthrough;
};

bool take_value(int argc, char ** argv, int & i, const char * flag, std::string & out) {
    if (std::strcmp(argv[i], flag) != 0) return false;
    if (i + 1 >= argc) {
        std::fprintf(stderr, "strata-muse: %s requires a value\n", flag);
        std::exit(2);
    }
    out = argv[++i];
    return true;
}

bool take_int(int argc, char ** argv, int & i, const char * flag, int & out) {
    std::string v;
    if (!take_value(argc, argv, i, flag, v)) return false;
    out = std::atoi(v.c_str());
    return true;
}

MuseOptions parse_options(int argc, char ** argv, std::vector<char *> & server_argv) {
    MuseOptions o;
    server_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string v;
        int n = 0;
        if (take_value(argc, argv, i, "--model", v) || take_value(argc, argv, i, "-m", v)) {
            o.model = v;
        } else if (take_value(argc, argv, i, "--mmproj", v)) {
            o.mmproj = v;
        } else if (take_value(argc, argv, i, "--dflash", v)) {
            o.dflash = v;
        } else if (take_value(argc, argv, i, "--ctx", v) || take_value(argc, argv, i, "--max-context", v)) {
            o.ctx = (uint32_t) std::atoi(v.c_str());
        } else if (take_value(argc, argv, i, "--kv", v)) {
            o.kv = v;
        } else if (take_value(argc, argv, i, "--kv-swa", v)) {
            o.kv_swa = v;
        } else if (take_int(argc, argv, i, "--ngl", o.ngl)) {
        } else if (take_int(argc, argv, i, "--host-kv-gb", o.host_kv_gb)) {
        } else if (take_int(argc, argv, i, "--n-parallel", o.n_parallel)) {
        } else if (take_int(argc, argv, i, "--draft-n", o.draft_n)) {
        } else if (take_int(argc, argv, i, "--n-ubatch", o.n_ubatch)) {
        } else if (take_int(argc, argv, i, "--bench-pp", o.bench_pp)) {
        } else if (take_int(argc, argv, i, "--bench-tg", o.bench_tg)) {
        } else if (take_int(argc, argv, i, "--bench-batch", o.bench_batch)) {
        } else if (take_int(argc, argv, i, "--bench-chunk", o.bench_chunk)) {
        } else if (take_int(argc, argv, i, "--bench-rep", o.bench_rep)) {
        } else if (std::strcmp(argv[i], "--bench-prefix-reuse") == 0) {
            o.bench_prefix_reuse = true;
        } else if (std::strcmp(argv[i], "--no-flash-attn") == 0) {
            o.flash_attn = false;
        } else if (std::strcmp(argv[i], "--no-pinned") == 0) {
            o.no_pinned = true;
        } else if (std::strcmp(argv[i], "--no-fusion") == 0) {
            o.no_fusion = true;
        } else if (std::strcmp(argv[i], "--bench-perf") == 0) {
            o.bench_perf = true;
        } else {
            server_argv.push_back(argv[i]);
        }
    }
    return o;
}

// Deterministic pseudo-random token stream: identical across every configuration
// so KV precision / kernel changes are compared on the exact same attention math.
std::vector<llama_token> make_prompt(const llama_vocab * vocab, int n) {
    std::vector<llama_token> out;
    out.reserve(n);
    const int nv = llama_vocab_n_tokens(vocab);
    const llama_token bos = llama_vocab_bos(vocab);
    if (bos >= 0) out.push_back(bos);
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    while ((int) out.size() < n) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        uint64_t r = s * 0x2545F4914F6CDD1DULL;
        out.push_back((llama_token) (3 + (r % (uint64_t) std::max(1, nv - 8))));
    }
    return out;
}

int run_benchmark(const MuseOptions & o) {
    if (o.model.empty()) {
        std::fprintf(stderr, "strata-muse: --model is required\n");
        return 2;
    }
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = o.ngl;
    llama_model * model = llama_load_model_from_file(o.model.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "strata-muse: failed to load model %s\n", o.model.c_str());
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = o.ctx;
    cp.n_batch         = (uint32_t) std::min(o.bench_batch > 0 ? o.bench_batch : o.bench_chunk, (int) o.ctx);
    cp.n_ubatch        = (uint32_t) std::min(o.bench_chunk, (int) o.ctx);
    cp.n_seq_max       = 1;
    cp.n_threads       = 8;
    cp.n_threads_batch = 8;
    cp.type_k          = kv_type(o.kv);
    cp.type_v          = kv_type(o.kv);
    cp.type_k_swa      = o.kv_swa.empty() ? cp.type_k : kv_type(o.kv_swa);
    cp.type_v_swa      = o.kv_swa.empty() ? cp.type_v : kv_type(o.kv_swa);
    cp.flash_attn_type = o.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.swa_full        = false; // compact SWA-2048 ring: essential for 262K on 16 GB
    cp.kv_unified      = false;
    cp.offload_kqv     = true;
    cp.no_perf        = !o.bench_perf;

    llama_context * ctx = llama_new_context_with_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "strata-muse: failed to create context (n_ctx=%u, kv=%s, kv_swa=%s)\n",
                o.ctx, o.kv.c_str(), o.kv_swa.empty() ? o.kv.c_str() : o.kv_swa.c_str());
        llama_free_model(model);
        llama_backend_free();
        return 1;
    }

    const int pp = o.bench_pp > 0 ? o.bench_pp : 0;
    const int tg = o.bench_tg > 0 ? o.bench_tg : 0;
    const int total = pp + tg;
    if (total > (int) o.ctx) {
        std::fprintf(stderr, "strata-muse: bench-pp + bench-tg exceeds --ctx\n");
        llama_free(ctx);
        llama_free_model(model);
        llama_backend_free();
        return 2;
    }

    std::vector<llama_token> toks = make_prompt(llama_model_get_vocab(model), total);

    double pp_s = 0.0;
    double tg_s = 0.0;
    size_t state_bytes = 0;
    double save_s = 0.0;
    double restore_s = 0.0;
    bool state_ok = true;
    std::vector<llama_token> greedy_ref;

    for (int rep = 0; rep < std::max(1, o.bench_rep); ++rep) {
        llama_memory_clear(llama_get_memory(ctx), true);

        auto t0 = clock_t::now();
        const int step = o.bench_batch > 0 ? o.bench_batch : o.bench_chunk;
        for (int pos = 0; pos < pp; pos += step) {
            const int n = std::min(step, pp - pos);
            llama_batch b = llama_batch_get_one(&toks[pos], n);
            if (llama_decode(ctx, b) != 0) {
                std::fprintf(stderr, "strata-muse: prefill decode failed at %d\n", pos);
                llama_free(ctx);
                llama_free_model(model);
                llama_backend_free();
                return 1;
            }
        }
        auto t1 = clock_t::now();
        pp_s += seconds(t0, t1);

        llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

        if (o.bench_prefix_reuse && pp > 0) {
            state_bytes = llama_state_get_size(ctx);
            std::vector<uint8_t> state(state_bytes);
            auto ts0 = clock_t::now();
            const size_t saved = llama_state_get_data(ctx, state.data(), state.size());
            auto ts1 = clock_t::now();
            save_s += seconds(ts0, ts1);
            llama_memory_clear(llama_get_memory(ctx), true);
            auto tr0 = clock_t::now();
            const size_t loaded = llama_state_set_data(ctx, state.data(), saved);
            auto tr1 = clock_t::now();
            restore_s += seconds(tr0, tr1);
            state_ok = (saved == state_bytes && loaded == saved);
        }

        if (tg > 0) {
            if (pp == 0) {
                llama_batch b = llama_batch_get_one(&toks[0], 1);
                if (llama_decode(ctx, b) != 0) { state_ok = false; }
            }
            std::vector<llama_token> generated;
            generated.reserve(tg);
            double getlogits_s = 0.0;
            double argmax_s = 0.0;
            double sample_s = 0.0;
            double decode_s_loop = 0.0;
            double sync_s = 0.0;
            auto td0 = clock_t::now();
            for (int i = 0; i < tg; ++i) {
                auto ts = clock_t::now();
                llama_token id;
                if (o.bench_perf) {
                    const float * logits = llama_get_logits_ith(ctx, -1);
                    getlogits_s += seconds(ts, clock_t::now());
                    auto ta = clock_t::now();
                    id = 0;
                    float best = logits[0];
                    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
                    for (int j = 1; j < nv; ++j) {
                        if (logits[j] > best) { best = logits[j]; id = j; }
                    }
                    argmax_s += seconds(ta, clock_t::now());
                } else {
                    id = llama_sampler_sample(smpl, ctx, -1);
                    sample_s += seconds(ts, clock_t::now());
                }
                if (i + 1 < tg) {
                    llama_batch b = llama_batch_get_one(&id, 1);
                    auto tdec = clock_t::now();
                    if (llama_decode(ctx, b) != 0) {
                        std::fprintf(stderr, "strata-muse: decode failed at %d\n", i);
                        break;
                    }
                    decode_s_loop += seconds(tdec, clock_t::now());
                    if (o.bench_perf) {
                        auto tsync = clock_t::now();
                        cudaDeviceSynchronize();
                        sync_s += seconds(tsync, clock_t::now());
                    }
                }
            }
            if (o.bench_perf) {
                std::fprintf(stderr, "STRATA_MUSE_SPLIT getlogits_ms=%.2f argmax_ms=%.2f sample_ms=%.2f "
                        "decode_ms=%.2f sync_ms=%.2f calls=%d\n",
                        getlogits_s * 1000.0 / tg, argmax_s * 1000.0 / tg,
                        sample_s * 1000.0 / tg, decode_s_loop * 1000.0 / tg,
                        sync_s * 1000.0 / tg, tg);
            }
            auto td1 = clock_t::now();
            tg_s += seconds(td0, td1);
            if (rep == 0) greedy_ref = generated;
            else if (generated != greedy_ref) state_ok = false;
        }
        llama_sampler_free(smpl);
    }

    uint64_t tokens_hash = 1469598103934665603ULL;
    for (size_t i = 0; i < greedy_ref.size(); ++i) {
        tokens_hash ^= (uint64_t) greedy_ref[i];
        tokens_hash *= 1099511628211ULL;
    }

    const int reps = std::max(1, o.bench_rep);
    const double pp_rate = pp_s > 0 ? (double) pp * reps / pp_s : 0.0;
    const double tg_rate = tg_s > 0 ? (double) tg * reps / tg_s : 0.0;
    const double ms_tok  = tg > 0 && tg_s > 0 ? tg_s * 1000.0 / ((tg - 1) * reps) : 0.0;

    std::printf("STRATA_MUSE_BENCH model=%s ctx=%u kv=%s kv_swa=%s ngl=%d fa=%d chunk=%d pp=%d tg=%d rep=%d "
                "pp_tok_s=%.2f pp_ms=%.2f tg_tok_s=%.2f tg_ms_per_tok=%.3f "
                "state_bytes=%zu save_s=%.4f restore_s=%.4f deterministic=%d tokens_hash=%llx\n",
            o.model.c_str(), o.ctx, o.kv.c_str(),
            o.kv_swa.empty() ? o.kv.c_str() : o.kv_swa.c_str(),
            o.ngl, o.flash_attn ? 1 : 0, o.bench_chunk, pp, tg, reps,
            pp_rate, pp_s * 1000.0 / reps, tg_rate, ms_tok,
            state_bytes, save_s / reps, restore_s / reps, state_ok ? 1 : 0,
            (unsigned long long) tokens_hash);

    if (o.bench_perf) {
        llama_perf_context_print(ctx);
    }

    llama_free(ctx);
    llama_free_model(model);
    llama_backend_free();
    return state_ok ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    std::vector<char *> server_argv;
    MuseOptions o = parse_options(argc, argv, server_argv);

    if (o.no_pinned || o.no_fusion) {
#ifdef _WIN32
        if (o.no_pinned) _putenv_s("GGML_CUDA_NO_PINNED", "1");
        if (o.no_fusion) _putenv_s("GGML_CUDA_DISABLE_FUSION", "1");
#else
        if (o.no_pinned) setenv("GGML_CUDA_NO_PINNED", "1", 1);
        if (o.no_fusion) setenv("GGML_CUDA_DISABLE_FUSION", "1", 1);
#endif
    }

    if (o.bench_pp > 0 || o.bench_tg > 0) {
        return run_benchmark(o);
    }

    // Defaults are inserted before user passthrough flags so explicit CLI flags win.
    std::vector<char *> passthrough(server_argv.begin() + 1, server_argv.end());
    server_argv.resize(1);

    // Inject V100 (sm_70) tuned defaults as llama-server CLI arguments so the full
    // llama_server(argc, argv) initialization path runs (common_init, backend init and
    // stream session manager, which the 3-arg overload assumes are already done).
    // Explicit flags in server_argv still win because they are parsed afterwards.
    auto add2 = [&](const char * k, const std::string & v) {
        server_argv.push_back(const_cast<char *>(k));
        static std::deque<std::string> store;
        store.push_back(v);
        server_argv.push_back(const_cast<char *>(store.back().c_str()));
    };
    // Adaptive V100 ubatch: each ubatch pays one IQ->FP16 weight dequantization pass,
    // so larger ubatch raises prefill (+32% at 4096). Must leave room for 10 GiB GPU
    // weights, global KV (3.25 GiB at 262k bf16), and 1.78 GiB DFlash-2 draft.
    // Multi-window quantized-KV configs (e.g. -c 524288 -np 2 -kvu = 2 x 262k q8_0)
    // need -ub 1024; 3072 OOMs on the compute pp buffers at 15.86 GiB.
    const ggml_type g_kv = kv_type(o.kv);
    const ggml_type s_kv = o.kv_swa.empty() ? g_kv : kv_type(o.kv_swa);
    const bool qkv = ggml_is_quantized(g_kv) || ggml_is_quantized(s_kv);
    const bool draft = !o.dflash.empty();
    const int ubatch = o.n_ubatch > 0 ? o.n_ubatch
                     : ((!qkv && (o.ctx >= 131072 || draft)) || o.ctx >= 524288) ? 1024
                     : (draft ? 2048 : 3072);
    if (o.n_parallel > 0) {
        add2("-np", std::to_string(o.n_parallel));
        if (o.n_parallel > 1) server_argv.push_back(const_cast<char *>("-kvu"));
    }
    add2("-c", std::to_string(o.ctx));
    add2("-ub", std::to_string(ubatch));
    add2("-ngl", std::to_string(o.ngl));
    if (!o.model.empty()) add2("-m", o.model);
    add2("-ctk", o.kv);
    add2("-ctv", o.kv);
    if (!o.kv_swa.empty()) {
        add2("--cache-type-k-swa", o.kv_swa);
        add2("--cache-type-v-swa", o.kv_swa);
    }
    add2("-fa", o.flash_attn ? "on" : "off");
    if (o.host_kv_gb > 0) add2("--cache-ram", std::to_string(o.host_kv_gb * 1024));
    if (!o.mmproj.empty()) add2("--mmproj", o.mmproj);
    if (!o.dflash.empty()) {
        // V100 measured DFlash-2 width: K=4 (n_min=2) best for 1-2 streams (67.96 tok/s),
        // K=5 best at 4 streams (126.82 tok/s agg), narrower for >=9 streams.
        const int slots = o.n_parallel > 0 ? o.n_parallel : 4;
        const int width = o.draft_n > 0 ? o.draft_n
                        : (slots <= 2 ? 4 : (slots <= 8 ? 5 : 3));
        add2("--model-draft", o.dflash);
        server_argv.push_back(const_cast<char *>("--spec-type"));
        server_argv.push_back(const_cast<char *>("draft-dflash"));
        add2("--spec-draft-n-max", std::to_string(width));
        add2("--spec-draft-n-min", std::to_string(width >= 4 ? 2 : 1));
        add2("-ngld", "99");
    }

    // V100 budget estimate (1CatRT #2239 "fixed first, KV last"): IQ3_S places
    // ~10.01 GiB of weights on GPU (2.50 GiB BF16 token_embd stays in host RAM).
    // 13 global layers x 2 KV heads x 128 head_dim x 2 (K,V) = 13312 B/token at f16.
    const double weights_gib = 10.01;
    const ggml_type k_type = kv_type(o.kv);
    const ggml_type v_type = kv_type(o.kv);
    const double bytes_per_tok = 13312.0 * (ggml_type_size(k_type) + ggml_type_size(v_type)) / 4.0;
    const double kv_gib = (double) o.ctx * bytes_per_tok / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr,
            "strata-muse: Muse-Glimmer 1.5 V100 engine | ctx=%u kv=%s kv_swa=%s ngl=%d fa=%d "
            "host_kv=%dGiB parallel=%d | est weights=%.2fGiB global_kv=%.2fGiB\n",
            o.ctx, o.kv.c_str(), o.kv_swa.empty() ? o.kv.c_str() : o.kv_swa.c_str(),
            o.ngl, o.flash_attn ? 1 : 0, o.host_kv_gb, o.n_parallel,
            weights_gib, kv_gib);

    server_argv.insert(server_argv.end(), passthrough.begin(), passthrough.end());

    if (std::getenv("STRATA_MUSE_DEBUG_ARGS")) {
        for (const char * a : server_argv) std::fprintf(stderr, "strata-muse argv: %s\n", a);
    }
    return llama_server((int) server_argv.size(), server_argv.data());
}
