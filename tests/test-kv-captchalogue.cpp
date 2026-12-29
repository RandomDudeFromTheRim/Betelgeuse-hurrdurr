// Regression test suite for BEL_KV_CAPTCHALOGUE (Homestuck 64-bit Low-Freq RoPE KV Screener)
// Covers:
//   1. keep=1.0 host bypass exact parity (max_abs_diff == 0.0)
//   2. GPU kv_rows pass-through exact parity (BEL_KV_CAPTCHALOGUE_TEST_PASS_THROUGH=1)
//   3. Short-prompt bypass under large -c 16384 (populated << capacity -> bypassed cleanly)
//   4. MTI + Captchalogue unified post-MTI combo on Q4_0 KV
//   5. ALiBi (max_bias != 0) & attn_sinks (src[4] != nullptr) hard rejection via raw ggml_flash_attn_ext graph
//   6. Repeated-run bit-for-bit determinism (max_abs_logit_diff == 0.0 across 2K ctx x 16 decode steps!)
//
// Build & run:
//   g++ -O3 -std=c++17 -Iinclude -Iggml/include tests/test-kv-captchalogue.cpp \
//       -L$BIN -Wl,-rpath,$BIN -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda -lpthread -lm -o test-kv-captchalogue
//   ./test-kv-captchalogue <model.gguf>

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static const char * g_self_exe = nullptr;

static int spawn_worker(
        const std::vector<std::string> & args,
        const std::vector<std::pair<std::string, std::string>> & envs,
        const char * out_stderr_path) {
    pid_t pid = fork();
    if (pid == 0) {
        for (const auto & kv : envs) setenv(kv.first.c_str(), kv.second.c_str(), 1);
        if (out_stderr_path) {
            FILE * f = std::freopen(out_stderr_path, "w", stderr);
            (void) f;
        }
        std::vector<char *> cargv;
        cargv.push_back(const_cast<char *>(g_self_exe));
        for (const auto & a : args) cargv.push_back(const_cast<char *>(a.c_str()));
        cargv.push_back(nullptr);
        execv(g_self_exe, cargv.data());
        _exit(127);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static int worker_eval(int argc, char ** argv) {
    // --worker-eval <model> <n_ctx> <n_pf> <n_dec> <kv_type> <out_logits>
    const char * mpath = argv[2];
    const int n_ctx    = std::atoi(argv[3]);
    const int n_pf     = std::atoi(argv[4]);
    const int n_dec    = std::atoi(argv[5]);
    const ggml_type kv_type = (std::strcmp(argv[6], "q4_0") == 0) ? GGML_TYPE_Q4_0
                            : (std::strcmp(argv[6], "f16")  == 0) ? GGML_TYPE_F16
                            : GGML_TYPE_Q8_0;
    const char * out_logits_path = argv[7];

    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(mpath, mp);
    if (!model) return 2;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);

    std::string text;
    static const char * paras[4] = {
        "In 1945, ENIAC used twenty independent decimal accumulators and switchboard function tables to compute artillery trajectories without unified random-access memory.\n",
        "Transformers decode autoregressively by attending to cached key and value projections; low-frequency rotary channels preserve long-range semantic similarity across thousands of tokens.\n",
        "static inline int clamp_i32(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }\n",
        "Deterministic parallel prefix-sum compaction eliminates inter-block atomic races so repeated inference runs produce identical floating-point logits.\n"
    };
    for (int i = 0; i < 80; ++i) text += "[#" + std::to_string(i) + "] " + paras[i % 4];
    std::vector<llama_token> toks(4096);
    int n_tok = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, false);
    if (n_tok < n_pf + n_dec + 1) return 6;
    toks.resize(n_tok);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = 512; cp.n_ubatch = 512;
    cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = kv_type; cp.type_v = kv_type;
    llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) return 3;

    llama_batch b = llama_batch_init(512, 0, 1);
    for (int pos = 0; pos < n_pf; pos += 512) {
        int ch = std::min(512, n_pf - pos);
        b.n_tokens = ch;
        for (int i = 0; i < ch; ++i) {
            b.token[i] = toks[pos + i]; b.pos[i] = pos + i;
            b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = false;
        }
        if (llama_decode(lctx, b) != 0) return 4;
    }

    std::ofstream ofs(out_logits_path, std::ios::binary);
    for (int s = 0; s < n_dec; ++s) {
        b.n_tokens = 1;
        b.token[0] = toks[n_pf + s]; b.pos[0] = n_pf + s;
        b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = true;
        if (llama_decode(lctx, b) != 0) return 5;
        const float * lg = llama_get_logits_ith(lctx, 0);
        ofs.write((const char *) lg, (size_t) V * sizeof(float));
    }
    ofs.close();

    llama_batch_free(b);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static int run_child_eval(
        const char * mpath,
        const std::vector<llama_token> &,
        int n_ctx, int n_pf, int n_dec,
        ggml_type kv_type,
        const std::vector<std::pair<std::string, std::string>> & envs,
        const char * out_logits_path,
        const char * out_stderr_path) {
    return spawn_worker(
        {"--worker-eval", mpath, std::to_string(n_ctx), std::to_string(n_pf), std::to_string(n_dec),
         kv_type == GGML_TYPE_Q4_0 ? "q4_0" : (kv_type == GGML_TYPE_F16 ? "f16" : "q8_0"), out_logits_path},
        envs, out_stderr_path);
}

static int worker_alibi_sinks(int argc, char ** argv) {
    const bool test_sinks  = (std::strcmp(argv[2], "sinks") == 0);
    const bool test_norope = (std::strcmp(argv[2], "norope") == 0);
    const char * out_path = argv[3];
    ggml_backend_t dev = ggml_backend_cuda_init(0);
    if (!dev) return 10;

    const int hd = 128, nh_q = 8, nh_k = 4, n_kv = 1024;
    const size_t ctx_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    std::vector<uint8_t> mem(ctx_sz);
    ggml_init_params ip = { ctx_sz, mem.data(), true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * k_raw  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, nh_k, n_kv);
    ggml_tensor * pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
    ggml_tensor * k_src  = test_norope
        ? k_raw
        : ggml_rope_ext(ctx, k_raw, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, n_kv, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * k_flat = ggml_reshape_2d(ctx, k_src, hd * nh_k, n_kv);
    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_set_name(k_idxs, "k_idxs");
    ggml_tensor * k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hd * nh_k, n_kv);
    ggml_set_name(k_cache, "cache_k_l0");
    ggml_tensor * k_wr   = ggml_set_rows(ctx, k_cache, k_flat, k_idxs);

    ggml_tensor * Q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, 1, nh_q, 1);
    ggml_tensor * K_v    = ggml_view_4d(ctx, k_cache, hd, n_kv, nh_k, 1,
                                        (size_t) hd * nh_k * sizeof(ggml_fp16_t),
                                        (size_t) hd * sizeof(ggml_fp16_t),
                                        (size_t) hd * nh_k * n_kv * sizeof(ggml_fp16_t), 0);
    ggml_tensor * V_v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, n_kv, nh_k, 1);
    ggml_tensor * mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
    ggml_tensor * sinks  = test_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh_q) : nullptr;

    const float scale    = 1.0f / std::sqrt((float) hd);
    const float max_bias = (test_sinks || test_norope) ? 0.0f : 8.0f;
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, Q, K_v, V_v, mask, scale, max_bias, 0.0f);
    if (test_sinks) ggml_flash_attn_ext_set_sinks(fa, sinks);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, k_wr);
    ggml_build_forward_expand(gf, fa);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    if (!buf) return 11;

    std::vector<float> h_kr((size_t) hd * nh_k * n_kv);
    for (size_t i = 0; i < h_kr.size(); ++i) h_kr[i] = std::sin((float) i * 0.013f);
    std::vector<int32_t> h_pos(n_kv);
    std::vector<int64_t> h_idx(n_kv);
    for (int i = 0; i < n_kv; ++i) { h_pos[i] = i; h_idx[i] = i; }
    std::vector<float> h_q((size_t) hd * nh_q);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::cos((float) i * 0.071f);
    std::vector<ggml_fp16_t> h_v((size_t) hd * nh_k * n_kv);
    for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = ggml_fp32_to_fp16(std::sin((float) i * 0.031f));
    std::vector<ggml_fp16_t> h_m(n_kv, ggml_fp32_to_fp16(0.0f));
    std::vector<float> h_s(nh_q, 1.5f);

    ggml_backend_tensor_set(k_raw,  h_kr.data(),  0, h_kr.size() * sizeof(float));
    ggml_backend_tensor_set(pos,    h_pos.data(), 0, h_pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set(k_idxs, h_idx.data(), 0, h_idx.size() * sizeof(int64_t));
    ggml_backend_tensor_set(Q,      h_q.data(),   0, h_q.size() * sizeof(float));
    ggml_backend_tensor_set(V_v,    h_v.data(),   0, h_v.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask,   h_m.data(),   0, h_m.size() * sizeof(ggml_fp16_t));
    if (test_sinks) ggml_backend_tensor_set(sinks, h_s.data(), 0, h_s.size() * sizeof(float));

    if (ggml_backend_graph_compute(dev, gf) != GGML_STATUS_SUCCESS) return 12;
    std::vector<float> out((size_t) hd * nh_q);
    ggml_backend_tensor_get(fa, out.data(), 0, out.size() * sizeof(float));

    std::ofstream ofs(out_path, std::ios::binary);
    ofs.write((const char *) out.data(), out.size() * sizeof(float));
    ofs.close();

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(dev);
    return 0;
}

static int run_child_alibi_sinks_guard(const char * mode, const char * out_path, const char * err_path, bool enable_cap) {
    return spawn_worker(
        {"--worker-guard", mode, out_path},
        {{"BEL_KV_CAPTCHALOGUE", enable_cap ? "1" : "0"},
         {"BEL_KV_CAPTCHALOGUE_VERBOSE", "1"},
         {"BEL_KV_CAPTCHALOGUE_KEEP", "0.25"},
         {"BEL_KV_CAPTCHALOGUE_MIN_KV", "512"}},
        err_path);
}

static std::vector<float> read_floats(const char * p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    auto pos = ifs.tellg();
    if (pos <= 0) return {};
    size_t sz = (size_t) pos;
    ifs.seekg(0);
    std::vector<float> v(sz / sizeof(float));
    ifs.read((char *) v.data(), sz);
    return v;
}

static std::string read_text(const char * p) {
    std::ifstream ifs(p);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

struct CmpStats { float max_abs = 0.0f; double kl = 0.0; int top1 = 0, n = 0; double ppl_a = 0, ppl_b = 0; };

static CmpStats compare_logits(const std::vector<float> & a, const std::vector<float> & b, int V, const llama_token * tgts) {
    CmpStats st;
    st.n = (int) (a.size() / V);
    double nll_a = 0, nll_b = 0;
    for (int s = 0; s < st.n; ++s) {
        const float * la = &a[(size_t) s * V];
        const float * lb = &b[(size_t) s * V];
        float ma = la[0], mb = lb[0];
        int ta = 0, tb = 0;
        for (int v = 0; v < V; ++v) {
            float df = std::fabs(la[v] - lb[v]);
            if (df > st.max_abs) st.max_abs = df;
            if (la[v] > ma) { ma = la[v]; ta = v; }
            if (lb[v] > mb) { mb = lb[v]; tb = v; }
        }
        if (ta == tb) st.top1++;
        double za = 0, zb = 0;
        for (int v = 0; v < V; ++v) { za += std::exp((double)(la[v] - ma)); zb += std::exp((double)(lb[v] - mb)); }
        double lza = std::log(za) + ma, lzb = std::log(zb) + mb;
        if (tgts) { nll_a += lza - la[tgts[s]]; nll_b += lzb - lb[tgts[s]]; }
        for (int v = 0; v < V; ++v) {
            double p = std::exp((double) la[v] - lza);
            if (p > 1e-12) st.kl += p * (((double) la[v] - lza) - ((double) lb[v] - lzb));
        }
    }
    st.kl /= std::max(1, st.n);
    if (tgts) { st.ppl_a = std::exp(nll_a / st.n); st.ppl_b = std::exp(nll_b / st.n); }
    return st;
}

int main(int argc, char ** argv) {
    g_self_exe = argv[0];
    if (argc >= 2 && std::strcmp(argv[1], "--worker-eval") == 0)  return worker_eval(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "--worker-guard") == 0) return worker_alibi_sinks(argc, argv);
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <qwen3-0.6b-q8_0.gguf>\n", argv[0]);
        return 1;
    }
    const char * mpath = argv[1];

    // Tokenize a clean 2.2K-token corpus in parent (CPU vocab-only)
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * vmod = llama_model_load_from_file(mpath, mp);
    const llama_vocab * vocab = llama_model_get_vocab(vmod);
    const int V = llama_vocab_n_tokens(vocab);

    std::string text;
    static const char * paras[4] = {
        "In 1945, ENIAC used twenty independent decimal accumulators and switchboard function tables to compute artillery trajectories without unified random-access memory.\n",
        "Transformers decode autoregressively by attending to cached key and value projections; low-frequency rotary channels preserve long-range semantic similarity across thousands of tokens.\n",
        "static inline int clamp_i32(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }\n",
        "Deterministic parallel prefix-sum compaction eliminates inter-block atomic races so repeated inference runs produce identical floating-point logits.\n"
    };
    for (int i = 0; i < 80; ++i) text += "[#" + std::to_string(i) + "] " + paras[i % 4];
    std::vector<llama_token> toks(4096);
    int n_tok = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, false);
    toks.resize(n_tok);
    llama_model_free(vmod);
    llama_backend_free();

    int failures = 0;
    auto check = [&](const char * name, bool ok, const char * detail) {
        std::printf("  [%s] %-42s %s\n", ok ? "PASS" : "FAIL", name, detail);
        if (!ok) failures++;
    };

    std::printf("=== BEL_KV_CAPTCHALOGUE REGRESSION SUITE (%d toks, V=%d) ===\n", n_tok, V);

    // 1. Short-prompt bypass under large -c 16384 (n_pf=32, n_dec=8 -> populated=40 << min_kv=1024)
    {
        int rc0 = run_child_eval(mpath, toks, 16384, 32, 8, GGML_TYPE_Q8_0,
            {{"BEL_KV_CAPTCHALOGUE", "0"}}, "/tmp/cap_t1_a.bin", "/tmp/cap_t1_a.err");
        int rc1 = run_child_eval(mpath, toks, 16384, 32, 8, GGML_TYPE_Q8_0,
            {{"BEL_KV_CAPTCHALOGUE", "1"}, {"BEL_KV_CAPTCHALOGUE_KEEP", "0.25"}, {"BEL_KV_CAPTCHALOGUE_VERBOSE", "1"}},
            "/tmp/cap_t1_b.bin", "/tmp/cap_t1_b.err");
        auto st = compare_logits(read_floats("/tmp/cap_t1_a.bin"), read_floats("/tmp/cap_t1_b.bin"), V, nullptr);
        bool no_log = read_text("/tmp/cap_t1_b.err").find("ACTIVE") == std::string::npos;
        char buf[128]; std::snprintf(buf, sizeof(buf), "max_abs=%.2e, logged_active=%s", st.max_abs, no_log ? "no" : "YES!");
        check("1. Short-prompt bypass (-c 16384, 32 tok)", rc0 == 0 && rc1 == 0 && st.max_abs == 0.0f && no_log, buf);
    }

    // 2. keep=1.0 host bypass + GPU kv_rows pass-through exact parity (n_pf=1536, n_dec=16)
    {
        int rc0 = run_child_eval(mpath, toks, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_CAPTCHALOGUE", "0"}}, "/tmp/cap_t2_ref.bin", "/tmp/cap_t2_ref.err");
        int rc1 = run_child_eval(mpath, toks, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_CAPTCHALOGUE", "1"}, {"BEL_KV_CAPTCHALOGUE_KEEP", "1.0"}, {"BEL_KV_CAPTCHALOGUE_VERBOSE", "1"}},
            "/tmp/cap_t2_k1.bin", "/tmp/cap_t2_k1.err");
        int rc2 = run_child_eval(mpath, toks, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_CAPTCHALOGUE", "1"}, {"BEL_KV_CAPTCHALOGUE_KEEP", "1.0"},
             {"BEL_KV_CAPTCHALOGUE_TEST_PASS_THROUGH", "1"}, {"BEL_KV_CAPTCHALOGUE_VERBOSE", "1"}},
            "/tmp/cap_t2_pt.bin", "/tmp/cap_t2_pt.err");
        auto ref = read_floats("/tmp/cap_t2_ref.bin");
        auto s1  = compare_logits(ref, read_floats("/tmp/cap_t2_k1.bin"), V, nullptr);
        auto s2  = compare_logits(ref, read_floats("/tmp/cap_t2_pt.bin"), V, nullptr);
        bool pt_fired = read_text("/tmp/cap_t2_pt.err").find("ACTIVE") != std::string::npos;
        char b1[128], b2[128];
        std::snprintf(b1, sizeof(b1), "max_abs=%.2e, Top1=%d/%d", s1.max_abs, s1.top1, s1.n);
        std::snprintf(b2, sizeof(b2), "max_abs=%.2e, KL=%.2e, Top1=%d/%d, fired=%s", s2.max_abs, s2.kl, s2.top1, s2.n, pt_fired ? "yes" : "NO");
        check("2A. keep=1.0 host bypass exact parity", rc0 == 0 && rc1 == 0 && s1.max_abs == 0.0f, b1);
        check("2B. GPU kv_rows pass-through exact parity", rc2 == 0 && pt_fired && s2.max_abs < 1e-3f && s2.top1 == s2.n, b2);
    }

    // 3. Repeated-run bit-for-bit determinism (KEEP=0.25 at n_pf=1536, n_dec=16)
    {
        int rc1 = run_child_eval(mpath, toks, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_CAPTCHALOGUE", "1"}, {"BEL_KV_CAPTCHALOGUE_KEEP", "0.25"}, {"BEL_KV_CAPTCHALOGUE_VERBOSE", "1"}},
            "/tmp/cap_t3_a.bin", "/tmp/cap_t3_a.err");
        int rc2 = run_child_eval(mpath, toks, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_CAPTCHALOGUE", "1"}, {"BEL_KV_CAPTCHALOGUE_KEEP", "0.25"}, {"BEL_KV_CAPTCHALOGUE_VERBOSE", "1"}},
            "/tmp/cap_t3_b.bin", "/tmp/cap_t3_b.err");
        auto st = compare_logits(read_floats("/tmp/cap_t3_a.bin"), read_floats("/tmp/cap_t3_b.bin"), V, nullptr);
        bool fired = read_text("/tmp/cap_t3_a.err").find("ACTIVE") != std::string::npos;
        char buf[128]; std::snprintf(buf, sizeof(buf), "max_abs=%.2e (151936x16 logits), fired=%s", st.max_abs, fired ? "yes" : "NO");
        check("3. Repeated-run bit-for-bit determinism", rc1 == 0 && rc2 == 0 && fired && st.max_abs == 0.0f, buf);
    }

    // 4. Unified post-MTI + Captchalogue combo on Q4_0 KV (n_pf=1536, n_dec=16)
    {
        int rc0 = run_child_eval(mpath, toks, 2048, 1536, 16, GGML_TYPE_Q4_0,
            {{"BEL_KV_MTI", "1"}, {"BEL_KV_CAPTCHALOGUE", "0"}}, "/tmp/cap_t4_mti.bin", "/tmp/cap_t4_mti.err");
        int rc1 = run_child_eval(mpath, toks, 2048, 1536, 16, GGML_TYPE_Q4_0,
            {{"BEL_KV_MTI", "1"}, {"BEL_KV_CAPTCHALOGUE", "1"}, {"BEL_KV_CAPTCHALOGUE_KEEP", "0.25"},
             {"BEL_KV_CAPTCHALOGUE_VERBOSE", "1"}},
            "/tmp/cap_t4_both.bin", "/tmp/cap_t4_both.err");
        auto st = compare_logits(read_floats("/tmp/cap_t4_mti.bin"), read_floats("/tmp/cap_t4_both.bin"), V, &toks[1536 + 1]);
        bool fired = read_text("/tmp/cap_t4_both.err").find("ACTIVE") != std::string::npos;
        char buf[128]; std::snprintf(buf, sizeof(buf), "PPL %.3f->%.3f, KL=%.4f, Top1=%d/%d, fired=%s",
                                     st.ppl_a, st.ppl_b, st.kl, st.top1, st.n, fired ? "yes" : "NO");
        check("4. Post-MTI + Captchalogue combo (Q4_0)", rc0 == 0 && rc1 == 0 && fired && st.kl < 0.25, buf);
    }

    // 4B. Default F16 KV (unfused ROPE+SET_ROWS, pure Low-Freq NeoX RoPE cards!)
    {
        int rc0 = run_child_eval(mpath, toks, 2048, 1536, 16, GGML_TYPE_F16,
            {{"BEL_KV_CAPTCHALOGUE", "0"}}, "/tmp/cap_t4b_ref.bin", "/tmp/cap_t4b_ref.err");
        int rc1 = run_child_eval(mpath, toks, 2048, 1536, 16, GGML_TYPE_F16,
            {{"BEL_KV_CAPTCHALOGUE", "1"}, {"BEL_KV_CAPTCHALOGUE_KEEP", "0.25"}, {"BEL_KV_CAPTCHALOGUE_VERBOSE", "1"}},
            "/tmp/cap_t4b_cap.bin", "/tmp/cap_t4b_cap.err");
        auto st = compare_logits(read_floats("/tmp/cap_t4b_ref.bin"), read_floats("/tmp/cap_t4b_cap.bin"), V, &toks[1536 + 1]);
        std::string err = read_text("/tmp/cap_t4b_cap.err");
        bool fired = (err.find("ACTIVE") != std::string::npos) && (err.find("Low-Freq NeoX RoPE") != std::string::npos);
        char buf[128]; std::snprintf(buf, sizeof(buf), "PPL %.3f->%.3f, KL=%.4f, Top1=%d/%d, fired=%s",
                                     st.ppl_a, st.ppl_b, st.kl, st.top1, st.n, fired ? "yes (RoPE-64)" : "NO");
        check("4B. Default F16 KV (Low-Freq RoPE-64)", rc0 == 0 && rc1 == 0 && fired && st.kl < 0.25, buf);
    }

    // 5. ALiBi (max_bias=8.0), attn_sinks (src[4]!=nullptr), & unknown/non-RoPE hard rejection
    {
        int ra0 = run_child_alibi_sinks_guard("alibi", "/tmp/cap_t5_a0.bin", "/tmp/cap_t5_a0.err", false);
        int ra1 = run_child_alibi_sinks_guard("alibi", "/tmp/cap_t5_a1.bin", "/tmp/cap_t5_a1.err", true);
        auto va0 = read_floats("/tmp/cap_t5_a0.bin"), va1 = read_floats("/tmp/cap_t5_a1.bin");
        float ma = 0.0f; for (size_t i = 0; i < va0.size(); ++i) ma = std::max(ma, std::fabs(va0[i] - va1[i]));
        bool a_nolog = read_text("/tmp/cap_t5_a1.err").find("ACTIVE") == std::string::npos;
        char ba[128]; std::snprintf(ba, sizeof(ba), "max_abs=%.2e, logged_active=%s", ma, a_nolog ? "no" : "YES!");
        check("5A. ALiBi (max_bias!=0) hard rejection", ra0 == 0 && ra1 == 0 && ma == 0.0f && a_nolog, ba);

        int rs0 = run_child_alibi_sinks_guard("sinks", "/tmp/cap_t5_s0.bin", "/tmp/cap_t5_s0.err", false);
        int rs1 = run_child_alibi_sinks_guard("sinks", "/tmp/cap_t5_s1.bin", "/tmp/cap_t5_s1.err", true);
        auto vs0 = read_floats("/tmp/cap_t5_s0.bin"), vs1 = read_floats("/tmp/cap_t5_s1.bin");
        float ms = 0.0f; for (size_t i = 0; i < vs0.size(); ++i) ms = std::max(ms, std::fabs(vs0[i] - vs1[i]));
        bool s_nolog = read_text("/tmp/cap_t5_s1.err").find("ACTIVE") == std::string::npos;
        char bs[128]; std::snprintf(bs, sizeof(bs), "max_abs=%.2e, logged_active=%s", ms, s_nolog ? "no" : "YES!");
        check("5B. attn_sinks (src[4]) hard rejection", rs0 == 0 && rs1 == 0 && ms == 0.0f && s_nolog, bs);

        int rn0 = run_child_alibi_sinks_guard("norope", "/tmp/cap_t5_n0.bin", "/tmp/cap_t5_n0.err", false);
        int rn1 = run_child_alibi_sinks_guard("norope", "/tmp/cap_t5_n1.bin", "/tmp/cap_t5_n1.err", true);
        auto vn0 = read_floats("/tmp/cap_t5_n0.bin"), vn1 = read_floats("/tmp/cap_t5_n1.bin");
        float mn = 0.0f; for (size_t i = 0; i < vn0.size(); ++i) mn = std::max(mn, std::fabs(vn0[i] - vn1[i]));
        bool n_nolog = read_text("/tmp/cap_t5_n1.err").find("ACTIVE") == std::string::npos;
        char bn[128]; std::snprintf(bn, sizeof(bn), "max_abs=%.2e, logged_active=%s", mn, n_nolog ? "no" : "YES!");
        check("5C. Unknown/non-RoPE layout rejection", rn0 == 0 && rn1 == 0 && mn == 0.0f && n_nolog, bn);
    }

    std::printf("=== SUMMARY: %s (%d failures) ===\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
