// Regression test suite for BEL_KV_SIMHASH (low-frequency RoPE SimHash KV screener).
// Covers:
//   1. Short-prompt bypass under large -c 16384 (populated << min_kv=1024)
//   2. keep=1.0 host bypass exact parity and GPU kv_rows pass-through parity
//   3. Repeated-run bit-for-bit determinism (BEL_KV_SIMHASH_DET=1, KEEP=0.25)
//   4. F16 KV unfused ROPE+SET_ROWS path (Low-Freq NeoX RoPE cards)
//   5. ALiBi (max_bias != 0), attn_sinks (src[4] != nullptr), and non-RoPE rejection

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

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
        for (const auto & kv : envs) {
            setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }
        if (out_stderr_path) {
            FILE * f = std::freopen(out_stderr_path, "w", stderr);
            (void) f;
        }
        std::vector<char *> cargv;
        cargv.push_back(const_cast<char *>(g_self_exe));
        for (const auto & a : args) {
            cargv.push_back(const_cast<char *>(a.c_str()));
        }
        cargv.push_back(nullptr);
        execv(g_self_exe, cargv.data());
        _exit(127);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static std::string build_corpus() {
    static const char * paras[4] = {
        "In 1945, ENIAC used twenty independent decimal accumulators and switchboard function tables to compute artillery trajectories without unified random-access memory.\n",
        "Transformers decode autoregressively by attending to cached key and value projections; low-frequency rotary channels preserve long-range semantic similarity across thousands of tokens.\n",
        "static inline int clamp_i32(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }\n",
        "Deterministic parallel prefix-sum compaction eliminates inter-block atomic races so repeated inference runs produce identical floating-point logits.\n"
    };
    std::string text;
    for (int i = 0; i < 80; ++i) {
        text += "[#" + std::to_string(i) + "] " + paras[i % 4];
    }
    return text;
}

static int worker_eval(int argc, char ** argv) {
    // --worker-eval <model> <n_ctx> <n_pf> <n_dec> <kv_type> <out_logits>
    if (argc < 8) return 1;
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

    const std::string text = build_corpus();
    std::vector<llama_token> toks(4096);
    const int n_tok = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, false);
    if (n_tok < n_pf + n_dec + 1) return 6;
    toks.resize(n_tok);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = kv_type;
    cp.type_v = kv_type;
    llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) return 3;

    llama_batch b = llama_batch_init(512, 0, 1);
    for (int pos = 0; pos < n_pf; pos += 512) {
        const int ch = std::min(512, n_pf - pos);
        b.n_tokens = ch;
        for (int i = 0; i < ch; ++i) {
            b.token[i] = toks[pos + i];
            b.pos[i] = pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = false;
        }
        if (llama_decode(lctx, b) != 0) return 4;
    }

    std::ofstream ofs(out_logits_path, std::ios::binary);
    for (int s = 0; s < n_dec; ++s) {
        b.n_tokens = 1;
        b.token[0] = toks[n_pf + s];
        b.pos[0] = n_pf + s;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = true;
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
        int n_ctx, int n_pf, int n_dec,
        ggml_type kv_type,
        const std::vector<std::pair<std::string, std::string>> & envs,
        const std::string & out_logits_path,
        const std::string & out_stderr_path) {
    return spawn_worker(
        {"--worker-eval", mpath, std::to_string(n_ctx), std::to_string(n_pf), std::to_string(n_dec),
         kv_type == GGML_TYPE_Q4_0 ? "q4_0" : (kv_type == GGML_TYPE_F16 ? "f16" : "q8_0"), out_logits_path},
        envs, out_stderr_path.c_str());
}

static int worker_guard(int argc, char ** argv) {
    if (argc < 4) return 1;
    const bool test_sinks  = (std::strcmp(argv[2], "sinks") == 0);
    const bool test_norope = (std::strcmp(argv[2], "norope") == 0);
    const char * out_path  = argv[3];

    ggml_backend_load_all();
    ggml_backend_t dev = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!dev) return 10;

    const int hd = 128, nh_q = 8, nh_k = 4, n_kv = 1024;
    const size_t ctx_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    std::vector<uint8_t> mem(ctx_sz);
    ggml_init_params ip = { ctx_sz, mem.data(), true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * k_raw   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, nh_k, n_kv);
    ggml_tensor * pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
    ggml_tensor * k_src   = test_norope
        ? k_raw
        : ggml_rope_ext(ctx, k_raw, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, n_kv, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * k_flat  = ggml_reshape_2d(ctx, k_src, hd * nh_k, n_kv);
    ggml_tensor * k_idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_set_name(k_idxs, "k_idxs");
    ggml_tensor * k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hd * nh_k, n_kv);
    ggml_set_name(k_cache, "cache_k_l0");
    ggml_tensor * k_wr    = ggml_set_rows(ctx, k_cache, k_flat, k_idxs);

    ggml_tensor * Q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, 1, nh_q, 1);
    ggml_tensor * K_v   = ggml_view_4d(ctx, k_cache, hd, n_kv, nh_k, 1,
                                       (size_t) hd * nh_k * sizeof(ggml_fp16_t),
                                       (size_t) hd * sizeof(ggml_fp16_t),
                                       (size_t) hd * nh_k * n_kv * sizeof(ggml_fp16_t), 0);
    ggml_tensor * V_v   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, n_kv, nh_k, 1);
    ggml_tensor * mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
    ggml_tensor * sinks = test_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh_q) : nullptr;

    const float scale    = 1.0f / std::sqrt((float) hd);
    const float max_bias = (test_sinks || test_norope) ? 0.0f : 8.0f;
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, Q, K_v, V_v, mask, scale, max_bias, 0.0f);
    if (test_sinks) {
        ggml_flash_attn_ext_set_sinks(fa, sinks);
    }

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
    if (test_sinks) {
        ggml_backend_tensor_set(sinks, h_s.data(), 0, h_s.size() * sizeof(float));
    }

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

static int run_child_guard(const char * mode, const std::string & out_path, const std::string & err_path, bool enable) {
    return spawn_worker(
        {"--worker-guard", mode, out_path},
        {{"BEL_KV_SIMHASH", enable ? "1" : "0"},
         {"BEL_KV_SIMHASH_VERBOSE", "1"},
         {"BEL_KV_SIMHASH_KEEP", "0.25"},
         {"BEL_KV_SIMHASH_MIN_KV", "512"}},
        err_path.c_str());
}

static std::vector<float> read_floats(const std::string & p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const auto pos = ifs.tellg();
    if (pos <= 0) return {};
    const size_t sz = (size_t) pos;
    ifs.seekg(0);
    std::vector<float> v(sz / sizeof(float));
    ifs.read((char *) v.data(), sz);
    return v;
}

static std::string read_text(const std::string & p) {
    std::ifstream ifs(p);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

struct CmpStats {
    float  max_abs = 0.0f;
    double kl      = 0.0;
    int    top1    = 0;
    int    n       = 0;
    double ppl_a   = 0.0;
    double ppl_b   = 0.0;
};

static CmpStats compare_logits(const std::vector<float> & a, const std::vector<float> & b, int V, const llama_token * tgts) {
    CmpStats st;
    if (a.size() != b.size() || V <= 0) return st;
    st.n = (int) (a.size() / V);
    double nll_a = 0.0, nll_b = 0.0;
    for (int s = 0; s < st.n; ++s) {
        const float * la = &a[(size_t) s * V];
        const float * lb = &b[(size_t) s * V];
        float ma = la[0], mb = lb[0];
        int ta = 0, tb = 0;
        for (int v = 0; v < V; ++v) {
            const float df = std::fabs(la[v] - lb[v]);
            if (df > st.max_abs) st.max_abs = df;
            if (la[v] > ma) { ma = la[v]; ta = v; }
            if (lb[v] > mb) { mb = lb[v]; tb = v; }
        }
        if (ta == tb) st.top1++;
        double za = 0.0, zb = 0.0;
        for (int v = 0; v < V; ++v) {
            za += std::exp((double) (la[v] - ma));
            zb += std::exp((double) (lb[v] - mb));
        }
        const double lza = std::log(za) + ma;
        const double lzb = std::log(zb) + mb;
        if (tgts) {
            nll_a += lza - la[tgts[s]];
            nll_b += lzb - lb[tgts[s]];
        }
        for (int v = 0; v < V; ++v) {
            const double p = std::exp((double) la[v] - lza);
            if (p > 1e-12) st.kl += p * (((double) la[v] - lza) - ((double) lb[v] - lzb));
        }
    }
    st.kl /= std::max(1, st.n);
    if (tgts && st.n > 0) {
        st.ppl_a = std::exp(nll_a / st.n);
        st.ppl_b = std::exp(nll_b / st.n);
    }
    return st;
}

int main(int argc, char ** argv) {
    g_self_exe = argv[0];
    if (argc >= 2 && std::strcmp(argv[1], "--worker-eval") == 0)  return worker_eval(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "--worker-guard") == 0) return worker_guard(argc, argv);
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }
    const char * mpath = argv[1];

    char tmp_tmpl[] = "/tmp/kv_simhash_test_XXXXXX";
    char * tmp_dir = mkdtemp(tmp_tmpl);
    if (!tmp_dir) {
        std::fprintf(stderr, "Failed to create temporary directory\n");
        return 1;
    }
    const std::string dir(tmp_dir);
    std::vector<std::string> temp_files;
    auto tmp_path = [&](const char * name) {
        std::string p = dir + "/" + name;
        temp_files.push_back(p);
        return p;
    };

    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * vmod = llama_model_load_from_file(mpath, mp);
    if (!vmod) {
        rmdir(dir.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(vmod);
    const int V = llama_vocab_n_tokens(vocab);

    const std::string text = build_corpus();
    std::vector<llama_token> toks(4096);
    const int n_tok = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, false);
    if (n_tok <= 1536 + 16) {
        llama_model_free(vmod);
        llama_backend_free();
        rmdir(dir.c_str());
        return 1;
    }
    toks.resize(n_tok);
    llama_model_free(vmod);
    llama_backend_free();

    int failures = 0;
    auto check = [&](const char * name, bool ok, const char * detail) {
        std::printf("  [%s] %-42s %s\n", ok ? "PASS" : "FAIL", name, detail);
        if (!ok) failures++;
    };

    std::printf("=== BEL_KV_SIMHASH REGRESSION SUITE (%d toks, V=%d) ===\n", n_tok, V);

    // 1. Short-prompt bypass under large -c 16384 (populated=40 << min_kv=1024)
    {
        auto a_bin = tmp_path("t1_a.bin"), a_err = tmp_path("t1_a.err");
        auto b_bin = tmp_path("t1_b.bin"), b_err = tmp_path("t1_b.err");
        const int rc0 = run_child_eval(mpath, 16384, 32, 8, GGML_TYPE_Q8_0,
            {{"BEL_KV_SIMHASH", "0"}}, a_bin, a_err);
        const int rc1 = run_child_eval(mpath, 16384, 32, 8, GGML_TYPE_Q8_0,
            {{"BEL_KV_SIMHASH", "1"}, {"BEL_KV_SIMHASH_KEEP", "0.25"}, {"BEL_KV_SIMHASH_VERBOSE", "1"}},
            b_bin, b_err);
        const auto st = compare_logits(read_floats(a_bin), read_floats(b_bin), V, nullptr);
        const bool no_log = read_text(b_err).find("ACTIVE") == std::string::npos;
        char buf[128];
        std::snprintf(buf, sizeof(buf), "max_abs=%.2e, logged_active=%s", st.max_abs, no_log ? "no" : "YES");
        check("1. Short-prompt bypass (-c 16384, 32 tok)", rc0 == 0 && rc1 == 0 && st.n == 8 && st.max_abs == 0.0f && no_log, buf);
    }

    // 2. keep=1.0 host bypass and GPU kv_rows pass-through exact parity
    {
        auto r_bin = tmp_path("t2_ref.bin"), r_err = tmp_path("t2_ref.err");
        auto k_bin = tmp_path("t2_k1.bin"),  k_err = tmp_path("t2_k1.err");
        auto p_bin = tmp_path("t2_pt.bin"),  p_err = tmp_path("t2_pt.err");
        const int rc0 = run_child_eval(mpath, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_SIMHASH", "0"}}, r_bin, r_err);
        const int rc1 = run_child_eval(mpath, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_SIMHASH", "1"}, {"BEL_KV_SIMHASH_KEEP", "1.0"}, {"BEL_KV_SIMHASH_VERBOSE", "1"}},
            k_bin, k_err);
        const int rc2 = run_child_eval(mpath, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_SIMHASH", "1"}, {"BEL_KV_SIMHASH_KEEP", "1.0"},
             {"BEL_KV_SIMHASH_TEST_PASS_THROUGH", "1"}, {"BEL_KV_SIMHASH_VERBOSE", "1"}},
            p_bin, p_err);
        const auto ref = read_floats(r_bin);
        const auto s1  = compare_logits(ref, read_floats(k_bin), V, nullptr);
        const auto s2  = compare_logits(ref, read_floats(p_bin), V, nullptr);
        const bool pt_fired = read_text(p_err).find("ACTIVE") != std::string::npos;
        char b1[128], b2[128];
        std::snprintf(b1, sizeof(b1), "max_abs=%.2e, Top1=%d/%d", s1.max_abs, s1.top1, s1.n);
        std::snprintf(b2, sizeof(b2), "max_abs=%.2e, KL=%.2e, Top1=%d/%d, fired=%s", s2.max_abs, s2.kl, s2.top1, s2.n, pt_fired ? "yes" : "NO");
        check("2A. keep=1.0 host bypass exact parity", rc0 == 0 && rc1 == 0 && s1.n == 16 && s1.max_abs == 0.0f, b1);
        check("2B. GPU kv_rows pass-through exact parity", rc2 == 0 && pt_fired && s2.n == 16 && s2.max_abs < 1e-3f && s2.top1 == s2.n, b2);
    }

    // 3. Repeated-run bit-for-bit determinism
    {
        auto a_bin = tmp_path("t3_a.bin"), a_err = tmp_path("t3_a.err");
        auto b_bin = tmp_path("t3_b.bin"), b_err = tmp_path("t3_b.err");
        const int rc1 = run_child_eval(mpath, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_SIMHASH", "1"}, {"BEL_KV_SIMHASH_DET", "1"}, {"BEL_KV_SIMHASH_KEEP", "0.25"}, {"BEL_KV_SIMHASH_VERBOSE", "1"}},
            a_bin, a_err);
        const int rc2 = run_child_eval(mpath, 2048, 1536, 16, GGML_TYPE_Q8_0,
            {{"BEL_KV_SIMHASH", "1"}, {"BEL_KV_SIMHASH_DET", "1"}, {"BEL_KV_SIMHASH_KEEP", "0.25"}, {"BEL_KV_SIMHASH_VERBOSE", "1"}},
            b_bin, b_err);
        const auto st = compare_logits(read_floats(a_bin), read_floats(b_bin), V, nullptr);
        const bool fired = read_text(a_err).find("ACTIVE") != std::string::npos;
        char buf[128];
        std::snprintf(buf, sizeof(buf), "max_abs=%.2e (%dx16 logits), fired=%s", st.max_abs, V, fired ? "yes" : "NO");
        check("3. Repeated-run bit-for-bit determinism", rc1 == 0 && rc2 == 0 && fired && st.n == 16 && st.max_abs == 0.0f, buf);
    }

    // 4. Default F16 KV (unfused ROPE+SET_ROWS, low-frequency NeoX RoPE cards)
    {
        auto r_bin = tmp_path("t4_ref.bin"), r_err = tmp_path("t4_ref.err");
        auto c_bin = tmp_path("t4_sh.bin"),  c_err = tmp_path("t4_sh.err");
        const int rc0 = run_child_eval(mpath, 2048, 1536, 16, GGML_TYPE_F16,
            {{"BEL_KV_SIMHASH", "0"}}, r_bin, r_err);
        const int rc1 = run_child_eval(mpath, 2048, 1536, 16, GGML_TYPE_F16,
            {{"BEL_KV_SIMHASH", "1"}, {"BEL_KV_SIMHASH_KEEP", "0.25"}, {"BEL_KV_SIMHASH_VERBOSE", "1"}},
            c_bin, c_err);
        const auto st = compare_logits(read_floats(r_bin), read_floats(c_bin), V, &toks[1536 + 1]);
        const std::string err = read_text(c_err);
        const bool fired = (err.find("ACTIVE") != std::string::npos) && (err.find("Low-Freq NeoX RoPE") != std::string::npos);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "PPL %.3f->%.3f, KL=%.4f, Top1=%d/%d, fired=%s",
                      st.ppl_a, st.ppl_b, st.kl, st.top1, st.n, fired ? "yes" : "NO");
        check("4. Default F16 KV (Low-Freq NeoX RoPE)", rc0 == 0 && rc1 == 0 && fired && st.n == 16 && st.kl < 0.25, buf);
    }

    // 5. ALiBi (max_bias != 0), attn_sinks (src[4] != nullptr), and non-RoPE rejection
    {
        auto a0 = tmp_path("t5_a0.bin"), a0e = tmp_path("t5_a0.err");
        auto a1 = tmp_path("t5_a1.bin"), a1e = tmp_path("t5_a1.err");
        const int ra0 = run_child_guard("alibi", a0, a0e, false);
        const int ra1 = run_child_guard("alibi", a1, a1e, true);
        const auto va0 = read_floats(a0), va1 = read_floats(a1);
        float ma = 0.0f;
        const bool a_sz = !va0.empty() && va0.size() == va1.size();
        if (a_sz) { for (size_t i = 0; i < va0.size(); ++i) ma = std::max(ma, std::fabs(va0[i] - va1[i])); }
        const bool a_nolog = read_text(a1e).find("ACTIVE") == std::string::npos;
        char ba[128];
        std::snprintf(ba, sizeof(ba), "max_abs=%.2e, logged_active=%s", ma, a_nolog ? "no" : "YES");
        check("5A. ALiBi (max_bias!=0) hard rejection", ra0 == 0 && ra1 == 0 && a_sz && ma == 0.0f && a_nolog, ba);

        auto s0 = tmp_path("t5_s0.bin"), s0e = tmp_path("t5_s0.err");
        auto s1 = tmp_path("t5_s1.bin"), s1e = tmp_path("t5_s1.err");
        const int rs0 = run_child_guard("sinks", s0, s0e, false);
        const int rs1 = run_child_guard("sinks", s1, s1e, true);
        const auto vs0 = read_floats(s0), vs1 = read_floats(s1);
        float ms = 0.0f;
        const bool s_sz = !vs0.empty() && vs0.size() == vs1.size();
        if (s_sz) { for (size_t i = 0; i < vs0.size(); ++i) ms = std::max(ms, std::fabs(vs0[i] - vs1[i])); }
        const bool s_nolog = read_text(s1e).find("ACTIVE") == std::string::npos;
        char bs[128];
        std::snprintf(bs, sizeof(bs), "max_abs=%.2e, logged_active=%s", ms, s_nolog ? "no" : "YES");
        check("5B. attn_sinks (src[4]) hard rejection", rs0 == 0 && rs1 == 0 && s_sz && ms == 0.0f && s_nolog, bs);

        auto n0 = tmp_path("t5_n0.bin"), n0e = tmp_path("t5_n0.err");
        auto n1 = tmp_path("t5_n1.bin"), n1e = tmp_path("t5_n1.err");
        const int rn0 = run_child_guard("norope", n0, n0e, false);
        const int rn1 = run_child_guard("norope", n1, n1e, true);
        const auto vn0 = read_floats(n0), vn1 = read_floats(n1);
        float mn = 0.0f;
        const bool n_sz = !vn0.empty() && vn0.size() == vn1.size();
        if (n_sz) { for (size_t i = 0; i < vn0.size(); ++i) mn = std::max(mn, std::fabs(vn0[i] - vn1[i])); }
        const bool n_nolog = read_text(n1e).find("ACTIVE") == std::string::npos;
        char bn[128];
        std::snprintf(bn, sizeof(bn), "max_abs=%.2e, logged_active=%s", mn, n_nolog ? "no" : "YES");
        check("5C. Unknown/non-RoPE layout rejection", rn0 == 0 && rn1 == 0 && n_sz && mn == 0.0f && n_nolog, bn);
    }

    for (const auto & p : temp_files) {
        unlink(p.c_str());
    }
    rmdir(dir.c_str());

    std::printf("=== SUMMARY: %s (%d failures) ===\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
