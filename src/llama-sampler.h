#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;

    // Wave 9 #2 TADC "Abstraction" per-chain semantic/distribution loop guard (opt-in: BEL_TADC_ABSTRACTION_GUARD=1)
    // Strictly per-chain (zero process globals): tracks last 8 top-16 logit fingerprints (<0.3 us/tok).
    struct tadc_fp {
        int         n = 0;
        llama_token ids[16]  = {};
        float       vals[16] = {};
    };
    tadc_fp  tadc_ring[8] = {};
    uint32_t tadc_head    = 0;
    uint32_t tadc_count   = 0;
    uint32_t tadc_streak  = 0;
    uint32_t tadc_breaks  = 0;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
