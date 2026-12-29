#include "arg.h"
#include "common.h"
#include "speculative.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static llama_tokens run_draft(
        common_speculative * spec,
        llama_seq_id seq_id,
        const llama_tokens & prompt,
        llama_token id_last,
        int32_t n_max_override = -1) {
    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec, seq_id);
    dp.drafting = true;
    dp.n_max    = n_max_override;
    dp.pos0     = (llama_pos) prompt.size();
    dp.id_last  = id_last;
    dp.prompt   = &prompt;
    dp.result   = &result;
    common_speculative_draft(spec);
    assert(!dp.drafting);
    return result;
}

static void test_cli_and_defaults() {
    assert(common_speculative_type_from_name("sam") == COMMON_SPECULATIVE_TYPE_SAM);
    assert(common_speculative_type_to_str(COMMON_SPECULATIVE_TYPE_SAM) == "sam");
    assert(std::string(common_speculative_all_types_str()).find("sam") != std::string::npos);

    const auto parsed_types = common_speculative_types_from_names({"sam"});
    assert(parsed_types.size() == 1 && parsed_types[0] == COMMON_SPECULATIVE_TYPE_SAM);

    common_params params_default;
    assert(params_default.speculative.need_n_rs_seq() == 0u);
    assert(common_speculative_n_max(&params_default.speculative) == 0);
    assert(common_speculative_init(params_default.speculative, 1) == nullptr);

    std::vector<std::string> argv = {"binary_name", "-m", "model.gguf", "--spec-type", "sam"};
    std::vector<char *> argv_c;
    argv_c.reserve(argv.size());
    for (auto & s : argv) {
        argv_c.push_back(s.data());
    }

    common_params params;
    assert(common_params_parse((int) argv_c.size(), argv_c.data(), params, LLAMA_EXAMPLE_CLI));
    assert(std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_SAM) !=
           params.speculative.types.end());
    assert(params.speculative.need_n_rs_seq() == (uint32_t) params.speculative.sam.n_max);
    assert(common_speculative_n_max(&params.speculative) == params.speculative.sam.n_max);

    params.speculative.rs_seq_override = 12;
    assert(params.speculative.need_n_rs_seq() == 12u);

    common_params_speculative zero_spec;
    zero_spec.types = { COMMON_SPECULATIVE_TYPE_SAM };
    zero_spec.draft.n_max = 0;
    zero_spec.sam.n_max = 0;
    assert(common_speculative_n_max(&zero_spec) == 0);
    assert(zero_spec.need_n_rs_seq() == 0u);
}

static void test_adaptive_gating() {
    common_params_speculative spec_params;
    spec_params.types = { COMMON_SPECULATIVE_TYPE_SAM };
    common_speculative_ptr spec(common_speculative_init(spec_params, 1));
    assert(spec != nullptr);

    // match_len == 2 (< min_match 3) -> empty draft
    {
        const llama_tokens prompt = {1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 1};
        common_speculative_begin(spec.get(), 0, prompt);
        assert(run_draft(spec.get(), 0, prompt, 2).empty());
    }

    // match_len == 3 -> 2 tokens
    {
        const llama_tokens prompt = {1, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 18, 1, 2};
        common_speculative_begin(spec.get(), 0, prompt);
        assert(run_draft(spec.get(), 0, prompt, 3) == (llama_tokens{10, 11}));
    }

    // match_len == 4 -> 3 tokens
    {
        const llama_tokens prompt = {1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 1, 2, 3};
        common_speculative_begin(spec.get(), 0, prompt);
        assert(run_draft(spec.get(), 0, prompt, 4) == (llama_tokens{10, 11, 12}));
    }

    // match_len == 5 -> 4 tokens
    {
        const llama_tokens prompt = {1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4};
        common_speculative_begin(spec.get(), 0, prompt);
        assert(run_draft(spec.get(), 0, prompt, 5) == (llama_tokens{10, 11, 12, 13}));
    }

    // match_len >= 6 -> n_max (8) tokens, and dp.n_max caps it
    {
        const llama_tokens prompt = {1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 1, 2, 3, 4, 5};
        common_speculative_begin(spec.get(), 0, prompt);
        assert(run_draft(spec.get(), 0, prompt, 6) == (llama_tokens{10, 11, 12, 13, 14, 15, 16, 17}));
        assert(run_draft(spec.get(), 0, prompt, 6, 3) == (llama_tokens{10, 11, 12}));
    }

    // min_match == 1 still emits a single token on a length-1 match
    {
        common_params_speculative min1_params;
        min1_params.types = { COMMON_SPECULATIVE_TYPE_SAM };
        min1_params.sam.min_match = 1;
        common_speculative_ptr min1_spec(common_speculative_init(min1_params, 1));
        const llama_tokens prompt = {42, 99, 100};
        common_speculative_begin(min1_spec.get(), 0, prompt);
        assert(run_draft(min1_spec.get(), 0, prompt, 42) == (llama_tokens{99}));
    }
}

static void test_pure_repetition() {
    common_params_speculative spec_params;
    spec_params.types = { COMMON_SPECULATIVE_TYPE_SAM };
    common_speculative_ptr spec(common_speculative_init(spec_params, 1));
    assert(spec != nullptr);

    const llama_tokens prompt = {7, 7, 7, 7, 7, 7};
    common_speculative_begin(spec.get(), 0, prompt);
    assert(run_draft(spec.get(), 0, prompt, 7) == (llama_tokens{7}));
}

static void test_rollback_reset_and_isolation() {
    common_params_speculative spec_params;
    spec_params.types = { COMMON_SPECULATIVE_TYPE_SAM };
    common_speculative_ptr spec(common_speculative_init(spec_params, 2));
    assert(spec != nullptr);

    llama_tokens prompt = {1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 1, 2, 3, 4, 5};
    common_speculative_begin(spec.get(), 0, prompt);
    assert(run_draft(spec.get(), 0, prompt, 6) == (llama_tokens{10, 11, 12, 13, 1, 2, 3, 4}));

    // sequence 1 must not inherit sequence 0 history
    const llama_tokens prompt_other = {21, 22, 23, 24, 25};
    common_speculative_begin(spec.get(), 1, prompt_other);
    assert(run_draft(spec.get(), 1, prompt_other, 6).empty());

    // middle-token edit with unchanged size/front/back must trigger rebuild
    llama_tokens edited = prompt;
    edited[4] = 99;
    assert(run_draft(spec.get(), 0, edited, 6).empty());

    // rollback / truncation rebuilds cleanly from shorter prompt
    const llama_tokens shrunk = {30, 31, 32, 33, 40, 41, 42, 30, 31, 32};
    assert(run_draft(spec.get(), 0, shrunk, 33) == (llama_tokens{40, 41, 42}));

    // empty prompt resets cleanly
    assert(run_draft(spec.get(), 0, llama_tokens{}, 33).empty());

    // negative tokens are never proposed and do not corrupt later valid suffixes
    assert(run_draft(spec.get(), 0, shrunk, -1).empty());
    const llama_tokens with_neg_cont = {1, 2, 3, 4, -1, 10, 11, 12, 1, 2, 3};
    common_speculative_begin(spec.get(), 0, with_neg_cont);
    assert(run_draft(spec.get(), 0, with_neg_cont, 4).empty());

    const llama_tokens after_neg = {1, 2, 3, 4, 5, 6, 7, 8, -1, 10, 11, 12, 13, 14, 15, 16, 10, 11, 12, 13, 14, 15};
    common_speculative_begin(spec.get(), 0, after_neg);
    assert(run_draft(spec.get(), 0, after_neg, 16) == (llama_tokens{10, 11, 12, 13, 14, 15}));
}

static void test_bounded_compaction() {
    common_params_speculative spec_params;
    spec_params.types = { COMMON_SPECULATIVE_TYPE_SAM };
    spec_params.sam.max_tokens = 32;
    common_speculative_ptr spec(common_speculative_init(spec_params, 1));
    assert(spec != nullptr);

    llama_tokens prompt;
    for (int i = 0; i < 120; ++i) {
        prompt.push_back(1000 + i);
    }
    common_speculative_begin(spec.get(), 0, prompt);

    for (int i = 0; i < 60; ++i) {
        prompt.push_back(2000 + i);
    }
    const llama_tokens pattern = {300, 301, 302, 303, 304, 305, 306, 307, 308, 309};
    prompt.insert(prompt.end(), pattern.begin(), pattern.end());
    prompt.insert(prompt.end(), pattern.begin(), pattern.begin() + 5);

    assert(run_draft(spec.get(), 0, prompt, 305) == (llama_tokens{306, 307, 308, 309, 300, 301, 302, 303}));

    // shrinking below compacted base_offset resets cleanly
    const llama_tokens reset_prompt = {50, 51, 52, 53, 60, 61, 62, 50, 51, 52};
    assert(run_draft(spec.get(), 0, reset_prompt, 53) == (llama_tokens{60, 61, 62}));
}

int main() {
    test_cli_and_defaults();
    test_adaptive_gating();
    test_pure_repetition();
    test_rollback_reset_and_isolation();
    test_bounded_compaction();
    printf("test-spec-sam: all tests passed\n");
    return 0;
}
