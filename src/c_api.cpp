#include "engine.hpp"

using namespace qwen36;

extern "C" {

void* qwen36_create(const char* model_dir, const char* shader_path, const char* dflash_dir, uint32_t max_ctx) {
    auto* eng = new Qwen36Engine();
    if (!eng->init(model_dir ? model_dir : "", shader_path ? shader_path : "",
                   dflash_dir ? dflash_dir : "", max_ctx)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void qwen36_destroy(void* handle) {
    if (handle) delete static_cast<Qwen36Engine*>(handle);
}

int32_t qwen36_slot_prefill(
    void* handle, int32_t slot, const int32_t* toks, uint32_t n_toks,
    float temperature, int32_t top_k, float top_p, uint64_t seed,
    uint32_t* cached_out, double* pf_ms_out, int32_t* first_tok_out
) {
    if (!handle) return -1;
    return static_cast<Qwen36Engine*>(handle)->slot_prefill(
        (uint32_t)slot, toks, n_toks, temperature, top_k, top_p, seed,
        cached_out, pf_ms_out, first_tok_out);
}

void qwen36_slot_save_prefix(void* handle, int32_t slot) {
    if (handle) static_cast<Qwen36Engine*>(handle)->slot_save_prefix((uint32_t)slot);
}

void qwen36_slot_release(void* handle, int32_t slot) {
    if (handle) static_cast<Qwen36Engine*>(handle)->slot_release((uint32_t)slot);
}

int32_t qwen36_step_c1(void* handle, int32_t slot, int32_t rem_tokens, int32_t* out_toks, int32_t* out_cnt) {
    if (!handle) return -1;
    return static_cast<Qwen36Engine*>(handle)->step_c1((uint32_t)slot, rem_tokens, out_toks, out_cnt);
}

int32_t qwen36_step_batch(void* handle, const int32_t* slots, int32_t n_slots, int32_t* out_toks, int32_t* out_cnts) {
    if (!handle) return -1;
    return static_cast<Qwen36Engine*>(handle)->step_batch(slots, n_slots, out_toks, out_cnts);
}

void qwen36_get_spec_stats(void* handle, uint64_t* cycles, uint64_t* proposed, uint64_t* accepted, uint64_t* emitted) {
    if (!handle) return;
    auto& st = static_cast<Qwen36Engine*>(handle)->spec_stats_;
    if (cycles)   *cycles   = st.cycles;
    if (proposed) *proposed = st.proposed;
    if (accepted) *accepted = st.accepted;
    if (emitted)  *emitted  = st.emitted;
}

} // extern "C"
