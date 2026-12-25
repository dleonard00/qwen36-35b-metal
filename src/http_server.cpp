// ============================================================================
// qwen36-http — Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server
// for Qwen3.6-35B-A3B-MLX-Serve-4bit + DFlash2 Block-8 on Apple Silicon
//
// Zero Python on the hot decode path / Zero GIL / Zero ctypes / O(1) Native
// ByteLevel BPE Detokenizer / Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU
// Worker Thread / Up to 32 Concurrent Continuous-Batching Slots.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health,
// /stats) + Anthropic (/v1/messages NS+SSE) API compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"
#include "mm_sidecar_client.hpp"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace qwen36;

static constexpr int32_t TOK_EOS         = 248044;
static constexpr int32_t TOK_IM_END      = 248046;
static constexpr int32_t TOK_THINK_OPEN  = 248068;
static constexpr int32_t TOK_THINK_CLOSE = 248069;

static inline bool is_stop_id(int32_t t) {
    return t == TOK_EOS || t == TOK_IM_END;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool in_thinking = false;
    bool stream = false;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::string req_model;
    std::vector<std::string> stop_strings;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[qwen36-http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[qwen36-http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 40);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.rfind("{\"error\":", 0) == 0) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key, size_t start_pos = 0) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat, start_pos);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        res.ids.reserve(resp.size() / 6 + 64);
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') { if (p < resp.size()) ++p; break; }
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            long v = std::strtol(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((int32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        size_t meta_off = p;
        if ((p = find_val("in_thinking", meta_off)) != std::string::npos) res.in_thinking = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream", meta_off)) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens", meta_off)) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature", meta_off)) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p", meta_off)) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k", meta_off)) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("model", meta_off)) != std::string::npos && resp[p] == '"') {
            std::string m;
            if (BpeDetokenizer::parse_json_string(resp, p, m)) res.req_model = std::move(m);
        }
        if ((p = find_val("seed", meta_off)) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("stop", meta_off)) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// Request / Event Queue between HTTP Threads and C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[64] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    bool in_thinking = false;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    // Optional multimodal payload (Qwen3.6-VL 3D M-RoPE via metal-mm-sidecar)
    bool is_multimodal = false;
    std::vector<int32_t>  mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    bool has_position_ids_3d = false;
    std::vector<int32_t>  position_ids_3d;
    int32_t mrope_delta = 0;

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    bool pop_event_for(StreamEvent& out, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, timeout, [&]() { return !q.empty(); })) {
            return false;
        }
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
};

class NativeEngineWorker {
public:
    Qwen36Engine* eng = nullptr;
    uint32_t max_slots = 4;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<bool> stop_flag{false};

    std::map<uint32_t, ActiveSlot> active;
    std::vector<uint32_t> free_slots;
    std::thread worker_thread;

    // Atomic snapshots for lock-free /health & /stats
    std::atomic<uint64_t> st_cycles{0}, st_proposed{0}, st_accepted{0}, st_emitted{0};

    void start(Qwen36Engine* e, uint32_t slots) {
        eng = e;
        max_slots = slots;
        free_slots.clear();
        for (uint32_t i = 0; i < slots; ++i) free_slots.push_back(i);
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    struct TokGuard {
        NativeEngineWorker* w;
        bool active = true;
        explicit TokGuard(NativeEngineWorker* wk) : w(wk) { w->inflight_tok.fetch_add(1, std::memory_order_acq_rel); }
        void done() {
            if (active) {
                active = false;
                if (w->inflight_tok.fetch_sub(1, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lk(w->pend_mu);
                    w->pend_cv.notify_one();
                }
            }
        }
        ~TokGuard() { done(); }
    };

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        st_cycles.store(eng->spec_stats_.cycles, std::memory_order_relaxed);
        st_proposed.store(eng->spec_stats_.proposed, std::memory_order_relaxed);
        st_accepted.store(eng->spec_stats_.accepted, std::memory_order_relaxed);
        st_emitted.store(eng->spec_stats_.emitted, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const int32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    void release_slot_id(uint32_t sid) {
        eng->slot_release(sid);
        active.erase(sid);
        free_slots.push_back(sid);
    }

    void finish_admitted_slot(uint32_t sid, const std::shared_ptr<GenRequest>& req,
                              uint32_t plen, uint32_t cached, int rc, int32_t first_tok) {
        ActiveSlot sl;
        sl.slot_id = sid;
        sl.req = req;
        sl.prompt_tokens = plen;
        sl.cached_tokens = cached;
        sl.gen_tokens = 0;

        if (rc != 0 || first_tok < 0) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = plen;
            done.cached_tokens = cached;
            req->push_event(done);
            eng->slot_release(sid);
            free_slots.push_back(sid);
            return;
        }
        bool done_now = handle_tokens(sl, &first_tok, 1);
        if (plen >= 128u && !req->is_multimodal) {
            eng->slot_save_prefix(sid);
        }
        sync_stats();
        if (done_now) {
            eng->slot_release(sid);
            free_slots.push_back(sid);
        } else {
            active[sid] = std::move(sl);
        }
    }

    uint32_t req_init_kv_need(const GenRequest& r) const {
        uint32_t plen = (uint32_t)r.prompt_ids.size();
        uint32_t reserve_gen = (uint32_t)std::min<int>(r.max_tokens, 4096);
        return std::min<uint32_t>(eng->max_ctx_, plen + reserve_gen + 64u);
    }

    void admit_pending() {
        while (!free_slots.empty()) {
            std::vector<std::shared_ptr<GenRequest>> drained;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty()) {
                    pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                        return !pending.empty() || stop_flag.load();
                    });
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;
                // Zero-penalty c1 / full-burst c4..c32 coalescing:
                // Only wait (up to 4 ms) if OTHER HTTP threads are actively tokenizing right now!
                if (inflight_tok.load(std::memory_order_acquire) > 0u && pending.size() < free_slots.size()) {
                    pend_cv.wait_for(lk, std::chrono::milliseconds(4), [&]() {
                        return (inflight_tok.load(std::memory_order_acquire) == 0u) ||
                               (pending.size() >= free_slots.size()) || stop_flag.load();
                    });
                }
                uint32_t avail_subs = eng->free_sub_slots();
                size_t max_take = std::min(pending.size(), free_slots.size());
                drained.reserve(max_take);
                while (!pending.empty() && drained.size() < max_take) {
                    auto& r = pending.front();
                    if (r->cancelled.load(std::memory_order_relaxed)) {
                        pending.pop_front();
                        continue;
                    }
                    uint32_t need = req_init_kv_need(*r);
                    uint32_t need_subs = eng->sub_slots_needed(need);
                    if (need_subs > avail_subs) break;
                    if (need_subs > 1u) {
                        if (!drained.empty()) break; // Let already-drained short requests admit first
                        if (!eng->can_alloc_slot_kv(need)) break; // Wait for contiguous sub-slot run!
                        drained.push_back(std::move(r));
                        pending.pop_front();
                        break; // Admit multi-sub-slot request individually
                    }
                    avail_subs -= need_subs;
                    drained.push_back(std::move(r));
                    pending.pop_front();
                }
            }
            if (drained.empty()) break;

            // Partition into multi-slot batched short fresh text-only prompts vs solo prefill (prefix hit / long / VL / single)
            std::vector<std::shared_ptr<GenRequest>> batch_reqs;
            std::vector<std::shared_ptr<GenRequest>> solo_reqs;
            uint32_t batch_rows = 0u;
            bool allow_batch = (eng->c4_mtp_k_ == 0u);
            if (allow_batch && drained.size() >= 2u) {
                for (auto& r : drained) {
                    uint32_t plen = (uint32_t)r->prompt_ids.size();
                    if (!r->is_multimodal && plen >= 1u && plen <= Qwen36Engine::DF_PF_WIN &&
                        batch_rows + plen <= Qwen36Engine::DF_CAP_CAP &&
                        !eng->has_prefix_hit(r->prompt_ids.data(), plen)) {
                        batch_rows += plen;
                        batch_reqs.push_back(std::move(r));
                    } else {
                        solo_reqs.push_back(std::move(r));
                    }
                }
                if (batch_reqs.size() == 1u) {
                    solo_reqs.insert(solo_reqs.begin(), std::move(batch_reqs[0]));
                    batch_reqs.clear();
                }
            } else {
                solo_reqs = std::move(drained);
            }

            if (batch_reqs.size() >= 2u) {
                uint32_t n = (uint32_t)batch_reqs.size();
                uint32_t sids[Qwen36Engine::MAX_SLOTS_CAP];
                const int32_t* tptrs[Qwen36Engine::MAX_SLOTS_CAP];
                uint32_t lens[Qwen36Engine::MAX_SLOTS_CAP];
                float temps[Qwen36Engine::MAX_SLOTS_CAP];
                int32_t top_ks[Qwen36Engine::MAX_SLOTS_CAP];
                float top_ps[Qwen36Engine::MAX_SLOTS_CAP];
                uint64_t seeds[Qwen36Engine::MAX_SLOTS_CAP];
                int32_t ftoks[Qwen36Engine::MAX_SLOTS_CAP];
                for (uint32_t k = 0; k < n; ++k) {
                    sids[k] = free_slots.front();
                    free_slots.erase(free_slots.begin());
                    tptrs[k]  = batch_reqs[k]->prompt_ids.data();
                    lens[k]   = (uint32_t)batch_reqs[k]->prompt_ids.size();
                    temps[k]  = batch_reqs[k]->temperature;
                    top_ks[k] = batch_reqs[k]->top_k;
                    top_ps[k] = batch_reqs[k]->top_p;
                    seeds[k]  = batch_reqs[k]->seed;
                    ftoks[k]  = -1;
                }
                double pf_ms = 0.0;
                int rc = eng->slot_prefill_batch(sids, tptrs, lens, n, temps, top_ks, top_ps, seeds, ftoks, &pf_ms);
                // Emit ALL first tokens to SSE immediately before any prefix snapshot saves!
                for (uint32_t k = 0; k < n; ++k) {
                    ActiveSlot sl;
                    sl.slot_id = sids[k];
                    sl.req = batch_reqs[k];
                    sl.prompt_tokens = lens[k];
                    sl.cached_tokens = 0u;
                    sl.gen_tokens = 0u;
                    if (rc != 0 || ftoks[k] < 0) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = lens[k];
                        batch_reqs[k]->push_event(done);
                        eng->slot_release(sids[k]);
                        free_slots.push_back(sids[k]);
                    } else if (handle_tokens(sl, &ftoks[k], 1)) {
                        eng->slot_release(sids[k]);
                        free_slots.push_back(sids[k]);
                    } else {
                        active[sids[k]] = std::move(sl);
                    }
                }
                sync_stats();
            }

            for (auto& req : solo_reqs) {
                uint32_t sid = free_slots.front();
                free_slots.erase(free_slots.begin());
                uint32_t cached = 0;
                double pf_ms = 0.0;
                int32_t first_tok = -1;
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                uint32_t need = req_init_kv_need(*req);
                int rc = -1;
                if (req->is_multimodal) {
                    rc = eng->slot_prefill_multimodal(
                        sid, req->prompt_ids.data(), plen,
                        req->mm_positions.data(), req->mm_embeds_bf16.data(), (uint32_t)req->mm_positions.size(),
                        req->has_position_ids_3d ? req->position_ids_3d.data() : nullptr,
                        req->has_position_ids_3d, req->mrope_delta,
                        req->temperature, req->top_k, req->top_p, req->seed,
                        &pf_ms, &first_tok, need, &req->cancelled);
                    // Release host-side multimodal tensors immediately after prefill to keep RSS minimal!
                    std::vector<uint16_t>().swap(req->mm_embeds_bf16);
                    std::vector<int32_t>().swap(req->position_ids_3d);
                    std::vector<int32_t>().swap(req->mm_positions);
                } else {
                    rc = eng->slot_prefill(
                        sid, req->prompt_ids.data(), plen,
                        req->temperature, req->top_k, req->top_p, req->seed,
                        &cached, &pf_ms, &first_tok, need, &req->cancelled);
                }
                finish_admitted_slot(sid, req, plen, cached, rc, first_tok);
            }
        }
    }

    void run() {
        // Pin the C++ GPU worker thread directly to Apple Silicon P-Core USER_INTERACTIVE QoS!
        mm_set_qos_interactive();
        int32_t sids[Qwen36Engine::MAX_SLOTS_CAP];
        int32_t out_batch[Qwen36Engine::MAX_SLOTS_CAP * 8];
        int32_t cnts[Qwen36Engine::MAX_SLOTS_CAP];

        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            // Reap cancelled streams immediately
            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) release_slot_id(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                ActiveSlot& sl = it->second;
                int rem = sl.req->max_tokens - (int)sl.gen_tokens;
                int32_t out_buf[64];
                int32_t n_em = 0;
                int rc = eng->step_c1(sid, rem, out_buf, &n_em, 64);
                sync_stats();
                if (rc != 0 || n_em <= 0 || handle_tokens(sl, out_buf, n_em)) {
                    release_slot_id(sid);
                }
            } else {
                uint32_t n_act = 0;
                for (auto& kv : active) {
                    if (n_act < max_slots) sids[n_act++] = (int32_t)kv.first;
                }
                int rc = eng->step_batch(sids, (int32_t)n_act, out_batch, cnts);
                sync_stats();
                if (rc != 0) {
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = (uint32_t)sids[i];
                        auto& sl = active[sid];
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = sl.prompt_tokens;
                        done.cached_tokens = sl.cached_tokens;
                        done.gen_tokens = sl.gen_tokens;
                        sl.req->push_event(done);
                        release_slot_id(sid);
                    }
                    continue;
                }
                for (uint32_t i = 0; i < n_act; ++i) {
                    uint32_t sid = (uint32_t)sids[i];
                    auto& sl = active[sid];
                    if (handle_tokens(sl, out_batch + i * 8u, cnts[i])) {
                        release_slot_id(sid);
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Qwen36Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    mm_sidecar::Client* mm_client = nullptr;
    std::string model_name = "qwen3.6-35b-a3b";
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

static constexpr size_t MAX_HTTP_HDR_BYTES  = 1ull * 1024ull * 1024ull;
static constexpr size_t MAX_HTTP_BODY_BYTES = 256ull * 1024ull * 1024ull; // >= 128 MiB for multi-image / 262K prompts

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
    bool too_large = false;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    char tmp[65536];
    req.too_large = false;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > MAX_HTTP_HDR_BYTES) {
            req.too_large = true;
            req.keep_alive = false;
            return true;
        }
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
                if (buf.size() > 65536) return false;
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (csz > MAX_HTTP_BODY_BYTES || req.body.size() + csz > MAX_HTTP_BODY_BYTES) {
                req.too_large = true;
                req.keep_alive = false;
                return true;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY_BYTES) {
            req.too_large = true;
            req.keep_alive = false;
            return true;
        }
        if (buf.size() < content_length) buf.reserve(content_length);
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc, bool include_status) {
    uint64_t cyc  = sc->worker->st_cycles.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_proposed.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_accepted.load(std::memory_order_relaxed);
    uint64_t emit = sc->worker->st_emitted.load(std::memory_order_relaxed);
    double mean_em = cyc ? ((double)emit / (double)cyc) : 0.0;
    double acc_pct = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    const char* mm_run = (sc->mm_client && sc->mm_client->is_running()) ? "true" : "false";
    char buf[768];
    if (include_status) {
        snprintf(buf, sizeof(buf),
            "{\"status\":\"ok\",\"engine\":\"qwen36-35b-metal\",\"slots\":%u,"
            "\"max_ctx\":%u,\"kv_pool_tokens\":%u,\"mm_sidecar_running\":%s,"
            "\"spec\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            sc->worker->max_slots,
            sc->eng->max_ctx_, sc->eng->kv_pool_tokens_, mm_run,
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    } else {
        snprintf(buf, sizeof(buf),
            "{\"engine\":\"qwen36-35b-metal\",\"slots\":%u,"
            "\"max_ctx\":%u,\"kv_pool_tokens\":%u,\"mm_sidecar_running\":%s,"
            "\"spec\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            sc->worker->max_slots,
            sc->eng->max_ctx_, sc->eng->kv_pool_tokens_, mm_run,
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    }
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[640];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":["
        "{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"qwen36-35b-metal\"},"
        "{\"id\":\"ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"qwen36-35b-metal\"}"
        "]}",
        json_escape(sc->model_name).c_str(), now, now);
    return std::string(buf);
}

// ============================================================================
// Qwen-XML & JSON <tool_call> Parser -> OpenAI structured tool_calls
// ============================================================================
struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

static std::string tc_trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static std::string tc_strip_edge_newline(const std::string& s) {
    size_t a = 0, b = s.size();
    if (a + 1 < b && s[a] == '\r' && s[a + 1] == '\n') a += 2;
    else if (a < b && s[a] == '\n') a += 1;
    if (b >= a + 2 && s[b - 2] == '\r' && s[b - 1] == '\n') b -= 2;
    else if (b > a && s[b - 1] == '\n') b -= 1;
    return s.substr(a, b - a);
}

static void tc_skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}

static bool tc_parse_json_string(const std::string& s, size_t& p, std::string& out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= s.size()) return false;
            char e = s[p++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > s.size()) return false;
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[p++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80u) {
                        out.push_back((char)cp);
                    } else if (cp < 0x800u) {
                        out.push_back((char)(0xC0u | (cp >> 6)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back((char)(0xE0u | (cp >> 12)));
                        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default: return false;
            }
        } else {
            if ((unsigned char)c < 0x20u) return false;
            out.push_back(c);
        }
    }
    return false;
}

static bool tc_validate_json_value(const std::string& s, size_t& p, int depth) {
    if (depth > 64) return false;
    tc_skip_ws(s, p);
    if (p >= s.size()) return false;
    char c = s[p];
    if (c == '"') { std::string tmp; return tc_parse_json_string(s, p, tmp); }
    if (c == '{') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        while (true) {
            tc_skip_ws(s, p);
            std::string k;
            if (!tc_parse_json_string(s, p, k)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == '}') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (c == '[') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        while (true) {
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == ']') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (s.compare(p, 4, "true") == 0)  { p += 4; return true; }
    if (s.compare(p, 5, "false") == 0) { p += 5; return true; }
    if (s.compare(p, 4, "null") == 0)  { p += 4; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[p] == '-') ++p;
        if (p >= s.size()) return false;
        if (s[p] == '0') ++p;
        else if (s[p] >= '1' && s[p] <= '9') { while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p; }
        else return false;
        if (p < s.size() && s[p] == '.') {
            ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        return true;
    }
    return false;
}

static bool tc_is_valid_json(const std::string& s) {
    size_t p = 0;
    if (!tc_validate_json_value(s, p, 0)) return false;
    tc_skip_ws(s, p);
    return p == s.size();
}

static std::string tc_encode_param_value(const std::string& raw) {
    if (!raw.empty()) {
        std::string trimmed = tc_trim(raw);
        if (!trimmed.empty() && trimmed[0] != '"' && tc_is_valid_json(trimmed)) return trimmed;
    }
    return "\"" + json_escape(raw) + "\"";
}

static bool tc_parse_function_xml(const std::string& body, bool allow_unclosed, ParsedToolCall& out) {
    size_t fpos = body.find("<function=");
    if (fpos == std::string::npos) return false;
    size_t fgt = body.find('>', fpos + 10);
    if (fgt == std::string::npos) return false;
    std::string fname = tc_trim(body.substr(fpos + 10, fgt - (fpos + 10)));
    if (fname.empty()) return false;
    size_t fend = body.find("</function>", fgt + 1);
    if (fend == std::string::npos) {
        if (!allow_unclosed) return false;
        fend = body.size();
    }
    std::string inner = body.substr(fgt + 1, fend - (fgt + 1));
    std::string args = "{";
    bool first = true;
    size_t pos = 0;
    while (pos < inner.size()) {
        size_t ppos = inner.find("<parameter=", pos);
        if (ppos == std::string::npos) break;
        size_t pgt = inner.find('>', ppos + 11);
        if (pgt == std::string::npos) break;
        std::string key = tc_trim(inner.substr(ppos + 11, pgt - (ppos + 11)));
        size_t pend = inner.find("</parameter>", pgt + 1);
        size_t val_end = (pend != std::string::npos) ? pend : inner.size();
        std::string raw_val = tc_strip_edge_newline(inner.substr(pgt + 1, val_end - (pgt + 1)));
        if (!key.empty()) {
            if (!first) args.push_back(',');
            first = false;
            args.push_back('"');
            args.append(json_escape(key));
            args.append("\":");
            args.append(tc_encode_param_value(raw_val));
        }
        pos = (pend != std::string::npos) ? (pend + 12) : inner.size();
    }
    args.push_back('}');
    out.name = std::move(fname);
    out.arguments_json = std::move(args);
    return true;
}

static bool tc_parse_json_call(const std::string& body, ParsedToolCall& out) {
    std::string s = tc_trim(body);
    if (s.empty() || s[0] != '{') return false;
    size_t p = 1;
    std::string name;
    std::string args = "{}";
    while (p < s.size()) {
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] == '}') break;
        if (s[p] == ',') { ++p; continue; }
        std::string key;
        if (!tc_parse_json_string(s, p, key)) return false;
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        tc_skip_ws(s, p);
        size_t vstart = p;
        if (!tc_validate_json_value(s, p, 0)) return false;
        size_t vend = p;
        if (key == "name") {
            size_t sp = vstart;
            tc_parse_json_string(s, sp, name);
        } else if (key == "arguments" || key == "args") {
            if (vstart < vend && s[vstart] == '{') {
                args = s.substr(vstart, vend - vstart);
            } else if (vstart < vend && s[vstart] == '"') {
                size_t sp = vstart;
                std::string unesc;
                if (tc_parse_json_string(s, sp, unesc)) {
                    std::string tr = tc_trim(unesc);
                    if (!tr.empty() && tr[0] == '{' && tc_is_valid_json(tr)) args = std::move(tr);
                }
            }
        }
    }
    if (name.empty()) return false;
    out.name = std::move(name);
    out.arguments_json = std::move(args);
    return true;
}

static void extract_qwen_tool_calls(
    const std::string& text,
    std::string& clean_content,
    std::vector<ParsedToolCall>& calls
) {
    calls.clear();
    std::vector<std::pair<size_t, size_t>> spans;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t op = text.find("<tool_call>", pos);
        if (op == std::string::npos) break;
        size_t cl = text.find("</tool_call>", op + 11);
        size_t body_end = (cl != std::string::npos) ? cl : text.size();
        size_t span_end = (cl != std::string::npos) ? (cl + 12) : text.size();
        std::string inner = text.substr(op + 11, body_end - (op + 11));
        ParsedToolCall tc;
        if (tc_parse_function_xml(inner, true, tc) || tc_parse_json_call(inner, tc)) {
            calls.push_back(std::move(tc));
            spans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 11;
        }
    }
    std::string rem;
    rem.reserve(text.size());
    size_t cur = 0;
    for (const auto& sp : spans) {
        if (sp.first > cur) rem.append(text, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < text.size()) rem.append(text, cur, text.size() - cur);

    std::vector<std::pair<size_t, size_t>> fspans;
    pos = 0;
    while (pos < rem.size()) {
        size_t op = rem.find("<function=", pos);
        if (op == std::string::npos) break;
        size_t cl = rem.find("</function>", op + 10);
        if (cl == std::string::npos) break;
        size_t span_end = cl + 11;
        std::string block = rem.substr(op, span_end - op);
        ParsedToolCall tc;
        if (tc_parse_function_xml(block, false, tc)) {
            calls.push_back(std::move(tc));
            fspans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 10;
        }
    }
    if (calls.empty()) { clean_content = text; return; }
    clean_content.clear();
    clean_content.reserve(rem.size());
    cur = 0;
    for (const auto& sp : fspans) {
        if (sp.first > cur) clean_content.append(rem, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < rem.size()) clean_content.append(rem, cur, rem.size() - cur);
    size_t b = clean_content.size();
    while (b > 0 && (clean_content[b - 1] == ' ' || clean_content[b - 1] == '\t' ||
                     clean_content[b - 1] == '\r' || clean_content[b - 1] == '\n')) --b;
    clean_content.resize(b);
    bool all_ws = true;
    for (char c : clean_content) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { all_ws = false; break; }
    }
    if (all_ws) clean_content.clear();
}

static std::string format_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool streaming) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        if (streaming) out.append("\"index\":").append(std::to_string(i)).append(",");
        out.append("\"id\":\"call_").append(std::to_string(i))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].arguments_json)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct ToolStreamFilter {
    bool in_tool = false;
    bool saw_non_ws = false;
    std::string pending;
    std::string tool_buf;

    static size_t partial_tag_suffix(const std::string& s) {
        static constexpr const char* TAGS[2] = {"<tool_call>", "<function="};
        static constexpr size_t LENS[2] = {11, 10};
        size_t best = 0;
        for (int t = 0; t < 2; ++t) {
            size_t max_k = s.size() < (LENS[t] - 1) ? s.size() : (LENS[t] - 1);
            for (size_t k = max_k; k > best; --k) {
                if (s.compare(s.size() - k, k, TAGS[t], k) == 0) { best = k; break; }
            }
        }
        return best;
    }

    std::string push(const std::string& chunk) {
        if (chunk.empty()) return {};
        if (in_tool) { tool_buf.append(chunk); return {}; }
        pending.append(chunk);
        size_t p1 = pending.find("<tool_call>");
        size_t p2 = pending.find("<function=");
        size_t pos = p1 < p2 ? p1 : p2;
        if (pos != std::string::npos) {
            std::string pre = pending.substr(0, pos);
            tool_buf.append(pending, pos, std::string::npos);
            pending.clear();
            in_tool = true;
            if (!saw_non_ws) {
                bool pre_all_ws = true;
                for (char c : pre) {
                    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { pre_all_ws = false; break; }
                }
                if (pre_all_ws) return {};
                saw_non_ws = true;
            }
            return pre;
        }
        if (!saw_non_ws) {
            size_t first_non_ws = 0;
            while (first_non_ws < pending.size() &&
                   (pending[first_non_ws] == ' ' || pending[first_non_ws] == '\t' ||
                    pending[first_non_ws] == '\r' || pending[first_non_ws] == '\n')) ++first_non_ws;
            if (first_non_ws == pending.size()) return {};
            size_t hold = partial_tag_suffix(pending);
            if (pending.size() - hold <= first_non_ws) return {};
            saw_non_ws = true;
        }
        size_t hold = partial_tag_suffix(pending);
        size_t emit_len = pending.size() - hold;
        if (emit_len == 0) return {};
        std::string out = pending.substr(0, emit_len);
        pending.erase(0, emit_len);
        return out;
    }

    void finish(std::string& tail_content, std::vector<ParsedToolCall>& calls) {
        tail_content.clear();
        calls.clear();
        if (!in_tool) {
            tail_content = std::move(pending);
            pending.clear();
            return;
        }
        extract_qwen_tool_calls(tool_buf, tail_content, calls);
        tool_buf.clear();
    }
};

// Shared helper: validate prompt length vs max_ctx and clamp max_tokens cleanly
static bool validate_and_clamp_ctx(int fd, ServerCtx* sc, const HttpRequest& req, GenRequest& greq) {
    const uint32_t plen = (uint32_t)greq.prompt_ids.size();
    const uint32_t max_ctx = sc->eng->max_ctx_;
    if (plen == 0u || plen >= max_ctx) {
        char err_buf[320];
        snprintf(err_buf, sizeof(err_buf),
            "{\"error\":{\"message\":\"Prompt length (%u tokens) exceeds maximum context window (%u tokens)\","
            "\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
            plen, max_ctx);
        send_http_json(fd, 400, "Bad Request", std::string(err_buf), req.keep_alive);
        return false;
    }
    const int avail = (int)(max_ctx - plen);
    if (greq.max_tokens > avail) greq.max_tokens = avail;
    if (greq.max_tokens < 1) greq.max_tokens = 1;
    return true;
}

// Shared helper: encode a multimodal OpenAI / Anthropic request via lazy metal-mm-sidecar
static bool build_multimodal_request(
    int fd, ServerCtx* sc, const HttpRequest& req, const char* endpoint,
    const std::shared_ptr<GenRequest>& greq, bool& stream_out, std::string& req_model_out
) {
    if (!sc->mm_client) {
        send_http_json(fd, 500, "Internal Server Error",
                       "{\"error\":\"multimodal sidecar client not initialized\"}", req.keep_alive);
        return false;
    }
    std::string mm_body_buf;
    std::string_view mm_body = req.body;
    // Match Anthropic /v1/messages default: thinking is OFF unless caller explicitly specifies
    // "thinking" or "enable_thinking" (consistent with text-only tokenizer_helper.py!).
    if (endpoint && std::strcmp(endpoint, "/v1/messages") == 0 &&
        req.body.find("\"thinking\"") == std::string::npos &&
        req.body.find("\"enable_thinking\"") == std::string::npos) {
        size_t ob = req.body.find('{');
        if (ob != std::string::npos) {
            mm_body_buf.reserve(req.body.size() + 26);
            mm_body_buf.append(req.body, 0, ob + 1);
            mm_body_buf.append("\"enable_thinking\":false,");
            mm_body_buf.append(req.body, ob + 1, std::string::npos);
            mm_body = mm_body_buf;
        }
    }
    mm_sidecar::MMResult mm = sc->mm_client->encode_raw_request(mm_body, endpoint);
    if (!mm.ok) {
        send_http_json(fd, 400, "Bad Request",
                       "{\"error\":\"" + json_escape(mm.error) + "\"}", req.keep_alive);
        return false;
    }
    if (mm.num_mm_tokens > 0u && mm.hidden_size != Qwen36Config::H) {
        char err_buf[192];
        snprintf(err_buf, sizeof(err_buf),
                 "{\"error\":\"mm-sidecar hidden_size mismatch: got %u expected %u\"}",
                 mm.hidden_size, Qwen36Config::H);
        send_http_json(fd, 500, "Internal Server Error", std::string(err_buf), req.keep_alive);
        return false;
    }
    greq->prompt_ids = std::move(mm.input_ids);
    greq->max_tokens = mm.parsed.max_tokens;
    greq->temperature = mm.parsed.temperature;
    greq->top_p = mm.parsed.top_p;
    greq->top_k = mm.parsed.top_k;
    if (mm.parsed.has_seed) {
        greq->seed = mm.parsed.seed;
    } else {
        greq->seed = (greq->temperature > 1e-6f)
            ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
            : 42ull;
    }
    greq->in_thinking = mm.parsed.in_thinking;
    greq->stop_strings = std::move(mm.parsed.stop_strings);
    stream_out = mm.parsed.stream;
    req_model_out = std::move(mm.parsed.model);

    if (mm.num_mm_tokens > 0u) {
        greq->is_multimodal = true;
        greq->mm_positions = std::move(mm.mm_positions);
        greq->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
        greq->has_position_ids_3d = mm.has_position_ids_3d &&
                                    (mm.position_ids_3d.size() == 3u * greq->prompt_ids.size());
        if (greq->has_position_ids_3d) {
            greq->position_ids_3d = std::move(mm.position_ids_3d);
            greq->mrope_delta = mm.mrope_delta;
        } else {
            greq->mrope_delta = 0;
        }
    }
    return validate_and_clamp_ctx(fd, sc, req, *greq);
}

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    NativeEngineWorker::TokGuard tguard(sc->worker);
    auto greq = std::make_shared<GenRequest>();
    bool is_stream = false;
    std::string req_model;

    if (mm_sidecar::has_multimodal_content(req.body)) {
        if (!build_multimodal_request(fd, sc, req, "/v1/chat/completions", greq, is_stream, req_model)) {
            return req.keep_alive;
        }
    } else {
        ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "openai");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
        }
        greq->prompt_ids = std::move(pp.ids);
        greq->max_tokens = pp.max_tokens;
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = pp.in_thinking;
        greq->stop_strings = std::move(pp.stop_strings);
        is_stream = pp.stream;
        req_model = std::move(pp.req_model);
        if (!validate_and_clamp_ctx(fd, sc, req, *greq)) {
            return req.keep_alive;
        }
    }

    sc->worker->submit(greq);
    tguard.done();

    std::string req_id = gen_hex_id("chatcmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_name : req_model);

    bool in_think = greq->in_thinking;
    StreamDetok detok;
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (is_stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        ToolStreamFilter tool_filter;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, std::chrono::seconds(5))) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = in_think;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    std::string esc = json_escape(cur_delta);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(cur_is_reason ? "\"reasoning_content\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == TOK_THINK_CLOSE && in_think) {
                        std::string tail = detok.flush();
                        if (!tail.empty()) cur_delta.append(tail);
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        cur_is_reason = false;
                        continue;
                    }
                    if (tid == TOK_THINK_OPEN) {
                        if (!in_think) {
                            std::string tail = detok.flush();
                            if (!tail.empty()) {
                                std::string ft = tool_filter.push(tail);
                                if (!ft.empty()) cur_delta.append(ft);
                            }
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            cur_is_reason = true;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        if (in_think) {
                            cur_delta.append(d);
                        } else {
                            if (!greq->stop_strings.empty()) {
                                content_tail.append(d);
                                if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                                for (const auto& st : greq->stop_strings) {
                                    if (content_tail.size() >= st.size() &&
                                        content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                        greq->cancelled.store(true);
                                        hit_stop = true;
                                        break;
                                    }
                                }
                            }
                            std::string fd_out = tool_filter.push(d);
                            if (!fd_out.empty()) cur_delta.append(fd_out);
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string emit_t = in_think ? tail : tool_filter.push(tail);
                    if (!emit_t.empty()) {
                        std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + esc_model +
                            "\",\"choices\":[{\"index\":0,\"delta\":{";
                        if (first_delta) { f.append("\"role\":\"assistant\","); first_delta = false; }
                        f.append(in_think ? "\"reasoning_content\":\"" : "\"content\":\"")
                         .append(json_escape(emit_t)).append("\"},\"finish_reason\":null}]}\n\n");
                        if (!send_chunk(fd, f)) return false;
                    }
                }
                break;
            }
        }
        std::string tail_content;
        std::vector<ParsedToolCall> parsed_calls;
        tool_filter.finish(tail_content, parsed_calls);
        if (!tail_content.empty()) {
            std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{";
            if (first_delta) { f.append("\"role\":\"assistant\","); first_delta = false; }
            f.append("\"content\":\"").append(json_escape(tail_content)).append("\"},\"finish_reason\":null}]}\n\n");
            if (!send_chunk(fd, f)) return false;
        }
        if (!parsed_calls.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{";
            if (first_delta) { tc_chunk.append("\"role\":\"assistant\","); first_delta = false; }
            tc_chunk.append("\"tool_calls\":").append(format_tool_calls_json(parsed_calls, true))
                    .append("},\"finish_reason\":null}]}\n\n");
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming OpenAI Chat
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == TOK_THINK_CLOSE && in_think) {
                    reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; continue;
                }
                if (tid == TOK_THINK_OPEN) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    std::string clean_content;
    std::vector<ParsedToolCall> parsed_calls;
    extract_qwen_tool_calls(content_acc, clean_content, parsed_calls);
    if (!parsed_calls.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(clean_content.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(clean_content)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!parsed_calls.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(parsed_calls, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    NativeEngineWorker::TokGuard tguard(sc->worker);
    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "completions");
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->in_thinking = false;
    greq->stop_strings = std::move(pp.stop_strings);
    if (!validate_and_clamp_ctx(fd, sc, req, *greq)) {
        return req.keep_alive;
    }
    sc->worker->submit(greq);
    tguard.done();

    std::string req_id = gen_hex_id("cmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, std::chrono::seconds(5))) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (text_acc.size() >= st.size() &&
                            text_acc.compare(text_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 320);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"text\":\"").append(json_escape(text_acc))
        .append("\",\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    NativeEngineWorker::TokGuard tguard(sc->worker);
    auto greq = std::make_shared<GenRequest>();
    bool is_stream = false;
    std::string req_model;

    if (mm_sidecar::has_multimodal_content(req.body)) {
        if (!build_multimodal_request(fd, sc, req, "/v1/messages", greq, is_stream, req_model)) {
            return req.keep_alive;
        }
    } else {
        ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
        }
        greq->prompt_ids = std::move(pp.ids);
        greq->max_tokens = pp.max_tokens;
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = pp.in_thinking;
        greq->stop_strings = std::move(pp.stop_strings);
        is_stream = pp.stream;
        req_model = std::move(pp.req_model);
        if (!validate_and_clamp_ctx(fd, sc, req, *greq)) {
            return req.keep_alive;
        }
    }

    sc->worker->submit(greq);
    tguard.done();

    std::string msg_id = gen_hex_id("msg_", 20);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_name : req_model);
    bool in_think = greq->in_thinking;
    StreamDetok detok;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (is_stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string((uint32_t)greq->prompt_ids.size()) +
            ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1; // 0 = thinking, 1 = text
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, std::chrono::seconds(5))) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = in_think ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == TOK_THINK_CLOSE && in_think) {
                        cur_delta.append(detok.flush());
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        delta_btype = 1;
                        continue;
                    }
                    if (tid == TOK_THINK_OPEN) {
                        if (!in_think) {
                            cur_delta.append(detok.flush());
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            delta_btype = 0;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        cur_delta.append(d);
                        if (!in_think && !greq->stop_strings.empty()) {
                            content_tail.append(d);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (content_tail.size() >= st.size() &&
                                    content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\"},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming Anthropic
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == TOK_THINK_CLOSE && in_think) {
                    reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; continue;
                }
                if (tid == TOK_THINK_OPEN) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        if (req.too_large) {
            send_http_json(fd, 413, "Payload Too Large",
                           "{\"error\":{\"message\":\"Request body exceeds 256 MiB limit\",\"type\":\"invalid_request_error\"}}",
                           false);
            break;
        }
        bool ok = false;
        if (req.method == "GET" && req.path == "/health") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, true), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/stats") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, false), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::string home = getenv("HOME") ? getenv("HOME") : ".";
    const char* env_model = getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = getenv("QWEN36_MODEL_DIR");
    const char* env_dflash = getenv("DFLASH_DIR");
    if (!env_dflash || !env_dflash[0]) env_dflash = getenv("DRAFT_DIR");
    if (!env_dflash || !env_dflash[0]) env_dflash = getenv("QWEN36_DFLASH_DIR");
    std::string model_dir  = (env_model && env_model[0])   ? std::string(env_model)  : (home + "/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit");
    std::string dflash_dir = (env_dflash && env_dflash[0]) ? std::string(env_dflash) : (home + "/models/incoai/Qwen3.6-35B-A3B-DFlash2");
    std::string model_name = getenv("MODEL_NAME") ? getenv("MODEL_NAME") : "qwen3.6-35b-a3b";
    std::string host       = getenv("HOST")       ? getenv("HOST")       : "0.0.0.0";
    int port               = getenv("PORT")       ? atoi(getenv("PORT")) : 8115;
    uint32_t max_ctx       = getenv("MAX_CTX")    ? (uint32_t)atoi(getenv("MAX_CTX")) : 262144u;
    uint32_t slots         = getenv("SLOTS")      ? (uint32_t)atoi(getenv("SLOTS")) : 0u;
    std::string shader_path;
    std::string repo_dir = ".";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--dflash-dir" || a == "--draft-dir") dflash_dir = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--shader" || a == "--metallib") shader_path = next();
        else if (a == "--repo-dir") repo_dir = next();
    }

    if (shader_path.empty()) {
        std::string cand_lib = repo_dir + "/build/kernels_qwen36.metallib";
        std::string cand_src = repo_dir + "/metal/kernels_qwen36.metal";
        shader_path = (access(cand_lib.c_str(), R_OK) == 0) ? cand_lib : cand_src;
    }

    auto t0 = std::chrono::steady_clock::now();

    // Move 37 R7: Parallel Cold Start — load BPE detok & Python tokenizer helper concurrently with Metal engine!
    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::string py_bin = repo_dir + "/.venv/bin/python";
    if (access(py_bin.c_str(), X_OK) != 0) py_bin = "/usr/bin/python3";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";
    bool detok_ok = false, tok_ok = false;
    std::thread t_detok([&]() { detok_ok = detok.load(model_dir + "/tokenizer.json"); });
    std::thread t_tok([&]() { tok_ok = tok_client.start(py_bin, helper_py, model_dir); });

    Qwen36Engine eng;
    bool eng_ok = eng.init(model_dir, shader_path, dflash_dir, max_ctx, slots);
    t_detok.join();
    t_tok.join();
    if (!detok_ok) {
        fprintf(stderr, "[qwen36-http] FATAL: failed to load tokenizer.json from %s\n", model_dir.c_str());
        return 1;
    }
    if (!tok_ok) {
        fprintf(stderr, "[qwen36-http] FATAL: failed to start tokenizer_helper.py\n");
        return 1;
    }
    if (!eng_ok) {
        fprintf(stderr, "[qwen36-http] FATAL: engine init failed\n");
        return 1;
    }

    NativeEngineWorker worker;
    worker.start(&eng, eng.max_slots_);

    // Lazy shared persistent MLX multimodal sidecar (+0 ms boot, +0 GiB RSS on text-only!)
    mm_sidecar::Config mm_cfg;
    mm_cfg.model_dir = model_dir;
    mm_sidecar::Client mm_client(mm_cfg);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.mm_client = &mm_client;
    sc.model_name = model_name;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 256) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[qwen36-http] Ready on http://%s:%d in %.2fs (slots=%u, max_ctx=%u, kv_pool=%u, dflash=%d, vl_mrope=ON)\n",
            host.c_str(), port, ready_s, eng.max_slots_, max_ctx, eng.kv_pool_tokens_, eng.use_dflash_ ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    mm_client.stop();
    tok_client.stop();
    eng.destroy();
    return 0;
}
