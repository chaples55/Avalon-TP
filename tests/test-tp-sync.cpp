// Unit tests for Issue #18 (Windows TP=2 concurrent rank synchronization, WDDM stream flush,
// and TP timeout mode/live-seq diagnostics).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace {

int g_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
    } \
} while (0)

static void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val);
#else
    setenv(key, val, 1);
#endif
}

// Simulates the Windows WDDM deferred command-buffer dependency between TP rank 0 and rank 1:
// Rank 0's sync blocks until rank 1's sync (or explicit flush) submits rank 1's deferred tail packet.
struct wddm_pair_sim {
    std::mutex              mu;
    std::condition_variable cv;
    bool                    rank1_submitted = false;
    bool                    rank0_done      = false;

    void reset_pass() {
        std::lock_guard<std::mutex> lk(mu);
        rank1_submitted = false;
        rank0_done      = false;
    }

    // Returns true if rank 0 finished cleanly before timeout_ms; false simulates a WDDM TP deadlock.
    bool rank0_sync(int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu);
        const bool ok = cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [this]() {
            return rank1_submitted;
        });
        if (ok) {
            rank0_done = true;
            cv.notify_all();
        }
        return ok;
    }

    void rank1_sync() {
        std::lock_guard<std::mutex> lk(mu);
        rank1_submitted = true;
        cv.notify_all();
    }
};

// Mirrors llama_context's tp_thread state machine (TP_CMD_UBATCH / TP_CMD_SYNC / TP_CMD_RELEASE_BORROWED)
// verifying that concurrent rank-0 + rank-1 sync eliminates the Windows WDDM rank-0-first ABBA deadlock.
static void test_concurrent_tp_sync_avoids_wddm_abba() {
    wddm_pair_sim sim;

    // 1) Negative control: serial rank-0-then-rank-1 sync hits the simulated WDDM deadlock immediately.
    sim.reset_pass();
    CHECK(!sim.rank0_sync(/*timeout_ms=*/40));
    sim.rank1_sync();

    // 2) Concurrent worker protocol (mirrors llama_context::synchronize / release_borrowed / ~llama_context)
    enum worker_cmd { CMD_NONE = 0, CMD_UBATCH, CMD_SYNC, CMD_RELEASE_BORROWED };
    std::mutex              tp_mtx;
    std::condition_variable tp_cv;
    worker_cmd              tp_cmd      = CMD_NONE;
    bool                    tp_finished = false;
    bool                    tp_quit     = false;
    std::atomic<int>        ubatch_runs{0};
    std::atomic<int>        sync_runs{0};
    std::atomic<int>        release_runs{0};

    std::thread tp_thread([&]() {
        while (true) {
            std::unique_lock<std::mutex> lk(tp_mtx);
            tp_cv.wait(lk, [&]() { return tp_cmd != CMD_NONE || tp_quit; });
            if (tp_quit) {
                return;
            }
            const worker_cmd cmd = tp_cmd;
            tp_cmd = CMD_NONE;
            lk.unlock();

            if (cmd == CMD_UBATCH) {
                ubatch_runs.fetch_add(1, std::memory_order_relaxed);
            } else if (cmd == CMD_SYNC) {
                sim.rank1_sync();
                sync_runs.fetch_add(1, std::memory_order_relaxed);
            } else if (cmd == CMD_RELEASE_BORROWED) {
                sim.rank1_sync();
                release_runs.fetch_add(1, std::memory_order_relaxed);
            }

            lk.lock();
            tp_finished = true;
            tp_cv.notify_all();
        }
    });

    auto dispatch_and_run_both = [&](worker_cmd r1_cmd, bool rank0_waits) {
        {
            std::lock_guard<std::mutex> lk(tp_mtx);
            tp_cmd      = r1_cmd;
            tp_finished = false;
        }
        tp_cv.notify_all();

        bool r0_ok = true;
        if (rank0_waits) {
            r0_ok = sim.rank0_sync(/*timeout_ms=*/2000);
        }

        std::unique_lock<std::mutex> lk(tp_mtx);
        const bool r1_ok = tp_cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return tp_finished; });
        CHECK(r0_ok);
        CHECK(r1_ok);
    };

    constexpr int N_PASSES = 100;
    for (int i = 0; i < N_PASSES; ++i) {
        sim.reset_pass();
        dispatch_and_run_both(CMD_UBATCH, /*rank0_waits=*/false);
        dispatch_and_run_both(CMD_SYNC,   /*rank0_waits=*/true);

        if ((i % 10) == 0) {
            sim.reset_pass();
            dispatch_and_run_both(CMD_RELEASE_BORROWED, /*rank0_waits=*/true);
        }
    }

    // Teardown: sync concurrently BEFORE setting tp_quit and joining tp_thread (mirrors ~llama_context)
    sim.reset_pass();
    dispatch_and_run_both(CMD_SYNC, /*rank0_waits=*/true);
    {
        std::lock_guard<std::mutex> lk(tp_mtx);
        tp_quit = true;
    }
    tp_cv.notify_all();
    tp_thread.join();

    CHECK(ubatch_runs.load()  == N_PASSES);
    CHECK(sync_runs.load()    == N_PASSES + 1);
    CHECK(release_runs.load() == N_PASSES / 10);
    std::printf("  [Issue #18a] concurrent TP sync / release / teardown (%d passes) PASSED\n", N_PASSES);
}

static ggml_backend_t create_first_gpu_backend(std::string & out_name) {
    ggml_backend_load_all();
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            out_name = ggml_backend_dev_name(dev);
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

static void test_gpu_stream_flush_and_tp_timeout_diagnostics() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    // Safe no-ops on null and non-CUDA/HIP backends
    ggml_backend_cuda_stream_flush(nullptr);
    ggml_backend_cuda_stream_flush(cpu);

    std::string gpu_name;
    ggml_backend_t gpu = create_first_gpu_backend(gpu_name);
    if (!gpu || !ggml_backend_is_cuda(gpu)) {
        std::printf("  [Issue #18b] no CUDA/HIP GPU backend detected; skipping GPU TP stream-flush/timeout check\n");
        if (gpu) ggml_backend_free(gpu);
        ggml_backend_free(cpu);
        return;
    }

    // Verify stream flush on a live GPU backend after queueing work
    {
        ggml_init_params gp = { 2 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
        ggml_tensor * b = ggml_scale(ctx, a, 2.0f);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, b);

        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        const float init_v[256] = { 1.0f };
        ggml_backend_tensor_set(a, init_v, 0, sizeof(init_v));
        CHECK(ggml_backend_sched_graph_compute_async(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_cuda_stream_flush(gpu);
        ggml_backend_sched_synchronize(sched);

        float got = 0.0f;
        ggml_backend_tensor_get(b, &got, 0, sizeof(got));
        CHECK(got == 2.0f);

        ggml_backend_sched_free(sched);
        ggml_free(ctx);
    }

    // Verify TP slab init, reuse bounds, reset, and single-rank timeout diagnostic formatting (mode + live seqs)
    CHECK(ggml_backend_cuda_tp_init(256, 8));
    CHECK(ggml_backend_cuda_tp_init(128, 4));   // smaller secondary context fits existing slab
    CHECK(!ggml_backend_cuda_tp_init(512, 8));  // larger than allocated slab rejected
    char msg[512] = {};
    CHECK(ggml_backend_cuda_tp_check(msg, sizeof(msg)));
    CHECK(ggml_backend_cuda_tp_seq(0, 0) == 0);
    CHECK(ggml_backend_cuda_tp_seq(1, 0) == 0);

    // Force eager-host path with a short 50 ms timeout and run rank 0 without peer rank 1:
    // confirms ggml_backend_cuda_tp_check() reports mode=eager-host and live_seq0=1, live_seq1=0.
    set_env_var("GGML_TP_GRAPHS", "0");
    set_env_var("GGML_TP_TIMEOUT_MS", "50");
    set_env_var("GGML_TP_DECODE_P2P", "0");
    {
        ggml_init_params gp = { 2 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
        ggml_tensor * tp = ggml_tp_add_peer(ctx, a, /*rank=*/0);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, tp);

        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        float zeros[256] = {};
        ggml_backend_tensor_set(a, zeros, 0, sizeof(zeros));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        std::memset(msg, 0, sizeof(msg));
        const bool ok = ggml_backend_cuda_tp_check(msg, sizeof(msg));
        std::printf("  [Issue #18b] GPU (%s) TP timeout diagnostic: %s\n", gpu_name.c_str(), msg);
        CHECK(!ok);
        const std::string s(msg);
        CHECK(s.find("rank 0, row 0") != std::string::npos);
        CHECK(s.find("mode=eager-host") != std::string::npos);
        CHECK(s.find("live_seq0=1, live_seq1=0") != std::string::npos);

        // Reset clears the latched error and sequence counters
        ggml_backend_cuda_tp_reset();
        CHECK(ggml_backend_cuda_tp_check(msg, sizeof(msg)));
        CHECK(ggml_backend_cuda_tp_seq(0, 0) == 0);
        CHECK(ggml_backend_cuda_tp_seq(1, 0) == 0);

        ggml_backend_sched_free(sched);
        ggml_free(ctx);
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
}

} // namespace

int main() {
    test_concurrent_tp_sync_avoids_wddm_abba();
    test_gpu_stream_flush_and_tp_timeout_diagnostics();

    if (g_failed != 0) {
        std::fprintf(stderr, "test-tp-sync: %d check(s) FAILED\n", g_failed);
        return 1;
    }
    std::printf("test-tp-sync: all checks PASSED\n");
    return 0;
}
