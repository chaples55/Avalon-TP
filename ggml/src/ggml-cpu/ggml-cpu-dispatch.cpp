// Valinor portable x86-64 CPU multi-variant runtime dispatcher (GGML_CPU_MULTI_VARIANT=ON).
//
// Compiled strictly at baseline x86-64 (SSE2 only — no AVX, AVX2, AVX-512, AVX-VNNI, or AMX) so
// ggml-cpu.{dll,so} can always be loaded safely on any x86-64 host. Before calling LoadLibrary/dlopen
// on any ISA variant plugin, probes CPUID + OS XSAVE (XCR0) support and loads ONLY a variant whose
// full ISA is supported by both the CPU and the OS kernel.
//
// Optional runtime override:
//   VALINOR_CPU_VARIANT=<sse42|haswell|alderlake|icelake|zen4|sapphirerapids>
//   VALINOR_CPU_VARIANT_FORCE=1  (allow overriding even if CPUID check disagrees; diagnostic only)

#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    if defined(_MSC_VER)
#        include <intrin.h>
#    endif
#else
#    include <dlfcn.h>
#    include <unistd.h>
#    if defined(__linux__)
#        include <sys/syscall.h>
#    endif
#endif

namespace fs = std::filesystem;

namespace {

struct x86_caps {
    bool sse42       = false;
    bool avx         = false;
    bool f16c        = false;
    bool fma         = false;
    bool avx2        = false;
    bool bmi2        = false;
    bool avx_vnni    = false;
    bool avx512      = false; // F + CD + VL + DQ + BW
    bool avx512_vbmi = false;
    bool avx512_vnni = false;
    bool avx512_bf16 = false;
    bool amx_tile    = false;
    bool amx_int8    = false;

    bool os_avx      = false;
    bool os_avx512   = false;
    bool os_amx      = false;
};

#if defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64)

static void do_cpuidex(uint32_t out[4], uint32_t leaf, uint32_t subleaf) {
#if defined(_MSC_VER) && !defined(__clang__)
    int regs[4] = {};
    __cpuidex(regs, (int) leaf, (int) subleaf);
    for (int i = 0; i < 4; ++i) out[i] = (uint32_t) regs[i];
#else
    uint32_t a = 0, b = 0, c = 0, d = 0;
    __asm__ __volatile__(
        "cpuid"
        : "=a"(a), "=b"(b), "=c"(c), "=d"(d)
        : "a"(leaf), "c"(subleaf));
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
#endif
}

static uint64_t do_xgetbv0() {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t) edx << 32) | (uint64_t) eax;
#endif
}

static x86_caps probe_x86_caps() {
    x86_caps c;
    uint32_t r[4] = {};
    do_cpuidex(r, 0, 0);
    const uint32_t max_leaf = r[0];

    bool osxsave = false;
    if (max_leaf >= 1) {
        do_cpuidex(r, 1, 0);
        const uint32_t ecx = r[2];
        c.fma     = (ecx & (1u << 12)) != 0;
        c.sse42   = (ecx & (1u << 20)) != 0;
        osxsave   = (ecx & (1u << 27)) != 0;
        c.avx     = (ecx & (1u << 28)) != 0;
        c.f16c    = (ecx & (1u << 29)) != 0;
    }

    if (osxsave) {
        const uint64_t xcr0 = do_xgetbv0();
        // Bit 1 = SSE (XMM), Bit 2 = AVX (YMM)
        c.os_avx = ((xcr0 & 0x06ULL) == 0x06ULL);
        // Bit 5 = opmask (k0-k7), Bit 6 = ZMM_Hi256, Bit 7 = Hi16_ZMM
        c.os_avx512 = c.os_avx && ((xcr0 & 0xE6ULL) == 0xE6ULL);
        // Bit 17 = XTILECFG, Bit 18 = XTILEDATA
        c.os_amx = c.os_avx512 && ((xcr0 & 0x60000ULL) == 0x60000ULL);
#if defined(__linux__) && defined(SYS_arch_prctl)
        // Linux keeps AMX tile state lazy until ARCH_REQ_XCOMP_PERM; check ARCH_GET_XCOMP_SUPP (0x1021).
        if (c.os_avx512 && !c.os_amx) {
            unsigned long supp = 0;
            if (syscall(SYS_arch_prctl, 0x1021, &supp) == 0) {
                c.os_amx = (supp & (1UL << 18)) != 0;
            }
        }
#endif
    }

    if (max_leaf >= 7) {
        do_cpuidex(r, 7, 0);
        const uint32_t max_sub = r[0];
        const uint32_t ebx     = r[1];
        const uint32_t ecx     = r[2];
        const uint32_t edx     = r[3];

        c.avx2 = (ebx & (1u << 5)) != 0;
        c.bmi2 = (ebx & (1u << 8)) != 0;

        const bool avx512f  = (ebx & (1u << 16)) != 0;
        const bool avx512dq = (ebx & (1u << 17)) != 0;
        const bool avx512cd = (ebx & (1u << 28)) != 0;
        const bool avx512bw = (ebx & (1u << 30)) != 0;
        const bool avx512vl = (ebx & (1u << 31)) != 0;
        c.avx512 = avx512f && avx512dq && avx512cd && avx512bw && avx512vl;

        c.avx512_vbmi = (ecx & (1u << 1)) != 0;
        c.avx512_vnni = (ecx & (1u << 11)) != 0;
        c.amx_tile    = (edx & (1u << 24)) != 0;
        c.amx_int8    = (edx & (1u << 25)) != 0;

        if (max_sub >= 1) {
            do_cpuidex(r, 7, 1);
            const uint32_t eax1 = r[0];
            c.avx_vnni    = (eax1 & (1u << 4)) != 0;
            c.avx512_bf16 = (eax1 & (1u << 5)) != 0;
        }
    }

    return c;
}

#else
static x86_caps probe_x86_caps() { return {}; }
#endif

struct variant_spec {
    const char * name;
    const char * desc;
    bool (*supported)(const x86_caps &);
};

static bool sup_sapphirerapids(const x86_caps & c) {
    return c.os_amx && c.sse42 && c.avx && c.f16c && c.fma && c.avx2 && c.bmi2 &&
           c.avx512 && c.avx512_vbmi && c.avx512_vnni && c.avx512_bf16 && c.amx_tile && c.amx_int8;
}
static bool sup_zen4(const x86_caps & c) {
    return c.os_avx512 && c.sse42 && c.avx && c.f16c && c.fma && c.avx2 && c.bmi2 &&
           c.avx512 && c.avx512_vbmi && c.avx512_vnni && c.avx512_bf16;
}
static bool sup_icelake(const x86_caps & c) {
    return c.os_avx512 && c.sse42 && c.avx && c.f16c && c.fma && c.avx2 && c.bmi2 &&
           c.avx512 && c.avx512_vbmi && c.avx512_vnni;
}
static bool sup_alderlake(const x86_caps & c) {
    return c.os_avx && c.sse42 && c.avx && c.f16c && c.fma && c.avx2 && c.bmi2 && c.avx_vnni;
}
static bool sup_haswell(const x86_caps & c) {
    return c.os_avx && c.sse42 && c.avx && c.f16c && c.fma && c.avx2 && c.bmi2;
}
static bool sup_sse42(const x86_caps & c) {
    return c.sse42;
}

// Ordered highest-performance ISA first.
static const variant_spec k_variants[] = {
    { "sapphirerapids", "AVX512+VBMI+VNNI+BF16+AMX", sup_sapphirerapids },
    { "zen4",           "AVX512+VBMI+VNNI+BF16",     sup_zen4           },
    { "icelake",        "AVX512+VBMI+VNNI",          sup_icelake        },
    { "alderlake",      "AVX2+FMA+F16C+BMI2+VNNI",   sup_alderlake      },
    { "haswell",        "AVX2+FMA+F16C+BMI2",        sup_haswell        },
    { "sse42",          "SSE4.2",                    sup_sse42          },
};

static std::string to_lower_ascii(const char * s) {
    std::string out;
    if (!s) return out;
    for (; *s; ++s) {
        out.push_back((char) std::tolower((unsigned char) *s));
    }
    return out;
}

static std::string path_to_utf8(const fs::path & p) {
    try {
#if defined(__cpp_lib_char8_t)
        auto u8 = p.u8string();
        return std::string(reinterpret_cast<const char *>(u8.data()), u8.size());
#else
        return p.u8string();
#endif
    } catch (...) {
        return {};
    }
}

static fs::path get_self_dir() {
#if defined(_WIN32)
    HMODULE hm = nullptr;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&probe_x86_caps), &hm) && hm) {
        std::vector<wchar_t> buf(MAX_PATH);
        for (;;) {
            DWORD n = GetModuleFileNameW(hm, buf.data(), (DWORD) buf.size());
            if (n == 0) break;
            if (n < buf.size()) {
                return fs::path(std::wstring(buf.data(), n)).parent_path();
            }
            buf.resize(buf.size() * 2);
        }
    }
    return {};
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void *>(&probe_x86_caps), &info) && info.dli_fname) {
        std::error_code ec;
        fs::path p = fs::canonical(fs::path(info.dli_fname), ec);
        if (ec) p = fs::path(info.dli_fname);
        return p.parent_path();
    }
    return {};
#endif
}

static fs::path get_exe_dir() {
#if defined(_WIN32)
    std::vector<wchar_t> buf(MAX_PATH);
    for (;;) {
        DWORD n = GetModuleFileNameW(nullptr, buf.data(), (DWORD) buf.size());
        if (n == 0) return {};
        if (n < buf.size()) {
            return fs::path(std::wstring(buf.data(), n)).parent_path();
        }
        buf.resize(buf.size() * 2);
    }
#elif defined(__linux__)
    std::vector<char> buf(1024);
    for (;;) {
        ssize_t n = readlink("/proc/self/exe", buf.data(), buf.size());
        if (n <= 0) return {};
        if ((size_t) n < buf.size()) {
            return fs::path(std::string(buf.data(), (size_t) n)).parent_path();
        }
        buf.resize(buf.size() * 2);
    }
#else
    return {};
#endif
}

static std::string variant_filename(const char * tag) {
#if defined(_WIN32)
    return std::string("ggml-cpu-") + tag + ".dll";
#else
    return std::string("libggml-cpu-") + tag + ".so";
#endif
}

struct dispatch_table {
#if defined(_WIN32)
    HMODULE handle = nullptr;
#else
    void * handle = nullptr;
#endif
    std::string variant_name;
    std::string loaded_path;

    // All exported symbols from ggml-cpu.h
    void    (*numa_init)(enum ggml_numa_strategy) = nullptr;
    bool    (*is_numa)(void) = nullptr;
    struct ggml_tensor * (*new_i32)(struct ggml_context *, int32_t) = nullptr;
    struct ggml_tensor * (*new_f32)(struct ggml_context *, float) = nullptr;
    struct ggml_tensor * (*set_i32)(struct ggml_tensor *, int32_t) = nullptr;
    struct ggml_tensor * (*set_f32)(struct ggml_tensor *, float) = nullptr;
    int32_t (*get_i32_1d)(const struct ggml_tensor *, int) = nullptr;
    void    (*set_i32_1d)(const struct ggml_tensor *, int, int32_t) = nullptr;
    int32_t (*get_i32_nd)(const struct ggml_tensor *, int, int, int, int) = nullptr;
    void    (*set_i32_nd)(const struct ggml_tensor *, int, int, int, int, int32_t) = nullptr;
    float   (*get_f32_1d)(const struct ggml_tensor *, int) = nullptr;
    void    (*set_f32_1d)(const struct ggml_tensor *, int, float) = nullptr;
    float   (*get_f32_nd)(const struct ggml_tensor *, int, int, int, int) = nullptr;
    void    (*set_f32_nd)(const struct ggml_tensor *, int, int, int, int, float) = nullptr;
    struct ggml_threadpool * (*threadpool_new)(struct ggml_threadpool_params *) = nullptr;
    void    (*threadpool_free)(struct ggml_threadpool *) = nullptr;
    int     (*threadpool_get_n_threads)(struct ggml_threadpool *) = nullptr;
    void    (*threadpool_pause)(struct ggml_threadpool *) = nullptr;
    void    (*threadpool_resume)(struct ggml_threadpool *) = nullptr;
    struct ggml_cplan (*graph_plan)(const struct ggml_cgraph *, int, struct ggml_threadpool *) = nullptr;
    enum ggml_status (*graph_compute)(struct ggml_cgraph *, struct ggml_cplan *) = nullptr;
    enum ggml_status (*graph_compute_with_ctx)(struct ggml_context *, struct ggml_cgraph *, int) = nullptr;

    int (*has_sse3)(void) = nullptr;
    int (*has_ssse3)(void) = nullptr;
    int (*has_avx)(void) = nullptr;
    int (*has_avx_vnni)(void) = nullptr;
    int (*has_avx2)(void) = nullptr;
    int (*has_bmi2)(void) = nullptr;
    int (*has_f16c)(void) = nullptr;
    int (*has_fma)(void) = nullptr;
    int (*has_avx512)(void) = nullptr;
    int (*has_avx512_vbmi)(void) = nullptr;
    int (*has_avx512_vnni)(void) = nullptr;
    int (*has_avx512_bf16)(void) = nullptr;
    int (*has_amx_int8)(void) = nullptr;
    int (*has_neon)(void) = nullptr;
    int (*has_arm_fma)(void) = nullptr;
    int (*has_fp16_va)(void) = nullptr;
    int (*has_dotprod)(void) = nullptr;
    int (*has_matmul_int8)(void) = nullptr;
    int (*has_sve)(void) = nullptr;
    int (*get_sve_cnt)(void) = nullptr;
    int (*has_sme)(void) = nullptr;
    int (*has_sme2)(void) = nullptr;
    int (*has_riscv_v)(void) = nullptr;
    int (*get_rvv_vlen)(void) = nullptr;
    int (*has_vsx)(void) = nullptr;
    int (*has_vxe)(void) = nullptr;
    int (*has_wasm_simd)(void) = nullptr;
    int (*has_llamafile)(void) = nullptr;

    const struct ggml_type_traits_cpu * (*get_type_traits_cpu)(enum ggml_type) = nullptr;
    void (*cpu_init)(void) = nullptr;
    ggml_backend_t (*backend_cpu_init)(void) = nullptr;
    bool (*backend_is_cpu)(ggml_backend_t) = nullptr;
    void (*backend_cpu_set_n_threads)(ggml_backend_t, int) = nullptr;
    void (*backend_cpu_set_threadpool)(ggml_backend_t, ggml_threadpool_t) = nullptr;
    void (*backend_cpu_set_abort_callback)(ggml_backend_t, ggml_abort_callback, void *) = nullptr;
    void (*backend_cpu_set_use_ref)(ggml_backend_t, bool) = nullptr;
    ggml_backend_reg_t (*backend_cpu_reg)(void) = nullptr;

    void (*fp32_to_fp32)(const float *, float *, int64_t) = nullptr;
    void (*fp32_to_i32)(const float *, int32_t *, int64_t) = nullptr;
    void (*fp32_to_fp16)(const float *, ggml_fp16_t *, int64_t) = nullptr;
    void (*fp16_to_fp32)(const ggml_fp16_t *, float *, int64_t) = nullptr;
    void (*fp32_to_bf16)(const float *, ggml_bf16_t *, int64_t) = nullptr;
    void (*bf16_to_fp32)(const ggml_bf16_t *, float *, int64_t) = nullptr;
};

static dispatch_table g_disp;
static std::once_flag g_init_once;

static void * load_sym(const char * name) {
#if defined(_WIN32)
    return reinterpret_cast<void *>(GetProcAddress(g_disp.handle, name));
#else
    return dlsym(g_disp.handle, name);
#endif
}

static bool try_open_variant(const fs::path & path, std::string & err_out) {
#if defined(_WIN32)
    // Suppress Windows critical-error popup dialogs while probing variant DLLs
    DWORD old_mode = 0;
    SetThreadErrorMode(SEM_FAILCRITICALERRORS, &old_mode);
    HMODULE h = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    DWORD err = h ? 0 : GetLastError();
    SetThreadErrorMode(old_mode, nullptr);
    if (!h) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "Win32 error %lu", (unsigned long) err);
        err_out = buf;
        return false;
    }
    g_disp.handle = h;
    return true;
#else
    void * h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char * e = dlerror();
        err_out = e ? e : "dlopen failed";
        return false;
    }
    g_disp.handle = h;
    return true;
#endif
}

static void init_dispatch_impl() {
    const x86_caps caps = probe_x86_caps();

    // Build ordered list of compatible variants (never attempt loading an unsupported ISA DLL)
    std::vector<const variant_spec *> candidates;
    const char * env_req = std::getenv("VALINOR_CPU_VARIANT");
    const char * env_frc = std::getenv("VALINOR_CPU_VARIANT_FORCE");
    const bool force_req = env_frc && std::atoi(env_frc) != 0;

    if (env_req && *env_req) {
        const std::string want = to_lower_ascii(env_req);
        const variant_spec * found = nullptr;
        for (const auto & v : k_variants) {
            if (want == v.name) {
                found = &v;
                break;
            }
        }
        if (!found) {
            GGML_LOG_WARN("ggml-cpu: unknown VALINOR_CPU_VARIANT='%s'; ignoring and auto-detecting\n", env_req);
        } else if (found->supported(caps) || force_req) {
            candidates.push_back(found);
        } else {
            GGML_LOG_WARN("ggml-cpu: VALINOR_CPU_VARIANT='%s' (%s) is not supported by this CPU/OS; auto-detecting safe variant (set VALINOR_CPU_VARIANT_FORCE=1 to override)\n",
                          found->name, found->desc);
        }
    }

    for (const auto & v : k_variants) {
        if (!v.supported(caps)) {
            continue;
        }
        bool dup = false;
        for (const auto * existing : candidates) {
            if (existing == &v) { dup = true; break; }
        }
        if (!dup) {
            candidates.push_back(&v);
        }
    }

    std::vector<fs::path> search_dirs;
    const fs::path self_dir = get_self_dir();
    if (!self_dir.empty()) {
        search_dirs.push_back(self_dir);
    }
    const fs::path exe_dir = get_exe_dir();
    if (!exe_dir.empty() && exe_dir != self_dir) {
        search_dirs.push_back(exe_dir);
    }

    std::string last_err;
    const variant_spec * chosen = nullptr;

    for (const variant_spec * v : candidates) {
        const std::string fname = variant_filename(v->name);
        for (const fs::path & dir : search_dirs) {
            std::error_code ec;
            const fs::path full = dir / fname;
            if (!fs::is_regular_file(full, ec)) {
                continue;
            }
            std::string err;
            if (try_open_variant(full, err)) {
                chosen = v;
                g_disp.variant_name = v->name;
                g_disp.loaded_path = path_to_utf8(full);
                break;
            }
            last_err = path_to_utf8(full) + ": " + err;
            GGML_LOG_WARN("ggml-cpu: failed to load variant '%s' (%s): %s\n",
                          v->name, path_to_utf8(full).c_str(), err.c_str());
        }
        if (chosen) {
            break;
        }
        // Fallback: system loader search path (LD_LIBRARY_PATH / PATH)
        std::string err;
        if (try_open_variant(fs::path(fname), err)) {
            chosen = v;
            g_disp.variant_name = v->name;
            g_disp.loaded_path = fname;
            break;
        }
        if (last_err.empty()) {
            last_err = fname + ": " + err;
        }
    }

    if (!chosen || !g_disp.handle) {
        GGML_LOG_ERROR("ggml-cpu: FATAL: failed to load any compatible x86-64 CPU backend variant (self_dir='%s', last_err='%s')\n",
                       path_to_utf8(self_dir).c_str(), last_err.c_str());
        std::abort();
    }

#define RESOLVE_SYM(field, sym_name)                                                                           \
    do {                                                                                                       \
        void * p__ = load_sym(#sym_name);                                                                      \
        if (!p__) {                                                                                            \
            GGML_LOG_ERROR("ggml-cpu: FATAL: missing symbol '%s' in variant '%s' (%s)\n",                      \
                           #sym_name, g_disp.variant_name.c_str(), g_disp.loaded_path.c_str());                \
            std::abort();                                                                                      \
        }                                                                                                      \
        if (p__ == reinterpret_cast<void *>(&sym_name)) {                                                      \
            GGML_LOG_ERROR("ggml-cpu: FATAL: symbol '%s' resolved back to dispatcher (interposition bug!)\n",  \
                           #sym_name);                                                                         \
            std::abort();                                                                                      \
        }                                                                                                      \
        std::memcpy(&g_disp.field, &p__, sizeof(p__));                                                         \
    } while (0)

#define RESOLVE_SYM_OPT(field, sym_name)                                                                       \
    do {                                                                                                       \
        void * p__ = load_sym(#sym_name);                                                                      \
        if (p__ && p__ == reinterpret_cast<void *>(&sym_name)) {                                               \
            GGML_LOG_ERROR("ggml-cpu: FATAL: symbol '%s' resolved back to dispatcher (interposition bug!)\n",  \
                           #sym_name);                                                                         \
            std::abort();                                                                                      \
        }                                                                                                      \
        if (p__) {                                                                                             \
            std::memcpy(&g_disp.field, &p__, sizeof(p__));                                                     \
        }                                                                                                      \
    } while (0)

    RESOLVE_SYM(numa_init,                       ggml_numa_init);
    RESOLVE_SYM(is_numa,                         ggml_is_numa);
    RESOLVE_SYM(new_i32,                         ggml_new_i32);
    RESOLVE_SYM(new_f32,                         ggml_new_f32);
    RESOLVE_SYM(set_i32,                         ggml_set_i32);
    RESOLVE_SYM(set_f32,                         ggml_set_f32);
    RESOLVE_SYM(get_i32_1d,                      ggml_get_i32_1d);
    RESOLVE_SYM(set_i32_1d,                      ggml_set_i32_1d);
    RESOLVE_SYM(get_i32_nd,                      ggml_get_i32_nd);
    RESOLVE_SYM(set_i32_nd,                      ggml_set_i32_nd);
    RESOLVE_SYM(get_f32_1d,                      ggml_get_f32_1d);
    RESOLVE_SYM(set_f32_1d,                      ggml_set_f32_1d);
    RESOLVE_SYM(get_f32_nd,                      ggml_get_f32_nd);
    RESOLVE_SYM(set_f32_nd,                      ggml_set_f32_nd);
    RESOLVE_SYM(threadpool_new,                  ggml_threadpool_new);
    RESOLVE_SYM(threadpool_free,                 ggml_threadpool_free);
    RESOLVE_SYM_OPT(threadpool_get_n_threads,    ggml_threadpool_get_n_threads);
    RESOLVE_SYM(threadpool_pause,                ggml_threadpool_pause);
    RESOLVE_SYM(threadpool_resume,               ggml_threadpool_resume);
    RESOLVE_SYM(graph_plan,                      ggml_graph_plan);
    RESOLVE_SYM(graph_compute,                   ggml_graph_compute);
    RESOLVE_SYM(graph_compute_with_ctx,          ggml_graph_compute_with_ctx);

    RESOLVE_SYM(has_sse3,                        ggml_cpu_has_sse3);
    RESOLVE_SYM(has_ssse3,                       ggml_cpu_has_ssse3);
    RESOLVE_SYM(has_avx,                         ggml_cpu_has_avx);
    RESOLVE_SYM(has_avx_vnni,                    ggml_cpu_has_avx_vnni);
    RESOLVE_SYM(has_avx2,                        ggml_cpu_has_avx2);
    RESOLVE_SYM(has_bmi2,                        ggml_cpu_has_bmi2);
    RESOLVE_SYM(has_f16c,                        ggml_cpu_has_f16c);
    RESOLVE_SYM(has_fma,                         ggml_cpu_has_fma);
    RESOLVE_SYM(has_avx512,                      ggml_cpu_has_avx512);
    RESOLVE_SYM(has_avx512_vbmi,                 ggml_cpu_has_avx512_vbmi);
    RESOLVE_SYM(has_avx512_vnni,                 ggml_cpu_has_avx512_vnni);
    RESOLVE_SYM(has_avx512_bf16,                 ggml_cpu_has_avx512_bf16);
    RESOLVE_SYM(has_amx_int8,                    ggml_cpu_has_amx_int8);
    RESOLVE_SYM(has_neon,                        ggml_cpu_has_neon);
    RESOLVE_SYM(has_arm_fma,                     ggml_cpu_has_arm_fma);
    RESOLVE_SYM(has_fp16_va,                     ggml_cpu_has_fp16_va);
    RESOLVE_SYM(has_dotprod,                     ggml_cpu_has_dotprod);
    RESOLVE_SYM(has_matmul_int8,                 ggml_cpu_has_matmul_int8);
    RESOLVE_SYM(has_sve,                         ggml_cpu_has_sve);
    RESOLVE_SYM(get_sve_cnt,                     ggml_cpu_get_sve_cnt);
    RESOLVE_SYM(has_sme,                         ggml_cpu_has_sme);
    RESOLVE_SYM(has_sme2,                        ggml_cpu_has_sme2);
    RESOLVE_SYM(has_riscv_v,                     ggml_cpu_has_riscv_v);
    RESOLVE_SYM(get_rvv_vlen,                    ggml_cpu_get_rvv_vlen);
    RESOLVE_SYM(has_vsx,                         ggml_cpu_has_vsx);
    RESOLVE_SYM(has_vxe,                         ggml_cpu_has_vxe);
    RESOLVE_SYM(has_wasm_simd,                   ggml_cpu_has_wasm_simd);
    RESOLVE_SYM(has_llamafile,                   ggml_cpu_has_llamafile);

    RESOLVE_SYM(get_type_traits_cpu,             ggml_get_type_traits_cpu);
    RESOLVE_SYM(cpu_init,                        ggml_cpu_init);
    RESOLVE_SYM(backend_cpu_init,                ggml_backend_cpu_init);
    RESOLVE_SYM(backend_is_cpu,                  ggml_backend_is_cpu);
    RESOLVE_SYM(backend_cpu_set_n_threads,       ggml_backend_cpu_set_n_threads);
    RESOLVE_SYM(backend_cpu_set_threadpool,      ggml_backend_cpu_set_threadpool);
    RESOLVE_SYM(backend_cpu_set_abort_callback,  ggml_backend_cpu_set_abort_callback);
    RESOLVE_SYM(backend_cpu_set_use_ref,         ggml_backend_cpu_set_use_ref);
    RESOLVE_SYM(backend_cpu_reg,                 ggml_backend_cpu_reg);

    RESOLVE_SYM(fp32_to_fp32,                    ggml_cpu_fp32_to_fp32);
    RESOLVE_SYM(fp32_to_i32,                     ggml_cpu_fp32_to_i32);
    RESOLVE_SYM(fp32_to_fp16,                    ggml_cpu_fp32_to_fp16);
    RESOLVE_SYM(fp16_to_fp32,                    ggml_cpu_fp16_to_fp32);
    RESOLVE_SYM(fp32_to_bf16,                    ggml_cpu_fp32_to_bf16);
    RESOLVE_SYM(bf16_to_fp32,                    ggml_cpu_bf16_to_fp32);

#undef RESOLVE_SYM
#undef RESOLVE_SYM_OPT

    GGML_LOG_INFO("ggml-cpu: loaded x86-64 ISA variant '%s' (%s) from %s\n",
                  chosen->name, chosen->desc, g_disp.loaded_path.c_str());
}

static const dispatch_table & disp() {
    std::call_once(g_init_once, init_dispatch_impl);
    return g_disp;
}

} // namespace

extern "C" {

GGML_BACKEND_API const char * ggml_cpu_get_variant_name(void);
const char * ggml_cpu_get_variant_name(void) {
    return disp().variant_name.c_str();
}

void    ggml_numa_init(enum ggml_numa_strategy numa)                                   { disp().numa_init(numa); }
bool    ggml_is_numa(void)                                                             { return disp().is_numa(); }
struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value)            { return disp().new_i32(ctx, value); }
struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value)              { return disp().new_f32(ctx, value); }
struct ggml_tensor * ggml_set_i32(struct ggml_tensor * tensor, int32_t value)          { return disp().set_i32(tensor, value); }
struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value)            { return disp().set_f32(tensor, value); }
int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i)                      { return disp().get_i32_1d(tensor, i); }
void    ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value)       { disp().set_i32_1d(tensor, i, value); }
int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3)                { return disp().get_i32_nd(tensor, i0, i1, i2, i3); }
void    ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) { disp().set_i32_nd(tensor, i0, i1, i2, i3, value); }
float   ggml_get_f32_1d(const struct ggml_tensor * tensor, int i)                      { return disp().get_f32_1d(tensor, i); }
void    ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value)         { disp().set_f32_1d(tensor, i, value); }
float   ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3)              { return disp().get_f32_nd(tensor, i0, i1, i2, i3); }
void    ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) { disp().set_f32_nd(tensor, i0, i1, i2, i3, value); }

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * params)   { return disp().threadpool_new(params); }
void ggml_threadpool_free(struct ggml_threadpool * tp)                                 { disp().threadpool_free(tp); }
int  ggml_threadpool_get_n_threads(struct ggml_threadpool * tp)                        { return disp().threadpool_get_n_threads ? disp().threadpool_get_n_threads(tp) : 0; }
void ggml_threadpool_pause(struct ggml_threadpool * tp)                                { disp().threadpool_pause(tp); }
void ggml_threadpool_resume(struct ggml_threadpool * tp)                               { disp().threadpool_resume(tp); }

struct ggml_cplan ggml_graph_plan(const struct ggml_cgraph * cgraph, int n_threads, struct ggml_threadpool * tp) {
    return disp().graph_plan(cgraph, n_threads, tp);
}
enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    return disp().graph_compute(cgraph, cplan);
}
enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    return disp().graph_compute_with_ctx(ctx, cgraph, n_threads);
}

int ggml_cpu_has_sse3       (void) { return disp().has_sse3(); }
int ggml_cpu_has_ssse3      (void) { return disp().has_ssse3(); }
int ggml_cpu_has_avx        (void) { return disp().has_avx(); }
int ggml_cpu_has_avx_vnni   (void) { return disp().has_avx_vnni(); }
int ggml_cpu_has_avx2       (void) { return disp().has_avx2(); }
int ggml_cpu_has_bmi2       (void) { return disp().has_bmi2(); }
int ggml_cpu_has_f16c       (void) { return disp().has_f16c(); }
int ggml_cpu_has_fma        (void) { return disp().has_fma(); }
int ggml_cpu_has_avx512     (void) { return disp().has_avx512(); }
int ggml_cpu_has_avx512_vbmi(void) { return disp().has_avx512_vbmi(); }
int ggml_cpu_has_avx512_vnni(void) { return disp().has_avx512_vnni(); }
int ggml_cpu_has_avx512_bf16(void) { return disp().has_avx512_bf16(); }
int ggml_cpu_has_amx_int8   (void) { return disp().has_amx_int8(); }
int ggml_cpu_has_neon       (void) { return disp().has_neon(); }
int ggml_cpu_has_arm_fma    (void) { return disp().has_arm_fma(); }
int ggml_cpu_has_fp16_va    (void) { return disp().has_fp16_va(); }
int ggml_cpu_has_dotprod    (void) { return disp().has_dotprod(); }
int ggml_cpu_has_matmul_int8(void) { return disp().has_matmul_int8(); }
int ggml_cpu_has_sve        (void) { return disp().has_sve(); }
int ggml_cpu_get_sve_cnt    (void) { return disp().get_sve_cnt(); }
int ggml_cpu_has_sme        (void) { return disp().has_sme(); }
int ggml_cpu_has_sme2       (void) { return disp().has_sme2(); }
int ggml_cpu_has_riscv_v    (void) { return disp().has_riscv_v(); }
int ggml_cpu_get_rvv_vlen   (void) { return disp().get_rvv_vlen(); }
int ggml_cpu_has_vsx        (void) { return disp().has_vsx(); }
int ggml_cpu_has_vxe        (void) { return disp().has_vxe(); }
int ggml_cpu_has_wasm_simd  (void) { return disp().has_wasm_simd(); }
int ggml_cpu_has_llamafile  (void) { return disp().has_llamafile(); }

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) { return disp().get_type_traits_cpu(type); }
void ggml_cpu_init(void) { disp().cpu_init(); }

ggml_backend_t ggml_backend_cpu_init(void)                                             { return disp().backend_cpu_init(); }
bool ggml_backend_is_cpu(ggml_backend_t backend)                                       { return disp().backend_is_cpu(backend); }
void ggml_backend_cpu_set_n_threads(ggml_backend_t b, int n)                           { disp().backend_cpu_set_n_threads(b, n); }
void ggml_backend_cpu_set_threadpool(ggml_backend_t b, ggml_threadpool_t tp)           { disp().backend_cpu_set_threadpool(b, tp); }
void ggml_backend_cpu_set_abort_callback(ggml_backend_t b, ggml_abort_callback cb, void * d) { disp().backend_cpu_set_abort_callback(b, cb, d); }
void ggml_backend_cpu_set_use_ref(ggml_backend_t b, bool use_ref)                      { disp().backend_cpu_set_use_ref(b, use_ref); }
ggml_backend_reg_t ggml_backend_cpu_reg(void)                                          { return disp().backend_cpu_reg(); }

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n)                      { disp().fp32_to_fp32(x, y, n); }
void ggml_cpu_fp32_to_i32 (const float * x, int32_t * y, int64_t n)                    { disp().fp32_to_i32(x, y, n); }
void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n)                { disp().fp32_to_fp16(x, y, n); }
void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n)                { disp().fp16_to_fp32(x, y, n); }
void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n)                { disp().fp32_to_bf16(x, y, n); }
void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n)                { disp().bf16_to_fp32(x, y, n); }

} // extern "C"
