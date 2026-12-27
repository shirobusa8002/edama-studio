// CPU kernels for MoE layers that stay in system RAM.
//
// Every expert is an `up` matrix (M rows x K) and a `down` matrix (K rows x M), stored in groups of 64 weights:
//   ternary  4 codes per byte, {0, 1, 2} -> {-1, 0, +1}, one FP16 scale per group
//   INT4     2 codes per byte, {0 .. 15} -> {-8 .. 7},   one BF16 scale per group
// For each token: out = sum over its top_k experts of weight * down(act(up(x))).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)) || (defined(_MSC_VER) && defined(__AVX2__))
#define EDAMA_AVX2 1
#else
#define EDAMA_AVX2 0
#endif

#if defined(_WIN32)
#define EDAMA_API __declspec(dllexport)
#else
#define EDAMA_API __attribute__((visibility("default")))
#endif

namespace {

constexpr int kGroup = 64;
constexpr int kTileRows = 16;
constexpr int kMaxGroups = 128;
constexpr int kMaxTopK = 32;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// Runs one job at a time on up to `size()` threads, the caller included. Workers spin briefly, then sleep.
class WorkerPool {
public:
    explicit WorkerPool(int threads) : slots_(static_cast<size_t>(std::max(1, threads))) {
        for (int id = 1; id < size(); ++id) {
            std::thread([this, id] { worker_loop(id); }).detach();
        }
    }

    int size() const { return static_cast<int>(slots_.size()); }

    template <class Fn>
    void run(int threads, Fn&& fn) {
        threads = std::clamp(threads, 1, size());
        if (threads == 1) {
            fn(0, 1);
            return;
        }
        using Closure = std::remove_reference_t<Fn>;
        std::lock_guard<std::mutex> one_job(job_mu_);
        job_ctx_ = const_cast<void*>(static_cast<const void*>(std::addressof(fn)));
        job_fn_ = [](void* ctx, int id, int total) { (*static_cast<Closure*>(ctx))(id, total); };
        job_threads_ = threads;
        remaining_.store(threads - 1, std::memory_order_relaxed);
        for (int id = 1; id < threads; ++id) {
            slots_[id].epoch.fetch_add(1, std::memory_order_seq_cst);
        }
        for (int id = 1; id < threads; ++id) {
            Slot& slot = slots_[id];
            if (slot.asleep.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lock(slot.mu);
                slot.cv.notify_one();
            }
        }
        fn(0, threads);
        for (int spin = 0; spin < kSpins; ++spin) {
            if (remaining_.load(std::memory_order_acquire) == 0) {
                return;
            }
            cpu_relax();
        }
        std::unique_lock<std::mutex> lock(done_mu_);
        caller_asleep_.store(true, std::memory_order_seq_cst);
        done_cv_.wait(lock, [this] { return remaining_.load(std::memory_order_seq_cst) == 0; });
        caller_asleep_.store(false, std::memory_order_relaxed);
    }

private:
    static constexpr int kSpins = 4096;

    struct alignas(64) Slot {
        std::atomic<uint64_t> epoch{0};
        std::atomic<bool> asleep{false};
        std::mutex mu;
        std::condition_variable cv;
    };

    void worker_loop(int id) {
        Slot& slot = slots_[id];
        for (uint64_t seen = 0;; ++seen) {
            const auto has_job = [&] { return slot.epoch.load(std::memory_order_seq_cst) != seen; };
            for (int spin = 0; spin < kSpins && !has_job(); ++spin) {
                cpu_relax();
            }
            if (!has_job()) {
                std::unique_lock<std::mutex> lock(slot.mu);
                slot.asleep.store(true, std::memory_order_seq_cst);
                slot.cv.wait(lock, has_job);
                slot.asleep.store(false, std::memory_order_relaxed);
            }
            job_fn_(job_ctx_, id, job_threads_);
            if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1 &&
                caller_asleep_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lock(done_mu_);
                done_cv_.notify_one();
            }
        }
    }

    std::vector<Slot> slots_;
    std::mutex job_mu_;
    void* job_ctx_ = nullptr;
    void (*job_fn_)(void*, int, int) = nullptr;
    int job_threads_ = 1;
    alignas(64) std::atomic<int> remaining_{0};
    std::atomic<bool> caller_asleep_{false};
    std::mutex done_mu_;
    std::condition_variable done_cv_;
};

int hardware_threads() {
    static const int n = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    return n;
}

WorkerPool& pool() {
    // Never destroyed: joining workers from a static destructor can deadlock at interpreter exit.
    static WorkerPool& instance = *new WorkerPool(std::min(hardware_threads(), 16));
    return instance;
}

// One or two tokens are limited by RAM bandwidth, so more than 8 threads only adds synchronisation.
int pick_threads(int requested, int tokens) {
    const int budget = requested > 0 ? requested : std::max(1, hardware_threads() / 2);
    const int useful = tokens <= 2 ? 8 : std::min(16, 8 + (tokens - 2) * 8 / 6);
    return std::clamp(std::min(budget, useful), 1, pool().size());
}

template <class Fn>
void parallel_chunks(int threads, int n, Fn&& fn) {
    pool().run(std::min(threads, n), [&](int id, int total) {
        const int begin = static_cast<int>(static_cast<int64_t>(n) * id / total);
        const int end = static_cast<int>(static_cast<int64_t>(n) * (id + 1) / total);
        if (begin < end) {
            fn(begin, end);
        }
    });
}

template <class Fn>
void parallel_tiles(int threads, int64_t n, Fn&& fn) {
    alignas(64) std::atomic<int64_t> next{0};
    const int64_t grain = std::clamp<int64_t>(n / (threads * 16), 1, 16);
    pool().run(threads, [&](int, int) {
        for (int64_t begin; (begin = next.fetch_add(grain, std::memory_order_relaxed)) < n;) {
            for (int64_t i = begin; i < std::min(begin + grain, n); ++i) {
                fn(i);
            }
        }
    });
}

class Scratch {
public:
    ~Scratch() { release(); }

    void reserve(size_t bytes) {
        used_ = 0;
        if (bytes > capacity_) {
            release();
            data_ = static_cast<char*>(::operator new(bytes, std::align_val_t{64}));
            capacity_ = bytes;
        }
    }

    template <class T>
    static size_t bytes_for(size_t count) {
        return (count * sizeof(T) + 63) & ~size_t{63};
    }

    template <class T>
    T* take(size_t count) {
        T* ptr = reinterpret_cast<T*>(data_ + used_);
        used_ += bytes_for<T>(count);
        return ptr;
    }

private:
    void release() {
        ::operator delete(data_, std::align_val_t{64});
        data_ = nullptr;
        capacity_ = 0;
    }

    char* data_ = nullptr;
    size_t capacity_ = 0;
    size_t used_ = 0;
};

Scratch& thread_scratch() {
    thread_local Scratch scratch;
    return scratch;
}

float fp16_to_f32(uint16_t h) {
    const int exponent = (h >> 10) & 0x1F;
    const float mantissa = static_cast<float>(h & 0x3FF);
    const float magnitude = exponent == 31 ? (mantissa != 0.0f ? NAN : INFINITY)
                            : exponent == 0 ? std::ldexp(mantissa, -24)
                                            : std::ldexp(mantissa + 1024.0f, exponent - 25);
    return (h & 0x8000) ? -magnitude : magnitude;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void load_fp16_scales(const uint16_t* src, int n, float* dst) {
    int i = 0;
#if EDAMA_AVX2
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = fp16_to_f32(src[i]);
    }
}

void load_bf16_scales(const uint16_t* src, int n, float* dst) {
    for (int i = 0; i < n; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

// An activation vector rearranged so that code plane `c` of a group is contiguous.
// `bias[g]` corrects for the -8 offset of unsigned INT4 codes, `gain` undoes the A8 quantisation.
template <class T>
struct Packed {
    T* data;
    float* bias;
    float* gain;

    const T* at(size_t row, int groups) const { return data + row * groups * kGroup; }
    const float* bias_at(size_t row, int groups) const { return bias + row * groups; }
};

template <int kPlanes, class T>
void pack_planes(const T* src, int groups, T* dst) {
    constexpr int kPer = kGroup / kPlanes;
    for (int g = 0; g < groups; ++g, src += kGroup, dst += kGroup) {
        for (int c = 0; c < kPlanes; ++c) {
            for (int i = 0; i < kPer; ++i) {
                dst[c * kPer + i] = src[i * kPlanes + c];
            }
        }
    }
}

#if EDAMA_AVX2
inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

inline __m256i widen_u8(const uint8_t* src) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src)));
}
#endif

inline float dot(const float* a, const float* b, int n) {
    float sum = 0.0f;
    int i = 0;
#if EDAMA_AVX2
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (; i + 32 <= n; i += 32) {
        for (int k = 0; k < 4; ++k) {
            acc[k] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8 * k), _mm256_loadu_ps(b + i + 8 * k), acc[k]);
        }
    }
    for (; i + 8 <= n; i += 8) {
        acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc[0]);
    }
    sum = hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
#endif
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// Each format provides `block<NR, NT>`: NR consecutive weight rows times NT activation vectors.
struct TernaryF32 {
    using Elem = float;
    static constexpr int kRowBytesPerGroup = 16;
    static constexpr bool kHasBias = false;

    static void load_scales(const uint16_t* src, int n, float* dst) { load_fp16_scales(src, n, dst); }

    static void pack(const float* x, int groups, float* dst, float*, float*) { pack_planes<4>(x, groups, dst); }

    template <int NR, int NT>
    static void block(const uint8_t* w, size_t stride, const float* sc, int groups, const float* const* x, float* const* out) {
#if EDAMA_AVX2
        // vpermilps reads the low 2 bits of each lane, so a scaled {-1, 0, +1} table replaces expand, convert and multiply.
        const __m256 table = _mm256_setr_ps(-1.0f, 0.0f, 1.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f);
        __m256 lo_acc[NR][NT];
        __m256 hi_acc[NR][NT];
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) {
                lo_acc[r][t] = hi_acc[r][t] = _mm256_setzero_ps();
            }
        }
        for (int g = 0; g < groups; ++g) {
            for (int r = 0; r < NR; ++r) {
                const __m256 scaled = _mm256_mul_ps(table, _mm256_set1_ps(sc[r * kMaxGroups + g]));
                __m256i lo = widen_u8(w + r * stride + g * 16);
                __m256i hi = widen_u8(w + r * stride + g * 16 + 8);
                for (int c = 0; c < 4; ++c) {
                    const __m256 w_lo = _mm256_permutevar_ps(scaled, lo);
                    const __m256 w_hi = _mm256_permutevar_ps(scaled, hi);
                    for (int t = 0; t < NT; ++t) {
                        const float* v = x[t] + g * kGroup + c * 16;
                        lo_acc[r][t] = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(v), lo_acc[r][t]);
                        hi_acc[r][t] = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(v + 8), hi_acc[r][t]);
                    }
                    lo = _mm256_srli_epi32(lo, 2);
                    hi = _mm256_srli_epi32(hi, 2);
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) {
                out[t][r] = hsum(_mm256_add_ps(lo_acc[r][t], hi_acc[r][t]));
            }
        }
#else
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) {
                float acc = 0.0f;
                for (int g = 0; g < groups; ++g) {
                    const uint8_t* codes = w + r * stride + g * 16;
                    const float* v = x[t] + g * kGroup;
                    float sum = 0.0f;
                    for (int c = 0; c < 4; ++c) {
                        for (int i = 0; i < 16; ++i) {
                            sum += static_cast<float>(((codes[i] >> (2 * c)) & 3) - 1) * v[c * 16 + i];
                        }
                    }
                    acc += sum * sc[r * kMaxGroups + g];
                }
                out[t][r] = acc;
            }
        }
#endif
    }
};

struct Int4F32 {
    using Elem = float;
    static constexpr int kRowBytesPerGroup = 32;
    static constexpr bool kHasBias = true;

    static void load_scales(const uint16_t* src, int n, float* dst) { load_bf16_scales(src, n, dst); }

    static void pack(const float* x, int groups, float* dst, float* bias, float*) {
        pack_planes<2>(x, groups, dst);
        for (int g = 0; g < groups; ++g) {
            float sum = 0.0f;
            for (int i = 0; i < kGroup; ++i) {
                sum += x[g * kGroup + i];
            }
            bias[g] = -8.0f * sum;
        }
    }

    template <int NR, int NT>
    static void block(const uint8_t* w, size_t stride, const float* sc, int groups, const float* const* x, float* const* out) {
#if EDAMA_AVX2
        const __m256i low = _mm256_set1_epi32(15);
        __m256 acc[NR][NT];
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) {
                acc[r][t] = _mm256_setzero_ps();
            }
        }
        for (int g = 0; g < groups; ++g) {
            for (int r = 0; r < NR; ++r) {
                __m256 sum[NT];
                for (int h = 0; h < 4; ++h) {
                    const __m256i codes = widen_u8(w + r * stride + g * 32 + h * 8);
                    const __m256 even = _mm256_cvtepi32_ps(_mm256_and_si256(codes, low));
                    const __m256 odd = _mm256_cvtepi32_ps(_mm256_srli_epi32(codes, 4));
                    for (int t = 0; t < NT; ++t) {
                        const float* v = x[t] + g * kGroup + h * 8;
                        const __m256 a = _mm256_loadu_ps(v);
                        sum[t] = h == 0 ? _mm256_mul_ps(even, a) : _mm256_fmadd_ps(even, a, sum[t]);
                        sum[t] = _mm256_fmadd_ps(odd, _mm256_loadu_ps(v + 32), sum[t]);
                    }
                }
                const __m256 scale = _mm256_set1_ps(sc[r * kMaxGroups + g]);
                for (int t = 0; t < NT; ++t) {
                    acc[r][t] = _mm256_fmadd_ps(sum[t], scale, acc[r][t]);
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) {
                out[t][r] = hsum(acc[r][t]);
            }
        }
#else
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) {
                float acc = 0.0f;
                for (int g = 0; g < groups; ++g) {
                    const uint8_t* codes = w + r * stride + g * 32;
                    const float* v = x[t] + g * kGroup;
                    float sum = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        sum += static_cast<float>(codes[i] & 15) * v[i] + static_cast<float>(codes[i] >> 4) * v[32 + i];
                    }
                    acc += sum * sc[r * kMaxGroups + g];
                }
                out[t][r] = acc;
            }
        }
#endif
    }
};

// W4A8 defines activations as per-token dynamic INT8, so the group sums are exact integer dot products.
struct Int4A8 {
    using Elem = int8_t;
    static constexpr int kRowBytesPerGroup = 32;
    static constexpr bool kHasBias = true;

    static void load_scales(const uint16_t* src, int n, float* dst) { load_bf16_scales(src, n, dst); }

    static void pack(const float* x, int groups, int8_t* dst, float* bias, float* gain) {
        const int n = groups * kGroup;
        float peak = 0.0f;
        for (int i = 0; i < n; ++i) {
            peak = std::max(peak, std::fabs(x[i]));
        }
        const float step = std::max(peak / 127.0f, 1e-12f);
        const float inverse = 1.0f / step;
        *gain = step;
        for (int g = 0; g < groups; ++g, x += kGroup, dst += kGroup) {
            int sum = 0;
            for (int i = 0; i < 32; ++i) {
                const int even = static_cast<int>(std::nearbyint(std::clamp(x[2 * i] * inverse, -127.0f, 127.0f)));
                const int odd = static_cast<int>(std::nearbyint(std::clamp(x[2 * i + 1] * inverse, -127.0f, 127.0f)));
                dst[i] = static_cast<int8_t>(even);
                dst[32 + i] = static_cast<int8_t>(odd);
                sum += even + odd;
            }
            bias[g] = -8.0f * static_cast<float>(sum);
        }
    }

    template <int NR, int NT>
    static void block(const uint8_t* w, size_t stride, const float* sc, int groups, const int8_t* const* x, float* const* out) {
#if EDAMA_AVX2
        const __m256i low = _mm256_set1_epi8(15);
        const __m256i ones = _mm256_set1_epi16(1);
        __m256 acc[NR][NT];
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) {
                acc[r][t] = _mm256_setzero_ps();
            }
        }
        for (int g = 0; g < groups; ++g) {
            for (int r = 0; r < NR; ++r) {
                const __m256i codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + r * stride + g * 32));
                const __m256i even = _mm256_and_si256(codes, low);
                const __m256i odd = _mm256_and_si256(_mm256_srli_epi16(codes, 4), low);
                const __m256 scale = _mm256_set1_ps(sc[r * kMaxGroups + g]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i* v = reinterpret_cast<const __m256i*>(x[t] + g * kGroup);
                    // |pair sum| <= 2 * 2 * 15 * 127, far from the 16-bit limit.
                    const __m256i pairs = _mm256_add_epi16(
                        _mm256_maddubs_epi16(even, _mm256_loadu_si256(v)),
                        _mm256_maddubs_epi16(odd, _mm256_loadu_si256(v + 1)));
                    acc[r][t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones)), scale, acc[r][t]);
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) {
                out[t][r] = hsum(acc[r][t]);
            }
        }
#else
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) {
                float acc = 0.0f;
                for (int g = 0; g < groups; ++g) {
                    const uint8_t* codes = w + r * stride + g * 32;
                    const int8_t* v = x[t] + g * kGroup;
                    int sum = 0;
                    for (int i = 0; i < 32; ++i) {
                        sum += (codes[i] & 15) * v[i] + (codes[i] >> 4) * v[32 + i];
                    }
                    acc += static_cast<float>(sum) * sc[r * kMaxGroups + g];
                }
                out[t][r] = acc;
            }
        }
#endif
    }
};

struct Matrices {
    const uint8_t* codes;
    const uint16_t* scales;
};

// Multiplies kTileRows weight rows with `tokens` activation vectors; out[t][r] receives row r of token t.
template <class Format>
void multiply_tile(
    const uint8_t* w, const uint16_t* scales, int groups,
    const typename Format::Elem* const* x, const float* const* bias, const float* gain, int tokens, float* const* out
) {
    alignas(64) float sc[kTileRows * kMaxGroups];
    for (int r = 0; r < kTileRows; ++r) {
        Format::load_scales(scales + static_cast<size_t>(r) * groups, groups, sc + r * kMaxGroups);
    }
    const size_t stride = static_cast<size_t>(groups) * Format::kRowBytesPerGroup;
    const auto sweep = [&](auto rows, auto width, int t) {
        constexpr int NR = decltype(rows)::value;
        constexpr int NT = decltype(width)::value;
        float* dst[NT];
        for (int r = 0; r < kTileRows; r += NR) {
            for (int i = 0; i < NT; ++i) {
                dst[i] = out[t + i] + r;
            }
            Format::template block<NR, NT>(w + r * stride, stride, sc + r * kMaxGroups, groups, x + t, dst);
        }
    };
    using std::integral_constant;
    int t = 0;
    for (; t + 4 <= tokens; t += 4) {
        sweep(integral_constant<int, 1>{}, integral_constant<int, 4>{}, t);
    }
    for (; t + 2 <= tokens; t += 2) {
        sweep(integral_constant<int, 2>{}, integral_constant<int, 2>{}, t);
    }
    for (; t < tokens; ++t) {
        sweep(integral_constant<int, 4>{}, integral_constant<int, 1>{}, t);
    }
    if (Format::kHasBias) {
        for (int i = 0; i < tokens; ++i) {
            for (int r = 0; r < kTileRows; ++r) {
                out[i][r] = (out[i][r] + dot(sc + r * kMaxGroups, bias[i], groups)) * (gain != nullptr ? gain[i] : 1.0f);
            }
        }
    }
}

void activate(float* v, int n, bool relu2) {
    if (relu2) {
        for (int i = 0; i < n; ++i) {
            const float u = std::max(v[i], 0.0f);
            v[i] = u * u;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            v[i] = v[i] / (1.0f + std::exp(-v[i]));
        }
    }
}

struct Route {
    int expert;
    int token;
    float weight;
};

struct Run {
    int expert;
    int first;
    int count;
};

template <class Format>
void moe_forward(
    const float* x, const int32_t* top_k_idx, const float* top_k_w, Matrices up, Matrices down, float* out,
    int T, int K, int M, int E, int top_k, bool relu2, int requested_threads
) {
    using Elem = typename Format::Elem;
    std::memset(out, 0, static_cast<size_t>(T) * K * sizeof(float));
    const int gk = K / kGroup;
    const int gm = M / kGroup;
    const size_t slots = static_cast<size_t>(T) * top_k;

    Scratch& scratch = thread_scratch();
    scratch.reserve(
        Scratch::bytes_for<Route>(slots) + Scratch::bytes_for<Run>(slots) +
        Scratch::bytes_for<Elem>(static_cast<size_t>(T) * K) + Scratch::bytes_for<float>(static_cast<size_t>(T) * (gk + 1)) +
        Scratch::bytes_for<float>(slots * M) + Scratch::bytes_for<Elem>(slots * M) + Scratch::bytes_for<float>(slots * (gm + 1)) +
        Scratch::bytes_for<float>(slots * K) + 2 * 64);

    Route* routes = scratch.take<Route>(slots);
    int S = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int e = top_k_idx[t * top_k + k];
            if (e >= 0 && e < E) {
                routes[S++] = Route{e, t, top_k_w[t * top_k + k]};
            }
        }
    }
    if (S == 0) {
        return;
    }
    std::stable_sort(routes, routes + S, [](const Route& a, const Route& b) { return a.expert < b.expert; });
    Run* runs = scratch.take<Run>(slots);
    int n_runs = 0;
    for (int s = 0; s < S; ++s) {
        if (s == 0 || routes[s].expert != routes[s - 1].expert) {
            runs[n_runs++] = Run{routes[s].expert, s, 0};
        }
        ++runs[n_runs - 1].count;
    }

    const int threads = pick_threads(requested_threads, T);
    const Packed<Elem> px{scratch.take<Elem>(static_cast<size_t>(T) * K), scratch.take<float>(static_cast<size_t>(T) * gk),
                          scratch.take<float>(static_cast<size_t>(T))};
    float* hidden = scratch.take<float>(static_cast<size_t>(S) * M);
    const Packed<Elem> ph{scratch.take<Elem>(static_cast<size_t>(S) * M), scratch.take<float>(static_cast<size_t>(S) * gm),
                          scratch.take<float>(static_cast<size_t>(S))};
    float* y = scratch.take<float>(static_cast<size_t>(S) * K);

    const auto pack_rows = [&](const float* src, int width, int groups, const Packed<Elem>& dst, int rows) {
        parallel_chunks(rows >= 16 ? threads : 1, rows, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                Format::pack(src + static_cast<size_t>(i) * width, groups, dst.data + static_cast<size_t>(i) * width,
                             dst.bias + static_cast<size_t>(i) * groups, dst.gain + i);
            }
        });
    };
    constexpr int kTokenChunk = 16;
    const auto multiply = [&](Matrices m, int rows, int groups, const Packed<Elem>& in, bool by_token, float* dst, bool act) {
        const int tiles = rows / kTileRows;
        parallel_tiles(threads, static_cast<int64_t>(n_runs) * tiles, [&](int64_t i) {
            const Run& run = runs[i / tiles];
            const size_t row = static_cast<size_t>(i % tiles) * kTileRows;
            const size_t base = (static_cast<size_t>(run.expert) * rows + row) * groups;
            for (int done = 0; done < run.count; done += kTokenChunk) {
                const int n = std::min(kTokenChunk, run.count - done);
                const Elem* vec[kTokenChunk];
                const float* bias[kTokenChunk];
                float gain[kTokenChunk];
                float* to[kTokenChunk];
                for (int j = 0; j < n; ++j) {
                    const size_t s = static_cast<size_t>(run.first) + done + j;
                    const size_t src = by_token ? static_cast<size_t>(routes[s].token) : s;
                    vec[j] = in.at(src, groups);
                    bias[j] = in.bias_at(src, groups);
                    gain[j] = in.gain[src];
                    to[j] = dst + s * rows + row;
                }
                multiply_tile<Format>(m.codes + base * Format::kRowBytesPerGroup, m.scales + base, groups, vec, bias,
                                      std::is_same<Elem, int8_t>::value ? gain : nullptr, n, to);
                if (act) {
                    for (int j = 0; j < n; ++j) {
                        activate(to[j], kTileRows, relu2);
                    }
                }
            }
        });
    };

    pack_rows(x, K, gk, px, T);
    multiply(up, M, gk, px, true, hidden, true);
    pack_rows(hidden, M, gm, ph, S);
    multiply(down, K, gm, ph, false, y, false);

    parallel_chunks(S >= 64 ? threads : 1, gk, [&](int begin, int end) {
        for (int s = 0; s < S; ++s) {
            const float weight = routes[s].weight;
            const float* src = y + static_cast<size_t>(s) * K;
            float* dst = out + static_cast<size_t>(routes[s].token) * K;
            for (int k = begin * kGroup; k < end * kGroup; ++k) {
                dst[k] += src[k] * weight;
            }
        }
    });
}

// Keeps the top_k experts by score + bias, weighted by their plain score.
void select_experts(const float* scores, const float* bias, int E, int top_k, bool normalize, float scale, int32_t* idx, float* w) {
    float best[kMaxTopK];
    std::fill_n(best, top_k, -INFINITY);
    std::fill_n(idx, top_k, 0);
    std::fill_n(w, top_k, 0.0f);
    for (int e = 0; e < E; ++e) {
        const float choice = scores[e] + bias[e];
        if (!(choice > best[top_k - 1])) {
            continue;
        }
        int k = top_k - 1;
        for (; k > 0 && choice > best[k - 1]; --k) {
            best[k] = best[k - 1];
            idx[k] = idx[k - 1];
            w[k] = w[k - 1];
        }
        best[k] = choice;
        idx[k] = e;
        w[k] = scores[e];
    }
    float total = normalize ? 1e-20f : 1.0f;
    for (int k = 0; normalize && k < top_k; ++k) {
        total += w[k];
    }
    for (int k = 0; k < top_k; ++k) {
        w[k] = w[k] / total * scale;
    }
}

bool supported(int T, int K, int M, int E, int top_k) {
    return T > 0 && E > 0 && top_k > 0 && K > 0 && M > 0 && K % kGroup == 0 && M % kGroup == 0 &&
           K / kGroup <= kMaxGroups && M / kGroup <= kMaxGroups;
}

}  // namespace

extern "C" {

// Bit 0: worker pool, bit 1: AVX2+FMA, bit 2: Rust build.
EDAMA_API int32_t edama_cpu_moe_backend_info(void) {
    return 1 | (EDAMA_AVX2 ? 2 : 0);
}

// The model's router for a single expert group: scores are sigmoid(gate * x).
EDAMA_API void edama_cpu_moe_route_f32(
    const float* x, const float* gate, const float* bias, int32_t T, int32_t K, int32_t E, int32_t top_k,
    int32_t normalize, float scale, int32_t* out_idx, float* out_w, int32_t num_threads
) {
    if (T <= 0 || K <= 0 || top_k <= 0 || top_k > kMaxTopK || E < top_k) {
        return;
    }
    Scratch& scratch = thread_scratch();
    scratch.reserve(Scratch::bytes_for<float>(static_cast<size_t>(T) * E));
    float* scores = scratch.take<float>(static_cast<size_t>(T) * E);
    parallel_chunks(pick_threads(num_threads, T), T * E, [&](int begin, int end) {
        for (int i = begin; i < end; ++i) {
            const float logit = dot(x + static_cast<size_t>(i / E) * K, gate + static_cast<size_t>(i % E) * K, K);
            scores[i] = 1.0f / (1.0f + std::exp(-logit));
        }
    });
    for (int t = 0; t < T; ++t) {
        const size_t at = static_cast<size_t>(t) * top_k;
        select_experts(scores + static_cast<size_t>(t) * E, bias, E, top_k, normalize != 0, scale, out_idx + at, out_w + at);
    }
}

EDAMA_API void edama_cpu_moe_ternary_f32(
    const float* x, const int32_t* top_k_idx, const float* top_k_w,
    const uint8_t* up_q2, const uint16_t* up_scales_fp16, const uint8_t* down_q2, const uint16_t* down_scales_fp16,
    float* out, int32_t T, int32_t K, int32_t M, int32_t E, int32_t top_k, int32_t is_relu2, int32_t num_threads
) {
    if (supported(T, K, M, E, top_k)) {
        moe_forward<TernaryF32>(x, top_k_idx, top_k_w, {up_q2, up_scales_fp16}, {down_q2, down_scales_fp16}, out,
                                T, K, M, E, top_k, is_relu2 != 0, num_threads);
    }
}

EDAMA_API void edama_cpu_moe_int4_f32(
    const float* x, const int32_t* top_k_idx, const float* top_k_w,
    const uint8_t* up_packed, const uint16_t* up_scales_bf16, const uint8_t* down_packed, const uint16_t* down_scales_bf16,
    float* out, int32_t T, int32_t K, int32_t M, int32_t E, int32_t top_k, int32_t is_relu2, int32_t is_w4a8,
    int32_t num_threads
) {
    if (supported(T, K, M, E, top_k)) {
        const auto forward = is_w4a8 != 0 ? moe_forward<Int4A8> : moe_forward<Int4F32>;
        forward(x, top_k_idx, top_k_w, {up_packed, up_scales_bf16}, {down_packed, down_scales_bf16}, out,
                T, K, M, E, top_k, is_relu2 != 0, num_threads);
    }
}

}  // extern "C"
