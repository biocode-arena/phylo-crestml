#pragma once

#include "alignment.hpp"
#include "models.hpp"
#include "tree.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <omp.h>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace crestml {

inline constexpr float SCALE_THRESH = 2.3283064365386963e-10f; // 2^-32
inline constexpr float SCALE_MULT   = 4294967296.0f;           // 2^+32
inline constexpr double LOG_SCALE_UNIT = -32.0 * 0.69314718055994530941723212145818;

struct CLVBuf {
    std::vector<float> clv;         // size: n_patterns * 4 * n_states
    std::vector<int32_t> scale_exp; // size: n_patterns
    std::vector<uint64_t> gap_bits; // size: n_words

    void allocate(int n_patterns, int n_words, int n_states) {
        clv.assign(static_cast<size_t>(n_patterns) * 4 * n_states, 0.0f);
        scale_exp.assign(n_patterns, 0);
        gap_bits.assign(n_words, ~0ULL);
    }
};

class LikelihoodEngine {
public:
    const Alignment& aln;
    SubstModel model;
    int n_threads = 1;

    // Cache of CLVs for internal nodes (node id u in [N .. 2N-3] -> index u - N)
    int max_slots = 0;
    std::vector<CLVBuf> pool;
    std::vector<int> node_slot;     // size N-2: slot index in pool, or -1
    std::vector<int> slot_owner;    // size max_slots: internal node idx (u - N), or -1
    std::vector<int> clv_out_edge;  // size N-2: edge id across which node's CLV points, or -1
    int clock_hand = 0;

    // Scratch buffers for NNI / SPR / parallel threads
    std::vector<CLVBuf> scratch;

    // Eigenspace dot-product workspace for Newton-Raphson branch optimization
    std::vector<double> eig_flat_A;       // active_count * 4 * n_states
    std::vector<double> eig_active_wt;    // active_count
    std::vector<int> eig_pats;            // active pattern indices

    size_t bytes_per_clv_buf() const noexcept {
        return static_cast<size_t>(aln.n_patterns) * (4 * aln.n_states * sizeof(float) + sizeof(int32_t))
             + static_cast<size_t>(aln.n_words) * sizeof(uint64_t);
    }

    bool is_site_parallel() const noexcept {
        return (n_threads > 1) && ((aln.is_protein && aln.n_words >= 16) || (!aln.is_protein && aln.n_words >= 64));
    }

    LikelihoodEngine(const Alignment& a, const SubstModel& m, int threads)
        : aln(a), model(m), n_threads(std::max(1, threads)) {
        int n_int = std::max(0, aln.n_taxa - 2);
        size_t bytes_per_buf = bytes_per_clv_buf();
        // Cap node CLV pool at 42 GiB so peak RAM stays safely below 64 GiB on any dataset
        const size_t max_pool_bytes = 42ULL * 1024ULL * 1024ULL * 1024ULL;
        size_t allowed = (bytes_per_buf > 0) ? std::max<size_t>(64, max_pool_bytes / bytes_per_buf) : static_cast<size_t>(n_int);
        max_slots = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_int), allowed));

        pool.resize(max_slots);
        for (int i = 0; i < max_slots; ++i) {
            pool[i].allocate(aln.n_patterns, aln.n_words, aln.n_states);
        }
        node_slot.assign(n_int, -1);
        slot_owner.assign(max_slots, -1);
        clv_out_edge.assign(n_int, -1);

        int n_scratch = 8 + 3 * n_threads;
        scratch.resize(n_scratch);
        for (int i = 0; i < n_scratch; ++i) {
            scratch[i].allocate(aln.n_patterns, aln.n_words, aln.n_states);
        }
    }

    void invalidate_all() noexcept {
        std::fill(clv_out_edge.begin(), clv_out_edge.end(), -1);
    }

    inline void invalidate_node(int u) noexcept {
        if (u >= aln.n_taxa) {
            clv_out_edge[u - aln.n_taxa] = -1;
        }
    }

    void set_model(const SubstModel& m) {
        model = m;
        invalidate_all();
    }

    CLVBuf& acquire_node_buf(int u_int) {
        int s = node_slot[u_int];
        if (s != -1) return pool[s];
        // Find free or clock-evict a slot
        s = clock_hand;
        clock_hand = (clock_hand + 1) % max_slots;
        int prev = slot_owner[s];
        if (prev != -1) {
            node_slot[prev] = -1;
            clv_out_edge[prev] = -1;
        }
        slot_owner[s] = u_int;
        node_slot[u_int] = s;
        return pool[s];
    }

    // Ensure and return CLV of subtree at node u pointing across out_edge (nullptr if u is a leaf)
    const CLVBuf* ensure_clv(const Tree& tree, int u, int out_edge) {
        const int N = aln.n_taxa;
        if (u < N) return nullptr;
        int u_int = u - N;
        if (clv_out_edge[u_int] == out_edge && node_slot[u_int] != -1) {
            return &pool[node_slot[u_int]];
        }

        struct StackItem {
            int node;
            int out_e;
            bool children_ready;
        };
        thread_local std::vector<StackItem> st;
        st.clear();
        st.push_back({u, out_edge, false});

        while (!st.empty()) {
            StackItem cur = st.back();
            int x = cur.node;
            int x_int = x - N;
            if (clv_out_edge[x_int] == cur.out_e && node_slot[x_int] != -1) {
                st.pop_back();
                continue;
            }
            // Identify the 2 child neighbors excluding out_e
            Adj ch[2];
            int cnt = 0;
            for (int i = 0; i < 3; ++i) {
                if (tree.adj[x][i].edge != cur.out_e) {
                    ch[cnt++] = tree.adj[x][i];
                }
            }
            if (!cur.children_ready) {
                st.back().children_ready = true;
                for (int k = 0; k < 2; ++k) {
                    int c = ch[k].to;
                    int ce = ch[k].edge;
                    if (c >= N) {
                        int c_int = c - N;
                        if (clv_out_edge[c_int] != ce || node_slot[c_int] == -1) {
                            st.push_back({c, ce, false});
                        }
                    }
                }
            } else {
                st.pop_back();
                const CLVBuf* b0 = (ch[0].to >= N) ? &pool[node_slot[ch[0].to - N]] : nullptr;
                const CLVBuf* b1 = (ch[1].to >= N) ? &pool[node_slot[ch[1].to - N]] : nullptr;
                CLVBuf& dst = acquire_node_buf(x_int);
                compute_clv(dst, ch[0].to, tree.edges[ch[0].edge].len, b0,
                                 ch[1].to, tree.edges[ch[1].edge].len, b1, true);
                clv_out_edge[x_int] = cur.out_e;
            }
        }
        return &pool[node_slot[u_int]];
    }

    // Helper: fill a single site's 4*S entries from a tip state code (not GAP_STATE) using P[4][20][20]
    static inline void tip_site_vec_dna(uint8_t code, const float P[4][20][20], float out[16]) noexcept {
        if (code < 4) {
            for (int k = 0; k < 4; ++k) {
                out[k * 4 + 0] = P[k][0][code];
                out[k * 4 + 1] = P[k][1][code];
                out[k * 4 + 2] = P[k][2][code];
                out[k * 4 + 3] = P[k][3][code];
            }
        } else {
            uint32_t mask = Alignment::ambiguity_mask(false, code);
            for (int k = 0; k < 4; ++k) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    if (mask & (1u << j)) {
                        s0 += P[k][0][j];
                        s1 += P[k][1][j];
                        s2 += P[k][2][j];
                        s3 += P[k][3][j];
                    }
                }
                out[k * 4 + 0] = s0;
                out[k * 4 + 1] = s1;
                out[k * 4 + 2] = s2;
                out[k * 4 + 3] = s3;
            }
        }
    }

    static inline void inner_site_vec_dna(const float* __restrict L, const float PT[4][20][20], float out[16]) noexcept {
#ifdef __AVX2__
        // Pack rates (0,1) in ymm0 and rates (2,3) in ymm1!
        __m256 l01 = _mm256_loadu_ps(L);       // [L00..L03, L10..L13]
        __m256 l23 = _mm256_loadu_ps(L + 8);   // [L20..L23, L30..L33]

        auto load_pt_pair = [&](int rA, int rB, int j) -> __m256 {
            __m128 lo = _mm_loadu_ps(PT[rA][j]);
            __m128 hi = _mm_loadu_ps(PT[rB][j]);
            return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
        };

        __m256 v01 = _mm256_mul_ps(_mm256_permute_ps(l01, 0x00), load_pt_pair(0, 1, 0));
        __m256 v23 = _mm256_mul_ps(_mm256_permute_ps(l23, 0x00), load_pt_pair(2, 3, 0));

        v01 = _mm256_fmadd_ps(_mm256_permute_ps(l01, 0x55), load_pt_pair(0, 1, 1), v01);
        v23 = _mm256_fmadd_ps(_mm256_permute_ps(l23, 0x55), load_pt_pair(2, 3, 1), v23);

        v01 = _mm256_fmadd_ps(_mm256_permute_ps(l01, 0xAA), load_pt_pair(0, 1, 2), v01);
        v23 = _mm256_fmadd_ps(_mm256_permute_ps(l23, 0xAA), load_pt_pair(2, 3, 2), v23);

        v01 = _mm256_fmadd_ps(_mm256_permute_ps(l01, 0xFF), load_pt_pair(0, 1, 3), v01);
        v23 = _mm256_fmadd_ps(_mm256_permute_ps(l23, 0xFF), load_pt_pair(2, 3, 3), v23);

        _mm256_storeu_ps(out, v01);
        _mm256_storeu_ps(out + 8, v23);
#else
        for (int k = 0; k < 4; ++k) {
            const float* lk = L + k * 4;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int j = 0; j < 4; ++j) {
                float lj = lk[j];
                s0 += lj * PT[k][j][0];
                s1 += lj * PT[k][j][1];
                s2 += lj * PT[k][j][2];
                s3 += lj * PT[k][j][3];
            }
            out[k * 4 + 0] = s0;
            out[k * 4 + 1] = s1;
            out[k * 4 + 2] = s2;
            out[k * 4 + 3] = s3;
        }
#endif
    }

    static inline void tip_site_vec_aa(uint8_t code, const float P_col[4][20][20], float out[80]) noexcept {
        // Note: P_col is PT! Because PT[k][state][i] == P[k][i][state], contiguous in i = 0..19!!
        if (code < 20) {
            for (int k = 0; k < 4; ++k) {
                std::memcpy(out + k * 20, P_col[k][code], 20 * sizeof(float));
            }
        } else {
            uint32_t mask = Alignment::ambiguity_mask(true, code);
            for (int k = 0; k < 4; ++k) {
                float* dst = out + k * 20;
                std::memset(dst, 0, 20 * sizeof(float));
                for (int j = 0; j < 20; ++j) {
                    if (mask & (1u << j)) {
                        const float* col = P_col[k][j];
                        for (int i = 0; i < 20; ++i) dst[i] += col[i];
                    }
                }
            }
        }
    }

    static inline void inner_site_vec_aa(const float* __restrict L, const float PT[4][20][20], float out[80]) noexcept {
#ifdef __AVX2__
        for (int k = 0; k < 4; ++k) {
            const float* lk = L + k * 20;
            float l0 = lk[0];
            __m256 b0 = _mm256_set1_ps(l0);
            __m256 v0 = _mm256_mul_ps(b0, _mm256_loadu_ps(PT[k][0]));
            __m256 v1 = _mm256_mul_ps(b0, _mm256_loadu_ps(PT[k][0] + 8));
            __m128 v2 = _mm_mul_ps(_mm_set1_ps(l0), _mm_loadu_ps(PT[k][0] + 16));

            for (int j = 1; j < 20; ++j) {
                float lj = lk[j];
                __m256 bj = _mm256_set1_ps(lj);
                const float* row = PT[k][j];
                v0 = _mm256_fmadd_ps(bj, _mm256_loadu_ps(row), v0);
                v1 = _mm256_fmadd_ps(bj, _mm256_loadu_ps(row + 8), v1);
                v2 = _mm_fmadd_ps(_mm_set1_ps(lj), _mm_loadu_ps(row + 16), v2);
            }
            float* dst = out + k * 20;
            _mm256_storeu_ps(dst, v0);
            _mm256_storeu_ps(dst + 8, v1);
            _mm_storeu_ps(dst + 16, v2);
        }
#else
        for (int k = 0; k < 4; ++k) {
            const float* lk = L + k * 20;
            float* dst = out + k * 20;
            std::memset(dst, 0, 20 * sizeof(float));
            for (int j = 0; j < 20; ++j) {
                float lj = lk[j];
                const float* row = PT[k][j];
                for (int i = 0; i < 20; ++i) dst[i] += lj * row[i];
            }
        }
#endif
    }

    // Compute CLV in dst from child 1 (c1, t1, b1) and child 2 (c2, t2, b2)
    void compute_clv(CLVBuf& dst, int c1, double t1, const CLVBuf* b1,
                     int c2, double t2, const CLVBuf* b2, bool allow_omp) const {
        // Canonicalize so if only one is a tip, c1 is the tip
        if (c1 >= aln.n_taxa && c2 < aln.n_taxa) {
            std::swap(c1, c2);
            std::swap(t1, t2);
            std::swap(b1, b2);
        }

        alignas(32) float P1[4][20][20], PT1[4][20][20];
        alignas(32) float P2[4][20][20], PT2[4][20][20];
        model.compute_P_all_rates(t1, P1, PT1);
        model.compute_P_all_rates(t2, P2, PT2);

        const int N = aln.n_taxa;
        const int P = aln.n_patterns;
        const int W = aln.n_words;
        const bool tip1 = (c1 < N);
        const bool tip2 = (c2 < N);

        const uint64_t* g1_arr = tip1 ? &aln.tip_gap_bits[static_cast<size_t>(c1) * W] : b1->gap_bits.data();
        const uint64_t* g2_arr = tip2 ? &aln.tip_gap_bits[static_cast<size_t>(c2) * W] : b2->gap_bits.data();
        const uint8_t* s1_arr  = tip1 ? &aln.tip_states[static_cast<size_t>(c1) * P] : nullptr;
        const uint8_t* s2_arr  = tip2 ? &aln.tip_states[static_cast<size_t>(c2) * P] : nullptr;

        const bool run_parallel = allow_omp && is_site_parallel() && !omp_in_parallel();

        if (!aln.is_protein) {
            #pragma omp parallel for schedule(static) num_threads(n_threads) if (run_parallel)
            for (int w = 0; w < W; ++w) {
                uint64_t g1 = g1_arr[w];
                uint64_t g2 = g2_arr[w];
                uint64_t gout = g1 & g2;
                dst.gap_bits[w] = gout;
                if (gout == ~0ULL) continue;

                uint64_t active = ~gout;
                int base_p = w << 6;
                alignas(32) float v1[16], v2[16];

                while (active) {
                    int bit = __builtin_ctzll(active);
                    active &= (active - 1);
                    int p = base_p + bit;
                    bool is_g1 = (g1 >> bit) & 1ULL;
                    bool is_g2 = (g2 >> bit) & 1ULL;

                    float* out_p = &dst.clv[static_cast<size_t>(p) * 16];
                    int32_t exp_sum = 0;

                    if (is_g1) {
                        if (tip2) {
                            tip_site_vec_dna(s2_arr[p], P2, out_p);
                        } else {
                            inner_site_vec_dna(&b2->clv[static_cast<size_t>(p) * 16], PT2, out_p);
                            exp_sum = b2->scale_exp[p];
                        }
                    } else if (is_g2) {
                        if (tip1) {
                            tip_site_vec_dna(s1_arr[p], P1, out_p);
                        } else {
                            inner_site_vec_dna(&b1->clv[static_cast<size_t>(p) * 16], PT1, out_p);
                            exp_sum = b1->scale_exp[p];
                        }
                    } else {
                        if (tip1) tip_site_vec_dna(s1_arr[p], P1, v1);
                        else {
                            inner_site_vec_dna(&b1->clv[static_cast<size_t>(p) * 16], PT1, v1);
                            exp_sum += b1->scale_exp[p];
                        }
                        if (tip2) tip_site_vec_dna(s2_arr[p], P2, v2);
                        else {
                            inner_site_vec_dna(&b2->clv[static_cast<size_t>(p) * 16], PT2, v2);
                            exp_sum += b2->scale_exp[p];
                        }
                        for (int idx = 0; idx < 16; ++idx) out_p[idx] = v1[idx] * v2[idx];
                    }

                    float mx = 0.0f;
                    for (int idx = 0; idx < 16; ++idx) if (out_p[idx] > mx) mx = out_p[idx];
                    while (mx < SCALE_THRESH && mx > 0.0f) {
                        for (int idx = 0; idx < 16; ++idx) out_p[idx] *= SCALE_MULT;
                        mx *= SCALE_MULT;
                        ++exp_sum;
                    }
                    dst.scale_exp[p] = exp_sum;
                }
            }
        } else {
            #pragma omp parallel for schedule(static) num_threads(n_threads) if (run_parallel)
            for (int w = 0; w < W; ++w) {
                uint64_t g1 = g1_arr[w];
                uint64_t g2 = g2_arr[w];
                uint64_t gout = g1 & g2;
                dst.gap_bits[w] = gout;
                if (gout == ~0ULL) continue;

                uint64_t active = ~gout;
                int base_p = w << 6;
                alignas(32) float v1[80], v2[80];

                while (active) {
                    int bit = __builtin_ctzll(active);
                    active &= (active - 1);
                    int p = base_p + bit;
                    bool is_g1 = (g1 >> bit) & 1ULL;
                    bool is_g2 = (g2 >> bit) & 1ULL;

                    float* out_p = &dst.clv[static_cast<size_t>(p) * 80];
                    int32_t exp_sum = 0;

                    if (is_g1) {
                        if (tip2) {
                            tip_site_vec_aa(s2_arr[p], PT2, out_p);
                        } else {
                            inner_site_vec_aa(&b2->clv[static_cast<size_t>(p) * 80], PT2, out_p);
                            exp_sum = b2->scale_exp[p];
                        }
                    } else if (is_g2) {
                        if (tip1) {
                            tip_site_vec_aa(s1_arr[p], PT1, out_p);
                        } else {
                            inner_site_vec_aa(&b1->clv[static_cast<size_t>(p) * 80], PT1, out_p);
                            exp_sum = b1->scale_exp[p];
                        }
                    } else {
                        if (tip1) tip_site_vec_aa(s1_arr[p], PT1, v1);
                        else {
                            inner_site_vec_aa(&b1->clv[static_cast<size_t>(p) * 80], PT1, v1);
                            exp_sum += b1->scale_exp[p];
                        }
                        if (tip2) tip_site_vec_aa(s2_arr[p], PT2, v2);
                        else {
                            inner_site_vec_aa(&b2->clv[static_cast<size_t>(p) * 80], PT2, v2);
                            exp_sum += b2->scale_exp[p];
                        }
                        for (int idx = 0; idx < 80; ++idx) out_p[idx] = v1[idx] * v2[idx];
                    }

                    float mx = 0.0f;
                    for (int idx = 0; idx < 80; ++idx) if (out_p[idx] > mx) mx = out_p[idx];
                    while (mx < SCALE_THRESH && mx > 0.0f) {
                        for (int idx = 0; idx < 80; ++idx) out_p[idx] *= SCALE_MULT;
                        mx *= SCALE_MULT;
                        ++exp_sum;
                    }
                    dst.scale_exp[p] = exp_sum;
                }
            }
        }
    }

    // Single-point exact log-likelihood evaluation across edge (u, v) of length t (1 mat-vec, zero alloc)
    double eval_edge_lnL(int u, const CLVBuf* bu, int v, const CLVBuf* bv, double t, bool allow_omp = true) const {
        if (u >= aln.n_taxa && v < aln.n_taxa) {
            std::swap(u, v);
            std::swap(bu, bv);
        }
        alignas(32) float P_f[4][20][20], PT_f[4][20][20];
        model.compute_P_all_rates(t, P_f, PT_f);

        const int N = aln.n_taxa;
        const int S = model.n_states;
        const int P = aln.n_patterns;
        const int W = aln.n_words;
        const bool tip_u = (u < N);
        const bool tip_v = (v < N);

        const uint64_t* gu_arr = tip_u ? &aln.tip_gap_bits[static_cast<size_t>(u) * W] : bu->gap_bits.data();
        const uint64_t* gv_arr = tip_v ? &aln.tip_gap_bits[static_cast<size_t>(v) * W] : bv->gap_bits.data();
        const uint8_t* su_arr  = tip_u ? &aln.tip_states[static_cast<size_t>(u) * P] : nullptr;
        const uint8_t* sv_arr  = tip_v ? &aln.tip_states[static_cast<size_t>(v) * P] : nullptr;

        const bool run_parallel = allow_omp && is_site_parallel() && !omp_in_parallel();
        double total_lnL = 0.0;

        #pragma omp parallel for reduction(+:total_lnL) schedule(static) num_threads(n_threads) if (run_parallel)
        for (int w = 0; w < W; ++w) {
            uint64_t gu = gu_arr[w];
            uint64_t gv = gv_arr[w];
            uint64_t active = ~(gu & gv);
            if (!active) continue;

            int base_p = w << 6;
            alignas(32) float pv[80];

            while (active) {
                int bit = __builtin_ctzll(active);
                active &= (active - 1);
                int p = base_p + bit;
                bool is_gu = (gu >> bit) & 1ULL;
                bool is_gv = (gv >> bit) & 1ULL;

                double site_l = 0.0;
                int32_t exp_s = 0;

                if (is_gu) {
                    // u is gap -> sum_j pi_j L_v(j)
                    if (tip_v) {
                        uint8_t c = sv_arr[p];
                        if (c < S) site_l = model.pi[c];
                        else {
                            uint32_t m = Alignment::ambiguity_mask(aln.is_protein, c);
                            for (int j = 0; j < S; ++j) if (m & (1u << j)) site_l += model.pi[j];
                        }
                    } else {
                        const float* lv = &bv->clv[static_cast<size_t>(p) * 4 * S];
                        exp_s = bv->scale_exp[p];
                        for (int j = 0; j < S; ++j) {
                            double sum_k = static_cast<double>(lv[0 * S + j]) + lv[1 * S + j]
                                         + lv[2 * S + j] + lv[3 * S + j];
                            site_l += model.pi[j] * sum_k;
                        }
                        site_l *= 0.25;
                    }
                } else if (is_gv) {
                    // v is gap -> sum_i pi_i L_u(i)
                    if (tip_u) {
                        uint8_t c = su_arr[p];
                        if (c < S) site_l = model.pi[c];
                        else {
                            uint32_t m = Alignment::ambiguity_mask(aln.is_protein, c);
                            for (int i = 0; i < S; ++i) if (m & (1u << i)) site_l += model.pi[i];
                        }
                    } else {
                        const float* lu = &bu->clv[static_cast<size_t>(p) * 4 * S];
                        exp_s = bu->scale_exp[p];
                        for (int i = 0; i < S; ++i) {
                            double sum_k = static_cast<double>(lu[0 * S + i]) + lu[1 * S + i]
                                         + lu[2 * S + i] + lu[3 * S + i];
                            site_l += model.pi[i] * sum_k;
                        }
                        site_l *= 0.25;
                    }
                } else {
                    // Both u and v non-gap: compute P(t) * L_v, then dot with pi * L_u
                    if (tip_v) {
                        if (!aln.is_protein) tip_site_vec_dna(sv_arr[p], P_f, pv);
                        else tip_site_vec_aa(sv_arr[p], PT_f, pv);
                    } else {
                        exp_s += bv->scale_exp[p];
                        if (!aln.is_protein) inner_site_vec_dna(&bv->clv[static_cast<size_t>(p) * 16], PT_f, pv);
                        else inner_site_vec_aa(&bv->clv[static_cast<size_t>(p) * 80], PT_f, pv);
                    }

                    if (tip_u) {
                        uint8_t cu = su_arr[p];
                        if (cu < S) {
                            double sum_k = static_cast<double>(pv[0 * S + cu]) + pv[1 * S + cu]
                                         + pv[2 * S + cu] + pv[3 * S + cu];
                            site_l = 0.25 * model.pi[cu] * sum_k;
                        } else {
                            uint32_t m = Alignment::ambiguity_mask(aln.is_protein, cu);
                            for (int i = 0; i < S; ++i) {
                                if (m & (1u << i)) {
                                    double sum_k = static_cast<double>(pv[0 * S + i]) + pv[1 * S + i]
                                                 + pv[2 * S + i] + pv[3 * S + i];
                                    site_l += model.pi[i] * sum_k;
                                }
                            }
                            site_l *= 0.25;
                        }
                    } else {
                        exp_s += bu->scale_exp[p];
                        const float* lu = &bu->clv[static_cast<size_t>(p) * 4 * S];
                        for (int i = 0; i < S; ++i) {
                            double prod_k = static_cast<double>(lu[0 * S + i]) * pv[0 * S + i]
                                          + static_cast<double>(lu[1 * S + i]) * pv[1 * S + i]
                                          + static_cast<double>(lu[2 * S + i]) * pv[2 * S + i]
                                          + static_cast<double>(lu[3 * S + i]) * pv[3 * S + i];
                            site_l += model.pi[i] * prod_k;
                        }
                        site_l *= 0.25;
                    }
                }

                double lnp = std::log(std::max(1e-300, site_l)) + exp_s * LOG_SCALE_UNIT;
                total_lnL += static_cast<double>(aln.weight[p]) * lnp;
            }
        }
        return total_lnL;
    }

#ifdef __AVX2__
    static inline double hsum256_pd(__m256d v) noexcept {
        __m128d lo = _mm256_castpd256_pd128(v);
        __m128d hi = _mm256_extractf128_pd(v, 1);
        __m128d s2 = _mm_add_pd(lo, hi);
        return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
    }
#endif

    // Optimize branch length t on edge (u, v) via eigenspace safeguarded Newton-Raphson.
    // Thread-safe if caller provides external workspace vectors, or uses member workspace when single-caller!
    double optimize_edge_length_ws(int u, const CLVBuf* bu, int v, const CLVBuf* bv,
                                   double t_init, int max_iters, double& out_lnL,
                                   std::vector<double>& ws_A, std::vector<double>& ws_wt,
                                   std::vector<int>& ws_pats, bool allow_omp) const {
        const int N = aln.n_taxa;
        const int S = model.n_states;
        const int P = aln.n_patterns;
        const int W = aln.n_words;
        const bool tip_u = (u < N);
        const bool tip_v = (v < N);

        const uint64_t* gu_arr = tip_u ? &aln.tip_gap_bits[static_cast<size_t>(u) * W] : bu->gap_bits.data();
        const uint64_t* gv_arr = tip_v ? &aln.tip_gap_bits[static_cast<size_t>(v) * W] : bv->gap_bits.data();
        const uint8_t* su_arr  = tip_u ? &aln.tip_states[static_cast<size_t>(u) * P] : nullptr;
        const uint8_t* sv_arr  = tip_v ? &aln.tip_states[static_cast<size_t>(v) * P] : nullptr;

        // First collect both-present sites & accumulate constant logL from one-gap sites + scale_exp
        ws_pats.clear();
        if (ws_pats.capacity() < static_cast<size_t>(P)) {
            ws_pats.reserve(P);
        }

        double const_lnL = 0.0;
        for (int w = 0; w < W; ++w) {
            uint64_t gu = gu_arr[w];
            uint64_t gv = gv_arr[w];
            uint64_t any_present = ~(gu & gv);
            if (!any_present) continue;

            uint64_t both = ~(gu | gv);
            uint64_t one_only = any_present ^ both;
            int base_p = w << 6;

            while (one_only) {
                int bit = __builtin_ctzll(one_only);
                one_only &= (one_only - 1);
                int p = base_p + bit;
                bool is_gu = (gu >> bit) & 1ULL;

                double site_l = 0.0;
                int32_t exp_s = 0;
                if (is_gu) {
                    if (tip_v) {
                        uint8_t c = sv_arr[p];
                        if (c < S) site_l = model.pi[c];
                        else {
                            uint32_t m = Alignment::ambiguity_mask(aln.is_protein, c);
                            for (int j = 0; j < S; ++j) if (m & (1u << j)) site_l += model.pi[j];
                        }
                    } else {
                        const float* lv = &bv->clv[static_cast<size_t>(p) * 4 * S];
                        exp_s = bv->scale_exp[p];
                        for (int j = 0; j < S; ++j) {
                            double sum_k = static_cast<double>(lv[0 * S + j]) + lv[1 * S + j]
                                         + lv[2 * S + j] + lv[3 * S + j];
                            site_l += model.pi[j] * sum_k;
                        }
                        site_l *= 0.25;
                    }
                } else {
                    if (tip_u) {
                        uint8_t c = su_arr[p];
                        if (c < S) site_l = model.pi[c];
                        else {
                            uint32_t m = Alignment::ambiguity_mask(aln.is_protein, c);
                            for (int i = 0; i < S; ++i) if (m & (1u << i)) site_l += model.pi[i];
                        }
                    } else {
                        const float* lu = &bu->clv[static_cast<size_t>(p) * 4 * S];
                        exp_s = bu->scale_exp[p];
                        for (int i = 0; i < S; ++i) {
                            double sum_k = static_cast<double>(lu[0 * S + i]) + lu[1 * S + i]
                                         + lu[2 * S + i] + lu[3 * S + i];
                            site_l += model.pi[i] * sum_k;
                        }
                        site_l *= 0.25;
                    }
                }
                const_lnL += static_cast<double>(aln.weight[p]) *
                             (std::log(std::max(1e-300, site_l)) + exp_s * LOG_SCALE_UNIT);
            }

            while (both) {
                int bit = __builtin_ctzll(both);
                both &= (both - 1);
                int p = base_p + bit;
                ws_pats.push_back(p);
                int32_t exp_s = (tip_u ? 0 : bu->scale_exp[p]) + (tip_v ? 0 : bv->scale_exp[p]);
                if (exp_s != 0) {
                    const_lnL += static_cast<double>(aln.weight[p]) * (exp_s * LOG_SCALE_UNIT);
                }
            }
        }

        const int Q = static_cast<int>(ws_pats.size());
        if (Q == 0) {
            out_lnL = const_lnL;
            return std::clamp(t_init, BL_MIN, BL_MAX);
        }

        const int stride_q = 4 * S;
        ws_A.resize(static_cast<size_t>(Q) * stride_q);
        ws_wt.resize(Q);

        const bool run_parallel_A = allow_omp && (n_threads > 1) && !omp_in_parallel() && (Q * S >= 8000);
        const bool run_parallel_eval = allow_omp && (n_threads > 1) && !omp_in_parallel() && (Q * S >= 12000);

        // Precompute eigenspace coefficients A_{q, k, m} = (Uinv * L_u)_{k,m} * (Uinv * L_v)_{k,m}
        if (S == 4) {
            #pragma omp parallel for schedule(static) num_threads(n_threads) if (run_parallel_A)
            for (int q = 0; q < Q; ++q) {
                int p = ws_pats[q];
                ws_wt[q] = static_cast<double>(aln.weight[p]);
                double* Aq = &ws_A[static_cast<size_t>(q) * 16];
#ifdef __AVX2__
                __m256d vu[4], vv[4];
                if (tip_u) {
                    uint8_t cu = su_arr[p];
                    __m256d vt;
                    if (cu < 4) {
                        vt = _mm256_loadu_pd(model.Uinv_T[cu]);
                    } else {
                        uint32_t mask = Alignment::ambiguity_mask(false, cu);
                        vt = _mm256_setzero_pd();
                        for (int i = 0; i < 4; ++i) {
                            if (mask & (1u << i)) vt = _mm256_add_pd(vt, _mm256_loadu_pd(model.Uinv_T[i]));
                        }
                    }
                    vu[0] = vu[1] = vu[2] = vu[3] = vt;
                } else {
                    const float* lu = &bu->clv[static_cast<size_t>(p) * 16];
                    const __m256d r0 = _mm256_loadu_pd(model.Uinv_T[0]);
                    const __m256d r1 = _mm256_loadu_pd(model.Uinv_T[1]);
                    const __m256d r2 = _mm256_loadu_pd(model.Uinv_T[2]);
                    const __m256d r3 = _mm256_loadu_pd(model.Uinv_T[3]);
                    for (int k = 0; k < 4; ++k) {
                        const float* luk = lu + k * 4;
                        __m256d acc = _mm256_mul_pd(_mm256_set1_pd(luk[0]), r0);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(luk[1]), r1, acc);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(luk[2]), r2, acc);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(luk[3]), r3, acc);
                        vu[k] = acc;
                    }
                }

                if (tip_v) {
                    uint8_t cv = sv_arr[p];
                    __m256d vt;
                    if (cv < 4) {
                        vt = _mm256_loadu_pd(model.Uinv_T[cv]);
                    } else {
                        uint32_t mask = Alignment::ambiguity_mask(false, cv);
                        vt = _mm256_setzero_pd();
                        for (int j = 0; j < 4; ++j) {
                            if (mask & (1u << j)) vt = _mm256_add_pd(vt, _mm256_loadu_pd(model.Uinv_T[j]));
                        }
                    }
                    vv[0] = vv[1] = vv[2] = vv[3] = vt;
                } else {
                    const float* lv = &bv->clv[static_cast<size_t>(p) * 16];
                    const __m256d r0 = _mm256_loadu_pd(model.Uinv_T[0]);
                    const __m256d r1 = _mm256_loadu_pd(model.Uinv_T[1]);
                    const __m256d r2 = _mm256_loadu_pd(model.Uinv_T[2]);
                    const __m256d r3 = _mm256_loadu_pd(model.Uinv_T[3]);
                    for (int k = 0; k < 4; ++k) {
                        const float* lvk = lv + k * 4;
                        __m256d acc = _mm256_mul_pd(_mm256_set1_pd(lvk[0]), r0);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(lvk[1]), r1, acc);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(lvk[2]), r2, acc);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(lvk[3]), r3, acc);
                        vv[k] = acc;
                    }
                }

                _mm256_storeu_pd(Aq + 0,  _mm256_mul_pd(vu[0], vv[0]));
                _mm256_storeu_pd(Aq + 4,  _mm256_mul_pd(vu[1], vv[1]));
                _mm256_storeu_pd(Aq + 8,  _mm256_mul_pd(vu[2], vv[2]));
                _mm256_storeu_pd(Aq + 12, _mm256_mul_pd(vu[3], vv[3]));
#else
                double tu[4][4], tv[4][4];
                if (tip_u) {
                    uint8_t cu = su_arr[p];
                    for (int m = 0; m < 4; ++m) {
                        double val = 0.0;
                        if (cu < 4) val = model.Uinv_T[cu][m];
                        else {
                            uint32_t mask = Alignment::ambiguity_mask(false, cu);
                            for (int i = 0; i < 4; ++i) if (mask & (1u << i)) val += model.Uinv_T[i][m];
                        }
                        tu[0][m] = tu[1][m] = tu[2][m] = tu[3][m] = val;
                    }
                } else {
                    const float* lu = &bu->clv[static_cast<size_t>(p) * 16];
                    for (int k = 0; k < 4; ++k) {
                        for (int m = 0; m < 4; ++m) {
                            tu[k][m] = model.Uinv[m][0] * lu[k * 4 + 0] + model.Uinv[m][1] * lu[k * 4 + 1]
                                     + model.Uinv[m][2] * lu[k * 4 + 2] + model.Uinv[m][3] * lu[k * 4 + 3];
                        }
                    }
                }
                if (tip_v) {
                    uint8_t cv = sv_arr[p];
                    for (int m = 0; m < 4; ++m) {
                        double val = 0.0;
                        if (cv < 4) val = model.Uinv_T[cv][m];
                        else {
                            uint32_t mask = Alignment::ambiguity_mask(false, cv);
                            for (int j = 0; j < 4; ++j) if (mask & (1u << j)) val += model.Uinv_T[j][m];
                        }
                        tv[0][m] = tv[1][m] = tv[2][m] = tv[3][m] = val;
                    }
                } else {
                    const float* lv = &bv->clv[static_cast<size_t>(p) * 16];
                    for (int k = 0; k < 4; ++k) {
                        for (int m = 0; m < 4; ++m) {
                            tv[k][m] = model.Uinv[m][0] * lv[k * 4 + 0] + model.Uinv[m][1] * lv[k * 4 + 1]
                                     + model.Uinv[m][2] * lv[k * 4 + 2] + model.Uinv[m][3] * lv[k * 4 + 3];
                        }
                    }
                }
                for (int k = 0; k < 4; ++k)
                    for (int m = 0; m < 4; ++m)
                        Aq[k * 4 + m] = tu[k][m] * tv[k][m];
#endif
            }
        } else {
            // Protein (S == 20): broadcast-row AVX2 eigenspace projection across 5 x __m256d (20 doubles)
            #pragma omp parallel for schedule(static) num_threads(n_threads) if (run_parallel_A)
            for (int q = 0; q < Q; ++q) {
                int p = ws_pats[q];
                ws_wt[q] = static_cast<double>(aln.weight[p]);
                double* Aq = &ws_A[static_cast<size_t>(q) * 80];
                alignas(32) double tu[4][20], tv[4][20];
#ifdef __AVX2__
                auto transform_aa = [&](bool is_tip, const uint8_t* s_arr, const CLVBuf* b_ptr, double out_t[4][20]) {
                    if (is_tip) {
                        uint8_t c = s_arr[p];
                        __m256d v0, v1, v2, v3, v4;
                        if (c < 20) {
                            const double* row = model.Uinv_T[c];
                            v0 = _mm256_loadu_pd(row + 0);
                            v1 = _mm256_loadu_pd(row + 4);
                            v2 = _mm256_loadu_pd(row + 8);
                            v3 = _mm256_loadu_pd(row + 12);
                            v4 = _mm256_loadu_pd(row + 16);
                        } else {
                            uint32_t mask = Alignment::ambiguity_mask(true, c);
                            v0 = v1 = v2 = v3 = v4 = _mm256_setzero_pd();
                            for (int i = 0; i < 20; ++i) {
                                if (mask & (1u << i)) {
                                    const double* row = model.Uinv_T[i];
                                    v0 = _mm256_add_pd(v0, _mm256_loadu_pd(row + 0));
                                    v1 = _mm256_add_pd(v1, _mm256_loadu_pd(row + 4));
                                    v2 = _mm256_add_pd(v2, _mm256_loadu_pd(row + 8));
                                    v3 = _mm256_add_pd(v3, _mm256_loadu_pd(row + 12));
                                    v4 = _mm256_add_pd(v4, _mm256_loadu_pd(row + 16));
                                }
                            }
                        }
                        for (int k = 0; k < 4; ++k) {
                            _mm256_store_pd(out_t[k] + 0,  v0);
                            _mm256_store_pd(out_t[k] + 4,  v1);
                            _mm256_store_pd(out_t[k] + 8,  v2);
                            _mm256_store_pd(out_t[k] + 12, v3);
                            _mm256_store_pd(out_t[k] + 16, v4);
                        }
                    } else {
                        const float* lbase = &b_ptr->clv[static_cast<size_t>(p) * 80];
                        for (int k = 0; k < 4; ++k) {
                            const float* lk = lbase + k * 20;
                            __m256d b0 = _mm256_set1_pd(static_cast<double>(lk[0]));
                            const double* r0 = model.Uinv_T[0];
                            __m256d v0 = _mm256_mul_pd(b0, _mm256_loadu_pd(r0 + 0));
                            __m256d v1 = _mm256_mul_pd(b0, _mm256_loadu_pd(r0 + 4));
                            __m256d v2 = _mm256_mul_pd(b0, _mm256_loadu_pd(r0 + 8));
                            __m256d v3 = _mm256_mul_pd(b0, _mm256_loadu_pd(r0 + 12));
                            __m256d v4 = _mm256_mul_pd(b0, _mm256_loadu_pd(r0 + 16));
                            for (int i = 1; i < 20; ++i) {
                                __m256d bi = _mm256_set1_pd(static_cast<double>(lk[i]));
                                const double* ri = model.Uinv_T[i];
                                v0 = _mm256_fmadd_pd(bi, _mm256_loadu_pd(ri + 0),  v0);
                                v1 = _mm256_fmadd_pd(bi, _mm256_loadu_pd(ri + 4),  v1);
                                v2 = _mm256_fmadd_pd(bi, _mm256_loadu_pd(ri + 8),  v2);
                                v3 = _mm256_fmadd_pd(bi, _mm256_loadu_pd(ri + 12), v3);
                                v4 = _mm256_fmadd_pd(bi, _mm256_loadu_pd(ri + 16), v4);
                            }
                            _mm256_store_pd(out_t[k] + 0,  v0);
                            _mm256_store_pd(out_t[k] + 4,  v1);
                            _mm256_store_pd(out_t[k] + 8,  v2);
                            _mm256_store_pd(out_t[k] + 12, v3);
                            _mm256_store_pd(out_t[k] + 16, v4);
                        }
                    }
                };
                transform_aa(tip_u, su_arr, bu, tu);
                transform_aa(tip_v, sv_arr, bv, tv);
                for (int k = 0; k < 4; ++k) {
                    double* dst = Aq + k * 20;
                    for (int c = 0; c < 20; c += 4) {
                        _mm256_storeu_pd(dst + c, _mm256_mul_pd(_mm256_load_pd(tu[k] + c), _mm256_load_pd(tv[k] + c)));
                    }
                }
#else
                if (tip_u) {
                    uint8_t cu = su_arr[p];
                    for (int m = 0; m < 20; ++m) {
                        double val = 0.0;
                        if (cu < 20) val = model.Uinv_T[cu][m];
                        else {
                            uint32_t mask = Alignment::ambiguity_mask(true, cu);
                            for (int i = 0; i < 20; ++i) if (mask & (1u << i)) val += model.Uinv_T[i][m];
                        }
                        tu[0][m] = tu[1][m] = tu[2][m] = tu[3][m] = val;
                    }
                } else {
                    const float* lu = &bu->clv[static_cast<size_t>(p) * 80];
                    for (int k = 0; k < 4; ++k) {
                        const float* luk = lu + k * 20;
                        for (int m = 0; m < 20; ++m) {
                            double sum = 0.0;
                            for (int i = 0; i < 20; ++i) sum += model.Uinv[m][i] * luk[i];
                            tu[k][m] = sum;
                        }
                    }
                }
                if (tip_v) {
                    uint8_t cv = sv_arr[p];
                    for (int m = 0; m < 20; ++m) {
                        double val = 0.0;
                        if (cv < 20) val = model.Uinv_T[cv][m];
                        else {
                            uint32_t mask = Alignment::ambiguity_mask(true, cv);
                            for (int j = 0; j < 20; ++j) if (mask & (1u << j)) val += model.Uinv_T[j][m];
                        }
                        tv[0][m] = tv[1][m] = tv[2][m] = tv[3][m] = val;
                    }
                } else {
                    const float* lv = &bv->clv[static_cast<size_t>(p) * 80];
                    for (int k = 0; k < 4; ++k) {
                        const float* lvk = lv + k * 20;
                        for (int m = 0; m < 20; ++m) {
                            double sum = 0.0;
                            for (int j = 0; j < 20; ++j) sum += model.Uinv[m][j] * lvk[j];
                            tv[k][m] = sum;
                        }
                    }
                }
                for (int k = 0; k < 4; ++k)
                    for (int m = 0; m < 20; ++m)
                        Aq[k * 20 + m] = tu[k][m] * tv[k][m];
#endif
            }
        }

        auto eval_t = [&](double t, double& lnl, double& d1, double& d2, bool need_derivs) {
            alignas(32) double E0_flat[80], E1_flat[80], E2_flat[80];
            for (int k = 0; k < 4; ++k) {
                double rk = model.gamma_rates[k];
                E0_flat[k * S + 0] = 1.0;
                E1_flat[k * S + 0] = 0.0;
                E2_flat[k * S + 0] = 0.0;
                for (int m = 1; m < S; ++m) {
                    double lr = model.lambda[m] * rk;
                    double arg = lr * t;
                    double e = (arg > -700.0) ? std::exp(arg) : 0.0;
                    E0_flat[k * S + m] = e;
                    if (need_derivs) {
                        E1_flat[k * S + m] = lr * e;
                        E2_flat[k * S + m] = lr * lr * e;
                    }
                }
            }

            double sum_l = 0.0, sum_d1 = 0.0, sum_d2 = 0.0;
            if (need_derivs) {
                #pragma omp parallel for reduction(+:sum_l, sum_d1, sum_d2) schedule(static) num_threads(n_threads) if (run_parallel_eval)
                for (int q = 0; q < Q; ++q) {
                    const double* Aq = &ws_A[static_cast<size_t>(q) * stride_q];
                    double F0 = 0.0, F1 = 0.0, F2 = 0.0;
#ifdef __AVX2__
                    __m256d vf0 = _mm256_mul_pd(_mm256_loadu_pd(Aq), _mm256_load_pd(E0_flat));
                    __m256d vf1 = _mm256_mul_pd(_mm256_loadu_pd(Aq), _mm256_load_pd(E1_flat));
                    __m256d vf2 = _mm256_mul_pd(_mm256_loadu_pd(Aq), _mm256_load_pd(E2_flat));
                    for (int idx = 4; idx < stride_q; idx += 4) {
                        __m256d va = _mm256_loadu_pd(Aq + idx);
                        vf0 = _mm256_fmadd_pd(va, _mm256_load_pd(E0_flat + idx), vf0);
                        vf1 = _mm256_fmadd_pd(va, _mm256_load_pd(E1_flat + idx), vf1);
                        vf2 = _mm256_fmadd_pd(va, _mm256_load_pd(E2_flat + idx), vf2);
                    }
                    F0 = hsum256_pd(vf0);
                    F1 = hsum256_pd(vf1);
                    F2 = hsum256_pd(vf2);
#else
                    for (int idx = 0; idx < stride_q; ++idx) {
                        double am = Aq[idx];
                        F0 += am * E0_flat[idx];
                        F1 += am * E1_flat[idx];
                        F2 += am * E2_flat[idx];
                    }
#endif
                    F0 = std::max(1e-300, 0.25 * F0);
                    F1 *= 0.25;
                    F2 *= 0.25;
                    double invF = 1.0 / F0;
                    double g = F1 * invF;
                    double w = ws_wt[q];
                    sum_l  += w * std::log(F0);
                    sum_d1 += w * g;
                    sum_d2 += w * (F2 * invF - g * g);
                }
            } else {
                #pragma omp parallel for reduction(+:sum_l) schedule(static) num_threads(n_threads) if (run_parallel_eval)
                for (int q = 0; q < Q; ++q) {
                    const double* Aq = &ws_A[static_cast<size_t>(q) * stride_q];
                    double F0 = 0.0;
#ifdef __AVX2__
                    __m256d vf0 = _mm256_mul_pd(_mm256_loadu_pd(Aq), _mm256_load_pd(E0_flat));
                    for (int idx = 4; idx < stride_q; idx += 4) {
                        vf0 = _mm256_fmadd_pd(_mm256_loadu_pd(Aq + idx), _mm256_load_pd(E0_flat + idx), vf0);
                    }
                    F0 = hsum256_pd(vf0);
#else
                    for (int idx = 0; idx < stride_q; ++idx) F0 += Aq[idx] * E0_flat[idx];
#endif
                    F0 = std::max(1e-300, 0.25 * F0);
                    sum_l += ws_wt[q] * std::log(F0);
                }
            }
            lnl = const_lnL + sum_l;
            d1 = sum_d1;
            d2 = sum_d2;
        };

        double t = std::clamp(t_init, BL_MIN, BL_MAX);
        double cur_l = 0.0, d1 = 0.0, d2 = 0.0;
        eval_t(t, cur_l, d1, d2, true);

        for (int iter = 0; iter < max_iters; ++iter) {
            if ((t <= BL_MIN + 1e-12 && d1 <= 0.0) || (t >= BL_MAX - 1e-12 && d1 >= 0.0)) {
                break;
            }
            if (std::fabs(d1) < 1e-4) break;

            double step;
            if (d2 < -1e-9) {
                step = -d1 / d2;
                double max_step = std::max(0.25, 2.0 * t);
                step = std::clamp(step, -max_step, max_step);
            } else {
                step = (d1 > 0.0) ? std::max(0.02, 0.5 * t) : -0.5 * t;
            }

            double t_cand = std::clamp(t + step, BL_MIN, BL_MAX);
            if (std::fabs(t_cand - t) < 1e-7) break;

            double cand_l = 0.0, cand_d1 = 0.0, cand_d2 = 0.0;
            bool accepted = false;
            for (int bt = 0; bt < 5; ++bt) {
                bool last_iter = (iter + 1 == max_iters);
                eval_t(t_cand, cand_l, cand_d1, cand_d2, !last_iter);
                if (cand_l >= cur_l - 1e-9) {
                    accepted = true;
                    break;
                }
                t_cand = 0.5 * (t + t_cand);
                if (std::fabs(t_cand - t) < 1e-7) break;
            }
            if (!accepted) break;

            double dt = std::fabs(t_cand - t);
            t = t_cand;
            cur_l = cand_l;
            d1 = cand_d1;
            d2 = cand_d2;
            if (dt < 1e-6) break;
        }

        out_lnL = cur_l;
        return t;
    }

    double optimize_edge_length(int u, const CLVBuf* bu, int v, const CLVBuf* bv,
                                double t_init, int max_iters, double& out_lnL) {
        return optimize_edge_length_ws(u, bu, v, bv, t_init, max_iters, out_lnL,
                                       eig_flat_A, eig_active_wt, eig_pats, true);
    }

    // Level-parallel bottom-up CLV warm-up across all CPU threads when cache is cold on narrow/medium alignments
    void warm_rooted_clvs_parallel(const Tree& tree, int root_eid) {
        const int N = aln.n_taxa;
        const int n_int = N - 2;
        if (n_threads <= 1 || omp_in_parallel() || is_site_parallel() || N < 100 || max_slots < n_int) {
            return;
        }
        const Edge& re = tree.edges[root_eid];
        bool u_cold = (re.u >= N) && (clv_out_edge[re.u - N] != root_eid || node_slot[re.u - N] == -1);
        bool v_cold = (re.v >= N) && (clv_out_edge[re.v - N] != root_eid || node_slot[re.v - N] == -1);
        if (!u_cold && !v_cold) return;

        struct WorkNode {
            int x;
            int out_e;
            Adj ch0;
            Adj ch1;
        };
        std::vector<std::vector<WorkNode>> levels;
        std::vector<std::pair<int, int>> frontier;
        if (u_cold) frontier.push_back({re.u, root_eid});
        if (v_cold) frontier.push_back({re.v, root_eid});

        while (!frontier.empty()) {
            std::vector<WorkNode> cur_lvl;
            cur_lvl.reserve(frontier.size());
            std::vector<std::pair<int, int>> next_f;
            for (auto [x, out_e] : frontier) {
                int x_int = x - N;
                if (clv_out_edge[x_int] == out_e && node_slot[x_int] != -1) continue;
                acquire_node_buf(x_int); // Sequential slot assignment on master thread
                Adj ch[2];
                int cnt = 0;
                for (int i = 0; i < 3; ++i) {
                    if (tree.adj[x][i].edge != out_e) ch[cnt++] = tree.adj[x][i];
                }
                cur_lvl.push_back(WorkNode{x, out_e, ch[0], ch[1]});
                for (int k = 0; k < 2; ++k) {
                    int c = ch[k].to;
                    int ce = ch[k].edge;
                    if (c >= N && (clv_out_edge[c - N] != ce || node_slot[c - N] == -1)) {
                        next_f.push_back({c, ce});
                    }
                }
            }
            if (!cur_lvl.empty()) levels.push_back(std::move(cur_lvl));
            frontier = std::move(next_f);
        }

        for (int lvl = static_cast<int>(levels.size()) - 1; lvl >= 0; --lvl) {
            const auto& vec = levels[lvl];
            const int sz = static_cast<int>(vec.size());
            #pragma omp parallel for schedule(dynamic, 4) num_threads(n_threads) if (sz >= 6)
            for (int idx = 0; idx < sz; ++idx) {
                const WorkNode& wn = vec[idx];
                int x_int = wn.x - N;
                const CLVBuf* b0 = (wn.ch0.to >= N) ? &pool[node_slot[wn.ch0.to - N]] : nullptr;
                const CLVBuf* b1 = (wn.ch1.to >= N) ? &pool[node_slot[wn.ch1.to - N]] : nullptr;
                CLVBuf& dst = pool[node_slot[x_int]];
                compute_clv(dst, wn.ch0.to, tree.edges[wn.ch0.edge].len, b0,
                                 wn.ch1.to, tree.edges[wn.ch1.edge].len, b1, false);
                clv_out_edge[x_int] = wn.out_e;
            }
        }
    }

    // Compute full tree log-likelihood from edge 0
    double tree_lnL(const Tree& tree) {
        if (tree.n_edges == 0) return 0.0;
        warm_rooted_clvs_parallel(tree, 0);
        const Edge& e = tree.edges[0];
        const CLVBuf* bu = ensure_clv(tree, e.u, 0);
        const CLVBuf* bv = ensure_clv(tree, e.v, 0);
        return eval_edge_lnL(e.u, bu, e.v, bv, e.len, true);
    }

    // Full branch-length optimization sweep across all 2N-3 edges in DFS Euler order
    // (1 CLV update per edge traversal!)
    double optimize_all_branches(Tree& tree, int max_nr_iters = 6) {
        if (tree.n_edges == 0) return 0.0;
        int root = aln.n_taxa; // internal node

        // Iterative DFS order of edges starting from root so consecutive edges share endpoints
        struct DfsStep {
            int parent;
            int child;
            int edge_id;
        };
        std::vector<DfsStep> order;
        order.reserve(tree.n_edges);
        std::vector<std::pair<int, int>> st;
        st.push_back({root, -1});
        while (!st.empty()) {
            auto [u, p] = st.back();
            st.pop_back();
            for (int i = 0; i < tree.deg[u]; ++i) {
                int v = tree.adj[u][i].to;
                int eid = tree.adj[u][i].edge;
                if (v != p) {
                    order.push_back({u, v, eid});
                    if (v >= aln.n_taxa) {
                        st.push_back({v, u});
                    }
                }
            }
        }

        warm_rooted_clvs_parallel(tree, order[0].edge_id);

        double cur_lnL = 0.0;
        for (const auto& step : order) {
            int eid = step.edge_id;
            int u = step.parent;
            int v = step.child;
            const CLVBuf* bu = ensure_clv(tree, u, eid);
            const CLVBuf* bv = ensure_clv(tree, v, eid);
            double new_len = optimize_edge_length(u, bu, v, bv, tree.edges[eid].len, max_nr_iters, cur_lnL);
            tree.edges[eid].len = new_len;
        }
        return cur_lnL;
    }

    // Optimize substitution model parameters (Gamma alpha, GTR 6 rates & frequencies, or LG/+F BIC)
    double optimize_model_parameters(Tree& tree, bool opt_rates_and_freqs = true) {
        double cur_lnL = tree_lnL(tree);

        // Helper 1D bracket-expansion + Golden-section maximization in log-space
        auto brent_log_param = [&](double init_val, double min_val, double max_val,
                                   int max_evals, auto apply_fn) -> double {
            double x0 = std::log(std::clamp(init_val, min_val, max_val));
            double f0 = cur_lnL;
            double lo = std::log(min_val), hi = std::log(max_val);

            auto eval_x = [&](double lx) -> double {
                SubstModel cand = model;
                apply_fn(cand, std::exp(lx));
                cand.update_decomposition();
                set_model(cand);
                return tree_lnL(tree);
            };

            SubstModel saved_best_model = model;
            double best_x = x0;
            double best_f = f0;

            double step = 0.5;
            double a = std::max(lo, x0 - step);
            double b = std::min(hi, x0 + step);
            double fa = (a < x0 - 1e-9) ? eval_x(a) : f0;
            if (fa > best_f) { best_f = fa; best_x = a; saved_best_model = model; }
            double fb = (b > x0 + 1e-9) ? eval_x(b) : f0;
            if (fb > best_f) { best_f = fb; best_x = b; saved_best_model = model; }

            // Expand bracket until interior peak is bracketed or bounds [lo, hi] reached
            while (best_x == a && a > lo + 1e-9) {
                b = x0;
                x0 = a;
                step *= 1.6;
                a = std::max(lo, x0 - step);
                fa = eval_x(a);
                if (fa > best_f) { best_f = fa; best_x = a; saved_best_model = model; }
                else break;
            }
            while (best_x == b && b < hi - 1e-9) {
                a = x0;
                x0 = b;
                step *= 1.6;
                b = std::min(hi, x0 + step);
                fb = eval_x(b);
                if (fb > best_f) { best_f = fb; best_x = b; saved_best_model = model; }
                else break;
            }

            // Ensure [a, b] tightly surrounds best_x
            a = std::max(lo, best_x - step);
            b = std::min(hi, best_x + step);
            const double gr = 0.6180339887498949;
            double c = b - gr * (b - a);
            double d = a + gr * (b - a);
            double fc = eval_x(c);
            if (fc > best_f) { best_f = fc; best_x = c; saved_best_model = model; }
            double fd = eval_x(d);
            if (fd > best_f) { best_f = fd; best_x = d; saved_best_model = model; }

            for (int it = 0; it < max_evals && (b - a) > 1e-3; ++it) {
                if (fc > fd) {
                    b = d;
                    d = c;
                    fd = fc;
                    c = b - gr * (b - a);
                    fc = eval_x(c);
                    if (fc > best_f) { best_f = fc; best_x = c; saved_best_model = model; }
                } else {
                    a = c;
                    c = d;
                    fc = fd;
                    d = a + gr * (b - a);
                    fd = eval_x(d);
                    if (fd > best_f) { best_f = fd; best_x = d; saved_best_model = model; }
                }
            }

            set_model(saved_best_model);
            cur_lnL = best_f;
            return std::exp(best_x);
        };

        // 1. For Protein: compare LG+G4 (standard LG freqs) vs LG+F+G4 (empirical freqs) via BIC
        if (aln.is_protein && opt_rates_and_freqs) {
            SubstModel m_std = SubstModel::make_lg(nullptr, model.alpha);
            SubstModel m_emp = SubstModel::make_lg(aln.empirical_pi, model.alpha);

            set_model(m_std);
            double lnl_std = tree_lnL(tree);
            set_model(m_emp);
            double lnl_emp = tree_lnL(tree);

            double bic_std = -2.0 * lnl_std;
            double bic_emp = -2.0 * lnl_emp + 19.0 * std::log(std::max(10.0, aln.total_non_gap_sites));
            if (bic_emp < bic_std) {
                set_model(m_emp);
                cur_lnL = lnl_emp;
            } else {
                set_model(m_std);
                cur_lnL = lnl_std;
            }
        }

        // 2. Optimize Gamma shape parameter alpha in [0.05, 50.0]
        brent_log_param(model.alpha, 0.05, 50.0, 9, [](SubstModel& m, double val) {
            m.alpha = val;
        });

        // 3. For DNA: optimize all 6 GTR exchangeabilities (auto-normalized by update_decomposition) & base frequencies
        if (!aln.is_protein && opt_rates_and_freqs) {
            const std::pair<int, int> pairs[6] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};

            for (int sweep = 0; sweep < 2; ++sweep) {
                double prev_sweep_lnL = cur_lnL;
                double gt = std::max(1e-4, model.exch[2][3]);
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        if (i != j) model.exch[i][j] = std::clamp(model.exch[i][j] / gt, 0.02, 50.0);
                model.update_decomposition();
                invalidate_all();
                cur_lnL = tree_lnL(tree);

                for (auto [ia, ib] : pairs) {
                    double init_r = model.exch[ia][ib];
                    brent_log_param(init_r, 0.02, 50.0, 8, [ia, ib](SubstModel& m, double val) {
                        m.exch[ia][ib] = m.exch[ib][ia] = val;
                    });
                }

                brent_log_param(model.alpha, 0.05, 50.0, 8, [](SubstModel& m, double val) {
                    m.alpha = val;
                });

                if (sweep == 0) {
                    cur_lnL = optimize_all_branches(tree, 4);
                }
                if (cur_lnL - prev_sweep_lnL < 0.05) break;
            }

            // Compare equal frequencies (GTR+G4) vs empirical/ML frequencies (GTR+F+G4) by BIC
            SubstModel saved_f = model;
            double lnl_f = cur_lnL;

            SubstModel m_eq = model;
            m_eq.pi[0] = m_eq.pi[1] = m_eq.pi[2] = m_eq.pi[3] = 0.25;
            m_eq.update_decomposition();
            set_model(m_eq);
            double lnl_eq = tree_lnL(tree);

            double bic_eq = -2.0 * lnl_eq;
            double bic_f  = -2.0 * lnl_f + 3.0 * std::log(std::max(10.0, aln.total_non_gap_sites));
            if (bic_eq < bic_f) {
                set_model(m_eq);
                cur_lnL = lnl_eq;
            } else {
                set_model(saved_f);
                cur_lnL = lnl_f;
                for (int s = 0; s < 3; ++s) {
                    double ratio = model.pi[s] / std::max(1e-4, model.pi[3]);
                    brent_log_param(ratio, 0.05, 20.0, 6, [s](SubstModel& m, double r_val) {
                        double w[4] = {
                            m.pi[0] / std::max(1e-6, m.pi[3]),
                            m.pi[1] / std::max(1e-6, m.pi[3]),
                            m.pi[2] / std::max(1e-6, m.pi[3]),
                            1.0
                        };
                        w[s] = r_val;
                        double sum = w[0] + w[1] + w[2] + w[3];
                        for (int k = 0; k < 4; ++k) m.pi[k] = w[k] / sum;
                    });
                }
            }
        }

        return tree_lnL(tree);
    }
};

} // namespace crestml
