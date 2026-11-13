#pragma once

#include "alignment.hpp"
#include "models.hpp"
#include "tree.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace crestml {

inline Tree build_bionj_tree(const Alignment& aln, const SubstModel& model, double& out_pair_dist_if_two,
                             const std::vector<double>* pat_weights_override = nullptr) {
    const int N = aln.n_taxa;
    Tree tree;
    tree.init(N);

    if (N <= 1) {
        out_pair_dist_if_two = BL_MIN;
        return tree;
    }

    // Precompute 64-point distance grid logP[g][a][b] for exact 2-sequence ML distance refinement
    constexpr int ML_GRID = 64;
    double ml_d[ML_GRID];
    float ml_logP[ML_GRID][20][20]{};
    const int S = model.n_states;
    for (int g = 0; g < ML_GRID; ++g) {
        double u = static_cast<double>(g + 1) / ML_GRID; // (0, 1]
        double d = 6.0 * u * u * u + 0.02 * u;
        ml_d[g] = d;
        double Pd[4][20][20];
        model.compute_P_double(d, Pd);
        for (int a = 0; a < S; ++a) {
            for (int b = 0; b < S; ++b) {
                double avg_p = 0.25 * (Pd[0][a][b] + Pd[1][a][b] + Pd[2][a][b] + Pd[3][a][b]);
                ml_logP[g][a][b] = static_cast<float>(std::log(std::max(1e-300, model.pi[a] * avg_p)));
            }
        }
    }

    if (N == 2) {
        // Compute exact ML distance between the 2 sequences
        const uint8_t* s0 = &aln.tip_states[0];
        const uint8_t* s1 = &aln.tip_states[aln.n_patterns];
        double best_lnl = -1e300;
        int best_g = 0;
        for (int g = 0; g < ML_GRID; ++g) {
            double lnl = 0.0;
            for (int p = 0; p < aln.n_patterns; ++p) {
                uint8_t a = s0[p], b = s1[p];
                if (a < S && b < S) {
                    lnl += static_cast<double>(aln.weight[p]) * ml_logP[g][a][b];
                }
            }
            if (lnl > best_lnl) {
                best_lnl = lnl;
                best_g = g;
            }
        }
        out_pair_dist_if_two = std::clamp(ml_d[best_g], BL_MIN, BL_MAX);
        return tree;
    }

    // Allocate padded N x stride distance & variance matrices
    const size_t stride = static_cast<size_t>((N + 7) & ~7);
    std::vector<float> D(static_cast<size_t>(N) * stride, 0.0f);
    std::vector<float> V(static_cast<size_t>(N) * stride, 0.0f);
    std::vector<uint8_t> missing_pair(static_cast<size_t>(N) * N, 0);

    const bool use_ml_pair = (N <= 3000);
    const int P = aln.n_patterns;
    const int W = aln.n_words;

    std::vector<double> eff_wt(P);
    for (int p = 0; p < P; ++p) {
        eff_wt[p] = pat_weights_override ? (*pat_weights_override)[p] : static_cast<double>(aln.weight[p]);
    }

    // Compute empirical per-pattern relative evolutionary rate (Nei diversity) to correct
    // gene-rate sampling bias when sequence pairs overlap on different subsets of gappy columns
    std::vector<double> site_rel_rate(P, 1.0);
    {
        std::vector<double> raw_div(P, 0.0);
        double w_div_sum = 0.0, w_tot = 0.0;
        #pragma omp parallel for reduction(+:w_div_sum, w_tot) schedule(static) if (P >= 512)
        for (int p = 0; p < P; ++p) {
            int cnt[20]{};
            int m = 0;
            for (int u = 0; u < N; ++u) {
                uint8_t c = aln.tip_states[static_cast<size_t>(u) * P + p];
                if (c < S) {
                    ++cnt[c];
                    ++m;
                }
            }
            double h = 0.0;
            if (m >= 2) {
                double hom = 0.0;
                for (int s = 0; s < S; ++s) hom += static_cast<double>(cnt[s]) * (cnt[s] - 1);
                h = 1.0 - hom / (static_cast<double>(m) * (m - 1));
            }
            raw_div[p] = h;
            w_div_sum += eff_wt[p] * h;
            w_tot += eff_wt[p];
        }
        double mean_h = (w_tot > 0.0) ? (w_div_sum / w_tot) : 0.2;
        if (mean_h > 1e-6) {
            double smooth_prior = 0.20 * mean_h;
            double norm = mean_h + smooth_prior;
            for (int p = 0; p < P; ++p) {
                site_rel_rate[p] = (raw_div[p] + smooth_prior) / norm;
            }
        }
    }

    std::vector<float> eff_wt_f(P), eff_wr_f(P);
    if (!use_ml_pair) {
        for (int p = 0; p < P; ++p) {
            eff_wt_f[p] = static_cast<float>(eff_wt[p]);
            eff_wr_f[p] = static_cast<float>(eff_wt[p] * site_rel_rate[p]);
        }
    }

    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < N; ++i) {
        const uint8_t* si = &aln.tip_states[static_cast<size_t>(i) * P];
        const uint64_t* gi = &aln.tip_gap_bits[static_cast<size_t>(i) * W];

        for (int j = i + 1; j < N; ++j) {
            const uint8_t* sj = &aln.tip_states[static_cast<size_t>(j) * P];
            const uint64_t* gj = &aln.tip_gap_bits[static_cast<size_t>(j) * W];

            double dist = 0.1;
            double var = 0.01;
            double rate_sum = 0.0;

            if (!use_ml_pair) {
                // Fast vectorized pairwise mismatch & rate-weighted overlap for large N (> 3000)
                double same = 0.0, tot = 0.0;
                int p = 0;
#ifdef __AVX2__
                const __m256i vS = _mm256_set1_epi32(S);
                __m256 vsame = _mm256_setzero_ps();
                __m256 vtot  = _mm256_setzero_ps();
                __m256 vrate = _mm256_setzero_ps();
                for (; p + 8 <= P; p += 8) {
                    __m128i bi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(si + p));
                    __m128i bj = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sj + p));
                    __m256i wi = _mm256_cvtepu8_epi32(bi);
                    __m256i wj = _mm256_cvtepu8_epi32(bj);
                    __m256i valid_i = _mm256_cmpgt_epi32(vS, wi);
                    __m256i valid_j = _mm256_cmpgt_epi32(vS, wj);
                    __m256 valid_m = _mm256_castsi256_ps(_mm256_and_si256(valid_i, valid_j));
                    __m256 eq_m = _mm256_and_ps(valid_m, _mm256_castsi256_ps(_mm256_cmpeq_epi32(wi, wj)));
                    __m256 vwt = _mm256_loadu_ps(eff_wt_f.data() + p);
                    __m256 vwr = _mm256_loadu_ps(eff_wr_f.data() + p);
                    vtot  = _mm256_add_ps(vtot,  _mm256_and_ps(valid_m, vwt));
                    vsame = _mm256_add_ps(vsame, _mm256_and_ps(eq_m, vwt));
                    vrate = _mm256_add_ps(vrate, _mm256_and_ps(valid_m, vwr));
                }
                alignas(32) float arr_tot[8], arr_same[8], arr_rate[8];
                _mm256_store_ps(arr_tot, vtot);
                _mm256_store_ps(arr_same, vsame);
                _mm256_store_ps(arr_rate, vrate);
                for (int k = 0; k < 8; ++k) {
                    tot += arr_tot[k];
                    same += arr_same[k];
                    rate_sum += arr_rate[k];
                }
#endif
                for (; p < P; ++p) {
                    uint8_t a = si[p], b = sj[p];
                    if (a < S && b < S) {
                        double wt = eff_wt[p];
                        tot += wt;
                        rate_sum += wt * site_rel_rate[p];
                        if (a == b) same += wt;
                    }
                }
                if (tot < 0.5) {
                    missing_pair[static_cast<size_t>(i) * N + j] = 1;
                    missing_pair[static_cast<size_t>(j) * N + i] = 1;
                    continue;
                }
                double pdiff = 1.0 - same / tot;
                double rel_r = std::clamp(rate_sum / tot, 0.45, 2.25);
                dist = model.invert_pdiff(pdiff) / rel_r;
                double exp_factor = aln.is_protein ? 0.8 : 1.2;
                var = std::clamp((pdiff * (1.0 - pdiff) + 0.5 / tot) * std::exp(exp_factor * dist) / tot, 1e-5, 25.0);
            } else if (!aln.is_protein) {
                // Accumulate exact 4x4 nucleotide pair counts via non-gap bitmask words
                double C[4][4]{};
                double same = 0.0, tot = 0.0;
                for (int w = 0; w < W; ++w) {
                    uint64_t present = ~(gi[w] | gj[w]);
                    int base_p = w << 6;
                    while (present) {
                        int bit = __builtin_ctzll(present);
                        present &= (present - 1);
                        int p = base_p + bit;
                        uint8_t a = si[p], b = sj[p];
                        if (a < 4 && b < 4) {
                            double wt = eff_wt[p];
                            if (wt <= 0.0) continue;
                            C[a][b] += wt;
                            tot += wt;
                            rate_sum += wt * site_rel_rate[p];
                            if (a == b) same += wt;
                        }
                    }
                }
                if (tot < 0.5) {
                    missing_pair[static_cast<size_t>(i) * N + j] = 1;
                    missing_pair[static_cast<size_t>(j) * N + i] = 1;
                    continue;
                }
                double pdiff = 1.0 - same / tot;
                if (pdiff <= 1e-9) {
                    dist = BL_MIN;
                    var = 1.0 / (tot + 1.0);
                } else {
                    double d0 = model.invert_pdiff(pdiff);
                    int g0 = static_cast<int>(std::lower_bound(ml_d, ml_d + ML_GRID, d0) - ml_d);
                    g0 = std::clamp(g0, 2, ML_GRID - 3);

                    auto eval_g = [&](int g) -> double {
                        double s = 0.0;
                        for (int a = 0; a < 4; ++a)
                            for (int b = 0; b < 4; ++b)
                                s += C[a][b] * ml_logP[g][a][b];
                        return s;
                    };

                    int best_g = g0;
                    double best_l = eval_g(g0);
                    for (int g = std::max(0, g0 - 6); g <= std::min(ML_GRID - 1, g0 + 6); ++g) {
                        if (g == g0) continue;
                        double l = eval_g(g);
                        if (l > best_l) {
                            best_l = l;
                            best_g = g;
                        }
                    }
                    while (best_g + 1 < ML_GRID && eval_g(best_g + 1) > best_l) {
                        ++best_g;
                        best_l = eval_g(best_g);
                    }
                    while (best_g - 1 >= 0 && eval_g(best_g - 1) > best_l) {
                        --best_g;
                        best_l = eval_g(best_g);
                    }

                    if (best_g > 0 && best_g < ML_GRID - 1) {
                        double x0 = ml_d[best_g - 1], x1 = ml_d[best_g], x2 = ml_d[best_g + 1];
                        double y0 = eval_g(best_g - 1), y1 = best_l, y2 = eval_g(best_g + 1);
                        double h1 = x1 - x0, h2 = x2 - x1;
                        double d1 = (y1 - y0) / h1, d2 = (y2 - y1) / h2;
                        double curv = 2.0 * (d2 - d1) / (h1 + h2);
                        if (curv < -1e-9) {
                            double grad = 0.5 * (d1 + d2);
                            dist = std::clamp(x1 - grad / curv, x0, x2);
                            var = std::clamp(-1.0 / curv, 1e-5, 25.0);
                        } else {
                            dist = x1;
                            var = std::max(1e-5, dist * std::exp(0.8 * dist) / tot);
                        }
                    } else {
                        dist = ml_d[best_g];
                        var = std::max(1e-5, dist * std::exp(0.8 * dist) / tot);
                    }
                }
                double rel_r = std::clamp(rate_sum / tot, 0.45, 2.25);
                dist /= rel_r;
            } else {
                // Protein with use_ml_pair (N <= 3000): full-alignment pdiff + rate_sum, plus fast strided ML refinement on supermatrices
                double same = 0.0, tot = 0.0;
                for (int w = 0; w < W; ++w) {
                    uint64_t present = ~(gi[w] | gj[w]);
                    int base_p = w << 6;
                    while (present) {
                        int bit = __builtin_ctzll(present);
                        present &= (present - 1);
                        int p = base_p + bit;
                        uint8_t a = si[p], b = sj[p];
                        if (a < 20 && b < 20) {
                            double wt = eff_wt[p];
                            if (wt <= 0.0) continue;
                            tot += wt;
                            rate_sum += wt * site_rel_rate[p];
                            if (a == b) same += wt;
                        }
                    }
                }
                if (tot < 0.5) {
                    missing_pair[static_cast<size_t>(i) * N + j] = 1;
                    missing_pair[static_cast<size_t>(j) * N + i] = 1;
                    continue;
                }
                double pdiff = 1.0 - same / tot;
                double d0 = model.invert_pdiff(pdiff);

                if (pdiff > 1e-9) {
                    const int w_step = (tot > 3000.0 && W > 64) ? std::max(1, W / 64) : 1;
                    int g0 = static_cast<int>(std::lower_bound(ml_d, ml_d + ML_GRID, d0) - ml_d);
                    g0 = std::clamp(g0, 3, ML_GRID - 4);
                    int gs[5] = {g0 - 3, g0 - 1, g0, g0 + 1, g0 + 3};
                    double lnl5[5]{0.0, 0.0, 0.0, 0.0, 0.0};
                    double sub_tot = 0.0;
                    for (int w = 0; w < W; w += w_step) {
                        uint64_t present = ~(gi[w] | gj[w]);
                        int base_p = w << 6;
                        while (present) {
                            int bit = __builtin_ctzll(present);
                            present &= (present - 1);
                            int p = base_p + bit;
                            uint8_t a = si[p], b = sj[p];
                            if (a < 20 && b < 20) {
                                double wt = eff_wt[p];
                                sub_tot += wt;
                                for (int k = 0; k < 5; ++k) {
                                    lnl5[k] += wt * ml_logP[gs[k]][a][b];
                                }
                            }
                        }
                    }
                    if (sub_tot < 10.0) {
                        dist = d0;
                        var = std::clamp((pdiff * (1.0 - pdiff) + 0.5 / tot) * std::exp(0.8 * dist) / tot, 1e-5, 25.0);
                    } else {
                        const double var_scale = sub_tot / tot;
                        int best_k = 0;
                        for (int k = 1; k < 5; ++k) {
                            if (lnl5[k] > lnl5[best_k]) best_k = k;
                        }
                        int gk = gs[best_k];
                        auto eval_prot_g = [&](int g) -> double {
                            double s = 0.0;
                            for (int w = 0; w < W; w += w_step) {
                                uint64_t present = ~(gi[w] | gj[w]);
                                int base_p = w << 6;
                                while (present) {
                                    int bit = __builtin_ctzll(present);
                                    present &= (present - 1);
                                    int p = base_p + bit;
                                    uint8_t a = si[p], b = sj[p];
                                    if (a < 20 && b < 20) s += eff_wt[p] * ml_logP[g][a][b];
                                }
                            }
                            return s;
                        };
                        double best_l = lnl5[best_k];
                        while (gk + 2 < ML_GRID && (best_k == 4)) {
                            double l2 = eval_prot_g(gk + 2);
                            if (l2 > best_l) { gk += 2; best_l = l2; } else break;
                        }
                        while (gk - 2 >= 0 && (best_k == 0)) {
                            double l2 = eval_prot_g(gk - 2);
                            if (l2 > best_l) { gk -= 2; best_l = l2; } else break;
                        }
                        if (gk > 0 && gk < ML_GRID - 1) {
                            double y0 = eval_prot_g(gk - 1);
                            double y1 = (gk == gs[best_k]) ? best_l : eval_prot_g(gk);
                            double y2 = eval_prot_g(gk + 1);
                            if (y0 > y1) { gk = gk - 1; dist = ml_d[gk]; var = std::max(1e-5, dist * std::exp(0.6 * dist) / tot); }
                            else if (y2 > y1) { gk = gk + 1; dist = ml_d[gk]; var = std::max(1e-5, dist * std::exp(0.6 * dist) / tot); }
                            else {
                                double x0 = ml_d[gk - 1], x1 = ml_d[gk], x2 = ml_d[gk + 1];
                                double h1 = x1 - x0, h2 = x2 - x1;
                                double d1 = (y1 - y0) / h1, d2 = (y2 - y1) / h2;
                                double curv = 2.0 * (d2 - d1) / (h1 + h2);
                                if (curv < -1e-9) {
                                    dist = std::clamp(x1 - 0.5 * (d1 + d2) / curv, x0, x2);
                                    var = std::clamp((-1.0 / curv) * var_scale, 1e-5, 25.0);
                                } else {
                                    dist = x1;
                                    var = std::max(1e-5, dist * std::exp(0.6 * dist) / tot);
                                }
                            }
                        } else {
                            dist = ml_d[gk];
                            var = std::max(1e-5, dist * std::exp(0.6 * dist) / tot);
                        }
                    }
                } else {
                    dist = BL_MIN;
                    var = 1.0 / (tot + 1.0);
                }
                double rel_r = std::clamp(rate_sum / tot, 0.45, 2.25);
                dist /= rel_r;
            }

            float df = static_cast<float>(std::clamp(dist, 1e-6, 8.0));
            float vf = static_cast<float>(std::clamp(var, 1e-5, 25.0));
            D[static_cast<size_t>(i) * stride + j] = df;
            D[static_cast<size_t>(j) * stride + i] = df;
            V[static_cast<size_t>(i) * stride + j] = vf;
            V[static_cast<size_t>(j) * stride + i] = vf;
        }
    }

    // Impute any zero-overlap pairs via bridge taxa (or global mean fallback)
    bool has_missing = false;
    double sum_d = 0.0;
    uint64_t cnt_d = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (missing_pair[static_cast<size_t>(i) * N + j]) {
                has_missing = true;
            } else {
                sum_d += D[static_cast<size_t>(i) * stride + j];
                ++cnt_d;
            }
        }
    }
    if (has_missing) {
        float fallback_d = (cnt_d > 0) ? static_cast<float>(sum_d / cnt_d) : 0.5f;
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                if (!missing_pair[static_cast<size_t>(i) * N + j]) continue;
                float best_bridge = std::numeric_limits<float>::infinity();
                for (int k = 0; k < N; ++k) {
                    if (!missing_pair[static_cast<size_t>(i) * N + k] &&
                        !missing_pair[static_cast<size_t>(j) * N + k]) {
                        float cand = D[static_cast<size_t>(i) * stride + k] +
                                     D[static_cast<size_t>(j) * stride + k];
                        if (cand < best_bridge) best_bridge = cand;
                    }
                }
                float imp = std::isfinite(best_bridge) ? std::min(8.0f, best_bridge) : fallback_d;
                D[static_cast<size_t>(i) * stride + j] = imp;
                D[static_cast<size_t>(j) * stride + i] = imp;
                V[static_cast<size_t>(i) * stride + j] = 25.0f;
                V[static_cast<size_t>(j) * stride + i] = 25.0f;
            }
        }
    }
    std::vector<uint8_t>().swap(missing_pair);

    // Dense-compacted BioNJ (clusters 0 .. m-1 active at step m)
    std::vector<int> cluster_node(N);
    for (int i = 0; i < N; ++i) cluster_node[i] = i;

    std::vector<double> R(N, 0.0);
    auto recompute_R = [&](int m) {
        #pragma omp parallel for schedule(static) if (m >= 256)
        for (int i = 0; i < m; ++i) {
            const float* row = &D[static_cast<size_t>(i) * stride];
            double s = 0.0;
            for (int j = 0; j < m; ++j) s += row[j];
            R[i] = s;
        }
    };
    recompute_R(N);

    std::vector<float> r_scaled(stride, 0.0f);
    int next_internal = N;
    int next_edge = 0;

    int n_threads = omp_get_max_threads();
    struct MinCand {
        float val;
        int a;
        int b;
    };
    std::vector<MinCand> thread_best(n_threads);

    for (int m = N; m > 3; --m) {
        if ((N - m) % 64 == 0 && m != N) {
            recompute_R(m);
        }
        const float inv_m2 = 1.0f / static_cast<float>(m - 2);
        for (int i = 0; i < m; ++i) {
            r_scaled[i] = static_cast<float>(R[i] * inv_m2);
        }

        // Find minimum Q_ij / (m - 2) = D_ij - r_scaled[i] - r_scaled[j] over 0 <= j < i < m
        int best_a = 0, best_b = 1;
        if (m >= 192 && n_threads > 1) {
            for (int t = 0; t < n_threads; ++t) {
                thread_best[t] = MinCand{std::numeric_limits<float>::infinity(), 0, 1};
            }
            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                float loc_min = std::numeric_limits<float>::infinity();
                int loc_a = 0, loc_b = 1;

                #pragma omp for schedule(dynamic, 16) nowait
                for (int i = 1; i < m; ++i) {
                    const float* drow = &D[static_cast<size_t>(i) * stride];
                    float ri = r_scaled[i];
                    float row_min = std::numeric_limits<float>::infinity();
                    int row_j = 0;

                    int j = 0;
#ifdef __AVX2__
                    if (i >= 16) {
                        __m256 vmin = _mm256_set1_ps(std::numeric_limits<float>::infinity());
                        __m256i vidx = _mm256_setzero_si256();
                        __m256i vcur = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                        const __m256i vstep = _mm256_set1_epi32(8);
                        for (; j + 8 <= i; j += 8) {
                            __m256 vd = _mm256_loadu_ps(drow + j);
                            __m256 vr = _mm256_loadu_ps(r_scaled.data() + j);
                            __m256 vq = _mm256_sub_ps(vd, vr);
                            __m256 cmp = _mm256_cmp_ps(vq, vmin, _CMP_LT_OQ);
                            vmin = _mm256_blendv_ps(vmin, vq, cmp);
                            vidx = _mm256_blendv_epi8(vidx, vcur, _mm256_castps_si256(cmp));
                            vcur = _mm256_add_epi32(vcur, vstep);
                        }
                        alignas(32) float vals[8];
                        alignas(32) int idxs[8];
                        _mm256_store_ps(vals, vmin);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(idxs), vidx);
                        for (int k = 0; k < 8; ++k) {
                            if (vals[k] < row_min) {
                                row_min = vals[k];
                                row_j = idxs[k];
                            }
                        }
                    }
#endif
                    for (; j < i; ++j) {
                        float q = drow[j] - r_scaled[j];
                        if (q < row_min) {
                            row_min = q;
                            row_j = j;
                        }
                    }
                    float total_q = row_min - ri;
                    if (total_q < loc_min) {
                        loc_min = total_q;
                        loc_a = row_j;
                        loc_b = i;
                    }
                }
                thread_best[tid] = MinCand{loc_min, loc_a, loc_b};
            }
            float g_min = std::numeric_limits<float>::infinity();
            for (int t = 0; t < n_threads; ++t) {
                if (thread_best[t].val < g_min) {
                    g_min = thread_best[t].val;
                    best_a = thread_best[t].a;
                    best_b = thread_best[t].b;
                }
            }
        } else {
            float g_min = std::numeric_limits<float>::infinity();
            for (int i = 1; i < m; ++i) {
                const float* drow = &D[static_cast<size_t>(i) * stride];
                float ri = r_scaled[i];
                float row_min = std::numeric_limits<float>::infinity();
                int row_j = 0;
                for (int j = 0; j < i; ++j) {
                    float q = drow[j] - r_scaled[j];
                    if (q < row_min) {
                        row_min = q;
                        row_j = j;
                    }
                }
                if (row_min - ri < g_min) {
                    g_min = row_min - ri;
                    best_a = row_j;
                    best_b = i;
                }
            }
        }

        if (best_a > best_b) std::swap(best_a, best_b);

        double dab = D[static_cast<size_t>(best_a) * stride + best_b];
        double vab = V[static_cast<size_t>(best_a) * stride + best_b];
        double delta = (R[best_a] - R[best_b]) / (2.0 * (m - 2));
        double la = 0.5 * dab + delta;
        double lb = dab - la;

        int u_node = next_internal++;
        tree.add_edge(next_edge++, u_node, cluster_node[best_a], std::max(BL_MIN, la));
        tree.add_edge(next_edge++, u_node, cluster_node[best_b], std::max(BL_MIN, lb));

        // Variance weight lambda (Gascuel 1997)
        double lam = 0.5;
        if (vab > 1e-12) {
            double vdiff_sum = 0.0;
            const float* va = &V[static_cast<size_t>(best_a) * stride];
            const float* vb = &V[static_cast<size_t>(best_b) * stride];
            for (int x = 0; x < m; ++x) {
                if (x != best_a && x != best_b) {
                    vdiff_sum += (static_cast<double>(vb[x]) - static_cast<double>(va[x]));
                }
            }
            lam = std::clamp(0.5 + vdiff_sum / (2.0 * (m - 2) * vab), 0.0, 1.0);
        }

        // Update distances & variances for new cluster in slot best_a
        double new_Ra = 0.0;
        float* da = &D[static_cast<size_t>(best_a) * stride];
        float* db = &D[static_cast<size_t>(best_b) * stride];
        float* va = &V[static_cast<size_t>(best_a) * stride];
        float* vb = &V[static_cast<size_t>(best_b) * stride];

        double shift = lam * std::max(0.0, la) + (1.0 - lam) * std::max(0.0, lb);
        for (int x = 0; x < m; ++x) {
            if (x == best_a || x == best_b) continue;
            double old_dax = da[x];
            double old_dbx = db[x];
            double dux = std::max(0.0, lam * old_dax + (1.0 - lam) * old_dbx - shift);
            double vux = std::max(1e-6, lam * va[x] + (1.0 - lam) * vb[x] - lam * (1.0 - lam) * vab);

            float dux_f = static_cast<float>(dux);
            float vux_f = static_cast<float>(vux);
            da[x] = dux_f;
            D[static_cast<size_t>(x) * stride + best_a] = dux_f;
            va[x] = vux_f;
            V[static_cast<size_t>(x) * stride + best_a] = vux_f;

            R[x] += (dux - old_dax - old_dbx);
            new_Ra += dux;
        }
        da[best_a] = 0.0f;
        va[best_a] = 0.0f;
        R[best_a] = new_Ra;
        cluster_node[best_a] = u_node;

        // Compact slot (m - 1) into best_b
        int last = m - 1;
        if (best_b != last) {
            cluster_node[best_b] = cluster_node[last];
            R[best_b] = R[last];
            const float* dlast = &D[static_cast<size_t>(last) * stride];
            const float* vlast = &V[static_cast<size_t>(last) * stride];
            for (int x = 0; x < last; ++x) {
                if (x == best_b) continue;
                float dv = dlast[x];
                float vv = vlast[x];
                db[x] = dv;
                D[static_cast<size_t>(x) * stride + best_b] = dv;
                vb[x] = vv;
                V[static_cast<size_t>(x) * stride + best_b] = vv;
            }
            db[best_b] = 0.0f;
            vb[best_b] = 0.0f;
        }
    }

    // Final 3 clusters: 0, 1, 2 -> join to final degree-3 internal node
    double d01 = D[0 * stride + 1];
    double d02 = D[0 * stride + 2];
    double d12 = D[1 * stride + 2];
    double l0 = 0.5 * (d01 + d02 - d12);
    double l1 = 0.5 * (d01 + d12 - d02);
    double l2 = 0.5 * (d02 + d12 - d01);

    int root_node = next_internal++;
    tree.add_edge(next_edge++, root_node, cluster_node[0], std::max(BL_MIN, l0));
    tree.add_edge(next_edge++, root_node, cluster_node[1], std::max(BL_MIN, l1));
    tree.add_edge(next_edge++, root_node, cluster_node[2], std::max(BL_MIN, l2));

    return tree;
}

} // namespace crestml
