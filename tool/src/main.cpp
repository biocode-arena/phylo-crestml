#include "alignment.hpp"
#include "bionj.hpp"
#include "likelihood.hpp"
#include "models.hpp"
#include "search.hpp"
#include "tree.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <msa.fasta> <out.nwk> <threads>\n", argv[0]);
        return 1;
    }

    const std::string msa_path = argv[1];
    const std::string out_path = argv[2];
    const int threads = std::max(1, std::atoi(argv[3]));
    omp_set_num_threads(threads);

    auto t_start = std::chrono::steady_clock::now();
    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    try {
        // 1. Load alignment, auto-detect DNA vs Protein, deduplicate identical sequences, compress patterns
        crestml::Alignment aln = crestml::Alignment::load_fasta(msa_path);
        std::fprintf(stderr, "[CrestML] Loaded %d sequences (%d unique), length %d (%d patterns), type=%s, threads=%d [%.2fs]\n",
                     aln.n_orig_taxa, aln.n_taxa, aln.raw_length, aln.n_patterns,
                     aln.is_protein ? "Protein (LG+G4)" : "DNA (GTR+G4)",
                     threads, elapsed_sec());

        // Handle trivial N_uniq <= 2 immediately
        if (aln.n_taxa <= 2) {
            crestml::SubstModel init_m = aln.is_protein
                ? crestml::SubstModel::make_lg(nullptr, 1.0)
                : crestml::SubstModel::make_gtr(aln.init_gtr_rates, aln.empirical_pi, 1.0);
            double pair_d = 0.01;
            crestml::Tree trivial_tree = crestml::build_bionj_tree(aln, init_m, pair_d);
            trivial_tree.write_newick_file(out_path, aln, pair_d);
            std::fprintf(stderr, "[CrestML] Wrote trivial tree (unique taxa=%d) [%.2fs]\n", aln.n_taxa, elapsed_sec());
            return 0;
        }

        const int N = aln.n_taxa;

        // 2. Initial substitution model + initial BioNJ starting tree
        crestml::SubstModel init_model = aln.is_protein
            ? crestml::SubstModel::make_lg(nullptr, 0.8)
            : crestml::SubstModel::make_gtr(aln.init_gtr_rates, aln.empirical_pi, 0.8);

        double dummy_d = 0.01;
        crestml::Tree tree = crestml::build_bionj_tree(aln, init_model, dummy_d);
        std::fprintf(stderr, "[CrestML] Built initial BioNJ starting tree [%.2fs]\n", elapsed_sec());

        // 3. Initialize Likelihood Engine, optimize initial branch lengths & substitution model + Gamma alpha
        crestml::LikelihoodEngine eng(aln, init_model, threads);
        double cur_lnL = eng.optimize_all_branches(tree, 5);
        cur_lnL = eng.optimize_model_parameters(tree, true);
        cur_lnL = eng.optimize_all_branches(tree, 6);
        std::fprintf(stderr, "[CrestML] Initial ML model+branch opt: lnL=%.4f, alpha=%.4f [%.2fs]\n",
                     cur_lnL, eng.model.alpha, elapsed_sec());

        const size_t worker_bytes = static_cast<size_t>(std::max(0, N - 2) + 14) * eng.bytes_per_clv_buf();

        // 4. Diverse Starting Tree Pool (N <= 2500):
        //    Combine initial BioNJ + ML-model-refined BioNJ + Poisson bootstrap BioNJ candidates
        if (N <= 2500) {
            const bool include_boot = (N <= 1800) && (!eng.is_site_parallel());
            const int n_start_cands = include_boot ? 4 : 2;
            std::vector<crestml::Tree> start_trees(n_start_cands);
            std::vector<double> start_lnLs(n_start_cands, -1e300);

            start_trees[0] = std::move(tree);
            start_lnLs[0] = cur_lnL;

            // Candidate 1: BioNJ under ML-estimated substitution model & Gamma alpha
            start_trees[1] = crestml::build_bionj_tree(aln, eng.model, dummy_d);

            // Candidates 2..3: Bootstrap-reweighted BioNJ to diversify deep backbone splits
            if (include_boot) {
                std::mt19937_64 boot_rng(20261111ULL ^ static_cast<uint64_t>(N * 131 + aln.n_patterns));
                std::vector<double> boot_wt(aln.n_patterns);
                for (int b = 2; b < n_start_cands; ++b) {
                    for (int p = 0; p < aln.n_patterns; ++p) {
                        std::poisson_distribution<int> pois(static_cast<double>(aln.weight[p]));
                        boot_wt[p] = static_cast<double>(pois(boot_rng));
                    }
                    start_trees[b] = crestml::build_bionj_tree(aln, eng.model, dummy_d, &boot_wt);
                }
            }

            const bool par_start = (!eng.is_site_parallel()) && (threads > 1) &&
                                   (static_cast<size_t>(n_start_cands) * worker_bytes <= 3000ULL * 1024ULL * 1024ULL);

            if (par_start) {
                #pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(threads, n_start_cands))
                for (int m = 0; m < n_start_cands; ++m) {
                    crestml::LikelihoodEngine loc_eng(aln, eng.model, 1);
                    crestml::TreeSearcher loc_searcher(loc_eng, 20261111ULL + static_cast<uint64_t>(m) * 7919ULL);
                    double lnl = (m == 0) ? loc_eng.tree_lnL(start_trees[m])
                                          : loc_eng.optimize_all_branches(start_trees[m], 5);
                    loc_searcher.nni_hill_climb(start_trees[m], lnl, 6, true);
                    start_lnLs[m] = lnl;
                }
            } else {
                crestml::TreeSearcher tmp_searcher(eng, 20261111ULL);
                for (int m = 0; m < n_start_cands; ++m) {
                    eng.invalidate_all();
                    double lnl = (m == 0) ? eng.tree_lnL(start_trees[m])
                                          : eng.optimize_all_branches(start_trees[m], 5);
                    tmp_searcher.nni_hill_climb(start_trees[m], lnl, 5, true);
                    start_lnLs[m] = lnl;
                }
            }

            int best_m = 0;
            for (int m = 1; m < n_start_cands; ++m) {
                if (start_lnLs[m] > start_lnLs[best_m] + 1e-3) {
                    best_m = m;
                }
            }
            if (best_m != 0) {
                std::fprintf(stderr, "[CrestML] Starting pool candidate #%d improved topology: %.4f -> %.4f [%.2fs]\n",
                             best_m, start_lnLs[0], start_lnLs[best_m], elapsed_sec());
            }
            tree = std::move(start_trees[best_m]);
            cur_lnL = start_lnLs[best_m];
            eng.invalidate_all();
        }

        crestml::TreeSearcher searcher(eng, 20261111ULL);

        // 5. Initial NNI hill-climbing to local NNI optimum
        int nni1 = searcher.nni_hill_climb(tree, cur_lnL, 20, true);
        std::fprintf(stderr, "[CrestML] Phase 1 NNI: %d moves, lnL=%.4f [%.2fs]\n",
                     nni1, cur_lnL, elapsed_sec());

        // Re-refine model parameters after initial topology cleanup
        cur_lnL = eng.optimize_model_parameters(tree, true);
        cur_lnL = eng.optimize_all_branches(tree, 5);

        // 6. Convergent Best-First / Batch-Parallel ML SPR + NNI hill-climbing rounds
        const bool is_supermatrix = (aln.n_patterns >= 10000);
        int spr_radius = (N <= 800) ? 24 : (N <= 3000 ? 20 : 16);
        int spr_max_cands = is_supermatrix ? 24 : ((N <= 800) ? 48 : (N <= 3000 ? 36 : 26));
        int max_spr_rounds = is_supermatrix ? 5 : ((N <= 800) ? 8 : 7);
        double soft_time_budget = (N <= 2500) ? 3600.0 : 18000.0; // Well below 2h / 12h caps

        for (int round = 0; round < max_spr_rounds; ++round) {
            if (elapsed_sec() > soft_time_budget * 0.65) break;
            auto t_spr0 = std::chrono::steady_clock::now();

            int spr_moves = searcher.spr_round(tree, cur_lnL, spr_radius, spr_max_cands, 30.0);
            int nni_moves = searcher.nni_hill_climb(tree, cur_lnL, 12, true);
            cur_lnL = eng.optimize_all_branches(tree, 5);

            double spr_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_spr0).count();
            std::fprintf(stderr, "[CrestML] SPR+NNI round %d: spr=%d, nni=%d, lnL=%.4f (%.2fs) [%.2fs]\n",
                         round + 1, spr_moves, nni_moves, cur_lnL, spr_dt, elapsed_sec());

            if (round == 0 && (spr_moves + nni_moves) > 0) {
                cur_lnL = eng.optimize_model_parameters(tree, false); // Re-tune alpha
            }
            if (spr_moves == 0 && nni_moves == 0) break;
        }
        searcher.release_dart_pool();

        // 7. Iterated Stochastic NNI Perturbation + Hill-Climbing (Parallel Island Search when narrow/medium!)
        crestml::Tree best_tree = tree;
        double best_lnL = cur_lnL;
        if (searcher.edge_nni_support.empty()) {
            searcher.nni_sweep(best_tree, best_lnL, true);
        }
        std::vector<double> best_support = searcher.edge_nni_support;
        bool improved_in_perturbation = false;

        const int wave_width = std::min(threads, 8);
        const bool par_islands = (!eng.is_site_parallel()) && (wave_width > 1) && (N <= 2500) &&
                                 (static_cast<size_t>(wave_width) * worker_bytes <= 3000ULL * 1024ULL * 1024ULL);

        if (par_islands) {
            const int max_waves = (N <= 300) ? 3 : 2;
            const double fracs[8] = {0.18, 0.24, 0.30, 0.36, 0.20, 0.28, 0.34, 0.42};

            std::vector<std::unique_ptr<crestml::LikelihoodEngine>> w_engs(wave_width);
            for (int w = 0; w < wave_width; ++w) {
                w_engs[w] = std::make_unique<crestml::LikelihoodEngine>(aln, eng.model, 1);
            }

            for (int wave = 0; wave < max_waves; ++wave) {
                if (elapsed_sec() > soft_time_budget * 0.85) break;

                std::vector<crestml::Tree> cand_trees(wave_width, best_tree);
                std::vector<double> cand_lnLs(wave_width, -1e300);
                std::vector<std::vector<double>> cand_supports(wave_width);

                #pragma omp parallel for schedule(dynamic, 1) num_threads(wave_width)
                for (int k = 0; k < wave_width; ++k) {
                    crestml::LikelihoodEngine& loc_eng = *w_engs[k];
                    loc_eng.invalidate_all();
                    uint64_t seed = 20261111ULL + static_cast<uint64_t>(wave * 131 + k + 1) * 99991ULL;
                    crestml::TreeSearcher loc_s(loc_eng, seed);
                    loc_s.edge_nni_support = best_support;

                    int pert = loc_s.perturb_weak_branches(cand_trees[k], fracs[k % 8], 4.0);
                    if (pert == 0) continue;

                    double lnl = loc_eng.optimize_all_branches(cand_trees[k], 4);
                    loc_s.nni_hill_climb(cand_trees[k], lnl, 18, true);
                    if (lnl > best_lnL - 5.0 && N <= 2000) {
                        loc_s.spr_sweep(cand_trees[k], lnl, std::min(16, spr_radius), 28, 24.0);
                        loc_s.nni_hill_climb(cand_trees[k], lnl, 8, true);
                    }
                    lnl = loc_eng.optimize_all_branches(cand_trees[k], 5);
                    cand_lnLs[k] = lnl;
                    cand_supports[k] = std::move(loc_s.edge_nni_support);
                }

                int win_k = -1;
                double win_lnL = best_lnL + 1e-3;
                for (int k = 0; k < wave_width; ++k) {
                    if (cand_lnLs[k] > win_lnL) {
                        win_lnL = cand_lnLs[k];
                        win_k = k;
                    }
                }
                if (win_k != -1) {
                    std::fprintf(stderr, "[CrestML] Parallel perturbation wave %d (traj %d/%d) improved tree: %.4f -> %.4f [%.2fs]\n",
                                 wave + 1, win_k + 1, wave_width, best_lnL, win_lnL, elapsed_sec());
                    best_lnL = win_lnL;
                    best_tree = std::move(cand_trees[win_k]);
                    if (!cand_supports[win_k].empty()) {
                        best_support = std::move(cand_supports[win_k]);
                    }
                    improved_in_perturbation = true;
                } else {
                    break;
                }
            }
        } else {
            int max_ils_iters = is_supermatrix ? 2 : ((N <= 1500) ? 6 : (N <= 4000 ? 3 : 2));
            int max_no_improve = is_supermatrix ? 1 : 3;
            int no_improve_streak = 0;

            for (int iter = 0; iter < max_ils_iters; ++iter) {
                if (elapsed_sec() > soft_time_budget * 0.85) break;
                double t_iter0 = elapsed_sec();

                crestml::Tree cand_tree = best_tree;
                searcher.edge_nni_support = best_support;
                double frac = (iter % 2 == 0) ? 0.24 : 0.34;
                int pert = searcher.perturb_weak_branches(cand_tree, frac, 4.0);
                if (pert == 0) break;

                double cand_lnL = eng.optimize_all_branches(cand_tree, 4);
                searcher.nni_hill_climb(cand_tree, cand_lnL, 16, true);
                if (cand_lnL > best_lnL - 5.0 && N <= 3000 && !is_supermatrix) {
                    searcher.spr_round(cand_tree, cand_lnL, std::min(14, spr_radius), 24, 24.0);
                    searcher.nni_hill_climb(cand_tree, cand_lnL, 8, true);
                }
                cand_lnL = eng.optimize_all_branches(cand_tree, 5);

                if (cand_lnL > best_lnL + 1e-3) {
                    std::fprintf(stderr, "[CrestML] Perturbation %d improved tree: %.4f -> %.4f [%.2fs]\n",
                                 iter + 1, best_lnL, cand_lnL, elapsed_sec());
                    best_lnL = cand_lnL;
                    best_tree = std::move(cand_tree);
                    best_support = searcher.edge_nni_support;
                    improved_in_perturbation = true;
                    no_improve_streak = 0;
                } else {
                    ++no_improve_streak;
                    if (no_improve_streak >= max_no_improve) break;
                }
                if (elapsed_sec() - t_iter0 > soft_time_budget * 0.12) break;
            }
            searcher.release_dart_pool();
        }

        tree = std::move(best_tree);
        cur_lnL = best_lnL;
        eng.invalidate_all();

        if (improved_in_perturbation && elapsed_sec() < soft_time_budget * 0.90) {
            int post_spr = searcher.spr_round(tree, cur_lnL, std::min(18, spr_radius), std::min(32, spr_max_cands), 26.0);
            int post_nni = searcher.nni_hill_climb(tree, cur_lnL, 10, true);
            searcher.release_dart_pool();
            if (post_spr + post_nni > 0) {
                std::fprintf(stderr, "[CrestML] Post-perturbation SPR+NNI polish: spr=%d, nni=%d, lnL=%.4f [%.2fs]\n",
                             post_spr, post_nni, cur_lnL, elapsed_sec());
            }
        }

        // 8. Final model polish + high-precision branch length optimization
        cur_lnL = eng.optimize_model_parameters(tree, true);
        cur_lnL = eng.optimize_all_branches(tree, 8);
        cur_lnL = eng.optimize_all_branches(tree, 8);

        eng.invalidate_all();
        double verify_fresh = eng.tree_lnL(tree);
        std::fprintf(stderr, "[CrestML] Final lnL=%.4f (fresh verify=%.4f), alpha=%.4f [%.2fs]\n",
                     cur_lnL, verify_fresh, eng.model.alpha, elapsed_sec());

        // 9. Write output Newick tree (with exact binary resolution of any identical input sequences)
        tree.write_newick_file(out_path, aln);
        std::fprintf(stderr, "[CrestML] Wrote output Newick to %s [total %.2fs]\n", out_path.c_str(), elapsed_sec());
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[CrestML] ERROR: %s\n", ex.what());
        return 1;
    }
}
