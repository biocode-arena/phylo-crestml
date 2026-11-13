#pragma once

#include "likelihood.hpp"
#include "tree.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <omp.h>
#include <random>
#include <vector>

namespace crestml {

struct SearchStats {
    int nni_moves = 0;
    int spr_moves = 0;
    double final_lnL = 0.0;
};

class TreeSearcher {
public:
    LikelihoodEngine& eng;
    std::mt19937_64 rng;

    // Per-edge NNI support delta (lnL_best - lnL_second_best) for targeted stochastic perturbation
    std::vector<double> edge_nni_support;

    // Reusable CLV & eigenspace workspaces (eliminates repeated mmap/munmap page faults)
    std::vector<CLVBuf> spr_frontier;
    std::vector<CLVBuf> dart_clv;
    std::vector<std::vector<double>> thr_A;
    std::vector<std::vector<double>> thr_wt;
    std::vector<std::vector<int>> thr_pats;

    explicit TreeSearcher(LikelihoodEngine& engine, uint64_t seed = 20261111ULL)
        : eng(engine),
          rng(seed),
          thr_A(engine.n_threads),
          thr_wt(engine.n_threads),
          thr_pats(engine.n_threads) {}

    void release_dart_pool() noexcept {
        std::vector<CLVBuf>().swap(dart_clv);
    }

    struct PruneDart {
        int p;
        int s;
        int es;
    };

    struct RegraftCand {
        int et;             // target edge id in T \ S
        int x;              // near endpoint (toward prune site)
        int y;              // far endpoint (away from prune site)
        int depth;          // topological distance from merged edge (depth >= 2 are non-NNI SPRs)
        int clv_x_idx;      // index in frontier_clv holding CLV of x toward y in T \ S
        int prev_cand_idx;  // parent in walk for exact path invalidation on accept
        double fast_lnL;
    };

    static void collect_prune_darts(const Tree& tree, int N, std::vector<PruneDart>& darts) {
        std::vector<int> post_order;
        post_order.reserve(tree.n_nodes);
        std::vector<int> parent(tree.n_nodes, -1);
        std::vector<int> parent_edge(tree.n_nodes, -1);
        post_order.push_back(N);
        for (size_t idx = 0; idx < post_order.size(); ++idx) {
            int u = post_order[idx];
            for (int i = 0; i < tree.deg[u]; ++i) {
                int v = tree.adj[u][i].to;
                if (v != parent[u]) {
                    parent[v] = u;
                    parent_edge[v] = tree.adj[u][i].edge;
                    post_order.push_back(v);
                }
            }
        }
        std::vector<int> sub_leaves(tree.n_nodes, 0);
        for (int idx = static_cast<int>(post_order.size()) - 1; idx >= 0; --idx) {
            int u = post_order[idx];
            if (u < N) sub_leaves[u] = 1;
            else {
                int s = 0;
                for (int i = 0; i < 3; ++i) {
                    int v = tree.adj[u][i].to;
                    if (v != parent[u]) s += sub_leaves[v];
                }
                sub_leaves[u] = s;
            }
        }

        darts.clear();
        darts.reserve(tree.n_edges);
        for (int v_idx = 1; v_idx < static_cast<int>(post_order.size()); ++v_idx) {
            int c = post_order[v_idx];
            int par = parent[c];
            int eid = parent_edge[c];
            int sz_c = sub_leaves[c];
            int sz_par = N - sz_c;
            if (sz_c <= sz_par) {
                if (par >= N && sz_par >= 3) darts.push_back({par, c, eid});
            } else {
                if (c >= N && sz_c >= 3) darts.push_back({c, par, eid});
            }
        }
    }

    static void mark_radius2_internal_edges(const Tree& tree, int N, int u, int v, std::vector<uint8_t>& active) {
        int seeds[2] = {u, v};
        for (int s0 : seeds) {
            if (s0 < N) continue;
            for (int i = 0; i < tree.deg[s0]; ++i) {
                int e1 = tree.adj[s0][i].edge;
                int n1 = tree.adj[s0][i].to;
                if (n1 >= N) {
                    active[e1] = 1;
                    for (int j = 0; j < tree.deg[n1]; ++j) {
                        int e2 = tree.adj[n1][j].edge;
                        int n2 = tree.adj[n1][j].to;
                        if (n2 >= N) {
                            active[e2] = 1;
                            for (int k = 0; k < tree.deg[n2]; ++k) {
                                int e3 = tree.adj[n2][k].edge;
                                int n3 = tree.adj[n2][k].to;
                                if (n3 >= N) active[e3] = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // Thread-safe / explicit-workspace NNI configuration evaluator
    double eval_nni_config_ws(int a, double& ta, const CLVBuf* ba,
                              int c, double& tc, const CLVBuf* bc,
                              int b, double& tb, const CLVBuf* bb,
                              int d, double& td, const CLVBuf* bd,
                              double& t_center, double ref_lnL, bool full_5branch,
                              CLVBuf& su, CLVBuf& sv, CLVBuf& stmp,
                              std::vector<double>& ws_A, std::vector<double>& ws_wt,
                              std::vector<int>& ws_pats, bool allow_omp) const {
        const int N = eng.aln.n_taxa;

        eng.compute_clv(su, a, ta, ba, c, tc, bc, allow_omp);
        eng.compute_clv(sv, b, tb, bb, d, td, bd, allow_omp);

        double lnl = 0.0;
        t_center = eng.optimize_edge_length_ws(N, &su, N, &sv, t_center, 5, lnl, ws_A, ws_wt, ws_pats, allow_omp);

        if (full_5branch && lnl > ref_lnL - 4.5) {
            eng.compute_clv(stmp, N, t_center, &sv, c, tc, bc, allow_omp);
            ta = eng.optimize_edge_length_ws(a, ba, N, &stmp, ta, 4, lnl, ws_A, ws_wt, ws_pats, allow_omp);

            eng.compute_clv(stmp, N, t_center, &sv, a, ta, ba, allow_omp);
            tc = eng.optimize_edge_length_ws(c, bc, N, &stmp, tc, 4, lnl, ws_A, ws_wt, ws_pats, allow_omp);

            eng.compute_clv(su, a, ta, ba, c, tc, bc, allow_omp);

            eng.compute_clv(stmp, N, t_center, &su, d, td, bd, allow_omp);
            tb = eng.optimize_edge_length_ws(b, bb, N, &stmp, tb, 4, lnl, ws_A, ws_wt, ws_pats, allow_omp);

            eng.compute_clv(stmp, N, t_center, &su, b, tb, bb, allow_omp);
            td = eng.optimize_edge_length_ws(d, bd, N, &stmp, td, 4, lnl, ws_A, ws_wt, ws_pats, allow_omp);

            eng.compute_clv(sv, b, tb, bb, d, td, bd, allow_omp);

            t_center = eng.optimize_edge_length_ws(N, &su, N, &sv, t_center, 5, lnl, ws_A, ws_wt, ws_pats, allow_omp);
        }
        return lnl;
    }

    double eval_nni_config(int a, double& ta, const CLVBuf* ba,
                           int c, double& tc, const CLVBuf* bc,
                           int b, double& tb, const CLVBuf* bb,
                           int d, double& td, const CLVBuf* bd,
                           double& t_center, double ref_lnL, bool full_5branch) {
        return eval_nni_config_ws(a, ta, ba, c, tc, bc, b, tb, bb, d, td, bd,
                                  t_center, ref_lnL, full_5branch,
                                  eng.scratch[0], eng.scratch[1], eng.scratch[2],
                                  eng.eig_flat_A, eng.eig_active_wt, eng.eig_pats, true);
    }

    // Sequential / Site-Parallel NNI sweep over a filtered set of active internal edges (DFS ordered)
    int nni_sweep_filtered(Tree& tree, double& cur_lnL, const std::vector<uint8_t>* active_mask,
                           std::vector<uint8_t>* next_active, bool full_5branch = true) {
        const int N = eng.aln.n_taxa;
        if (N < 4) return 0;

        if (static_cast<int>(edge_nni_support.size()) != tree.n_edges) {
            edge_nni_support.assign(tree.n_edges, 1e9);
        }

        std::vector<int> int_edges;
        int_edges.reserve(N - 3);
        std::vector<std::pair<int, int>> st;
        st.push_back({N, -1});
        while (!st.empty()) {
            auto [u, p] = st.back();
            st.pop_back();
            for (int i = 0; i < tree.deg[u]; ++i) {
                int v = tree.adj[u][i].to;
                int eid = tree.adj[u][i].edge;
                if (v != p && v >= N) {
                    if (!active_mask || (*active_mask)[eid]) {
                        int_edges.push_back(eid);
                    }
                    st.push_back({v, u});
                }
            }
        }

        int accepted = 0;
        for (int eid : int_edges) {
            int u = tree.edges[eid].u;
            int v = tree.edges[eid].v;
            if (u < N || v < N) continue;

            const CLVBuf* bu = eng.ensure_clv(tree, u, eid);
            const CLVBuf* bv = eng.ensure_clv(tree, v, eid);

            double lnl0 = 0.0;
            double t0 = eng.optimize_edge_length(u, bu, v, bv, tree.edges[eid].len, 5, lnl0);
            tree.edges[eid].len = t0;
            cur_lnL = lnl0;

            int u_slots[2], v_slots[2];
            int uc = 0, vc = 0;
            for (int i = 0; i < 3; ++i) {
                if (tree.adj[u][i].edge != eid) u_slots[uc++] = i;
                if (tree.adj[v][i].edge != eid) v_slots[vc++] = i;
            }
            Adj adj_a = tree.adj[u][u_slots[0]];
            Adj adj_b = tree.adj[u][u_slots[1]];
            Adj adj_c = tree.adj[v][v_slots[0]];
            Adj adj_d = tree.adj[v][v_slots[1]];

            const CLVBuf* ba = eng.ensure_clv(tree, adj_a.to, adj_a.edge);
            const CLVBuf* bb = eng.ensure_clv(tree, adj_b.to, adj_b.edge);
            const CLVBuf* bc = eng.ensure_clv(tree, adj_c.to, adj_c.edge);
            const CLVBuf* bd = eng.ensure_clv(tree, adj_d.to, adj_d.edge);

            double ta0 = tree.edges[adj_a.edge].len;
            double tb0 = tree.edges[adj_b.edge].len;
            double tc0 = tree.edges[adj_c.edge].len;
            double td0 = tree.edges[adj_d.edge].len;

            double ta1 = ta0, tc1 = tc0, tb1 = tb0, td1 = td0, t_c1 = std::max(0.01, t0);
            double lnl1 = eval_nni_config(adj_a.to, ta1, ba, adj_c.to, tc1, bc,
                                          adj_b.to, tb1, bb, adj_d.to, td1, bd,
                                          t_c1, lnl0, full_5branch);

            double ta2 = ta0, td2 = td0, tb2 = tb0, tc2 = tc0, t_c2 = std::max(0.01, t0);
            double lnl2 = eval_nni_config(adj_a.to, ta2, ba, adj_d.to, td2, bd,
                                          adj_b.to, tb2, bb, adj_c.to, tc2, bc,
                                          t_c2, std::max(lnl0, lnl1), full_5branch);

            if (full_5branch && std::max(lnl1, lnl2) > lnl0 - 0.35) {
                double ta_cur = ta0, tb_cur = tb0, tc_cur = tc0, td_cur = td0, t_cur = t0;
                double lnl0_polished = eval_nni_config(adj_a.to, ta_cur, ba, adj_b.to, tb_cur, bb,
                                                       adj_c.to, tc_cur, bc, adj_d.to, td_cur, bd,
                                                       t_cur, lnl0, true);
                if (lnl0_polished > lnl0) {
                    lnl0 = lnl0_polished;
                    tree.edges[eid].len = t_cur;
                    tree.edges[adj_a.edge].len = ta_cur;
                    tree.edges[adj_b.edge].len = tb_cur;
                    tree.edges[adj_c.edge].len = tc_cur;
                    tree.edges[adj_d.edge].len = td_cur;
                    eng.invalidate_node(u);
                    eng.invalidate_node(v);
                    cur_lnL = lnl0;
                }
            }

            double scores[3] = {lnl0, lnl1, lnl2};
            std::sort(scores, scores + 3);
            edge_nni_support[eid] = scores[2] - scores[1];

            if (lnl1 > lnl0 + 1e-4 && lnl1 >= lnl2) {
                tree.apply_nni_swap(u, v, u_slots[1], v_slots[0]);
                tree.edges[eid].len = t_c1;
                tree.edges[adj_a.edge].len = ta1;
                tree.edges[adj_b.edge].len = tb1;
                tree.edges[adj_c.edge].len = tc1;
                tree.edges[adj_d.edge].len = td1;
                eng.invalidate_node(u);
                eng.invalidate_node(v);
                cur_lnL = lnl1;
                ++accepted;
                if (next_active) mark_radius2_internal_edges(tree, N, u, v, *next_active);
            } else if (lnl2 > lnl0 + 1e-4 && lnl2 > lnl1) {
                tree.apply_nni_swap(u, v, u_slots[1], v_slots[1]);
                tree.edges[eid].len = t_c2;
                tree.edges[adj_a.edge].len = ta2;
                tree.edges[adj_b.edge].len = tb2;
                tree.edges[adj_c.edge].len = tc2;
                tree.edges[adj_d.edge].len = td2;
                eng.invalidate_node(u);
                eng.invalidate_node(v);
                cur_lnL = lnl2;
                ++accepted;
                if (next_active) mark_radius2_internal_edges(tree, N, u, v, *next_active);
            }
        }
        return accepted;
    }

    int nni_sweep(Tree& tree, double& cur_lnL, bool full_5branch = true) {
        edge_nni_support.assign(tree.n_edges, 1e9);
        return nni_sweep_filtered(tree, cur_lnL, nullptr, nullptr, full_5branch);
    }

    // Precompute all 3*(N-2) directed internal dart CLVs in exact 2-pass level-parallel Bottom-Up + Top-Down order
    void compute_all_dart_clvs(const Tree& tree) {
        const int N = eng.aln.n_taxa;
        const int n_int = N - 2;
        if (n_int <= 0) return;

        size_t needed = static_cast<size_t>(3 * n_int);
        if (dart_clv.size() < needed) {
            size_t old_sz = dart_clv.size();
            dart_clv.resize(needed);
            for (size_t i = old_sz; i < needed; ++i) {
                dart_clv[i].allocate(eng.aln.n_patterns, eng.aln.n_words, eng.aln.n_states);
            }
        }

        const int root = N;
        std::vector<int> parent(tree.n_nodes, -1);
        std::vector<int> up_slot(n_int, -1);
        std::vector<int> down_slot_in_parent(n_int, -1);
        std::vector<std::vector<int>> levels;

        parent[root] = root;
        levels.push_back({root});
        while (!levels.back().empty()) {
            std::vector<int> next_lvl;
            for (int u : levels.back()) {
                for (int d = 0; d < 3; ++d) {
                    int v = tree.adj[u][d].to;
                    int eid = tree.adj[u][d].edge;
                    if (v >= N && parent[v] == -1) {
                        parent[v] = u;
                        down_slot_in_parent[v - N] = d;
                        for (int vd = 0; vd < 3; ++vd) {
                            if (tree.adj[v][vd].edge == eid) {
                                up_slot[v - N] = vd;
                                break;
                            }
                        }
                        next_lvl.push_back(v);
                    }
                }
            }
            if (!next_lvl.empty()) levels.push_back(std::move(next_lvl));
            else break;
        }

        for (int lvl = static_cast<int>(levels.size()) - 1; lvl >= 1; --lvl) {
            const auto& nodes = levels[lvl];
            const int cnt = static_cast<int>(nodes.size());
            #pragma omp parallel for schedule(dynamic, 4) num_threads(eng.n_threads) if (cnt >= 8 && eng.n_threads > 1)
            for (int idx = 0; idx < cnt; ++idx) {
                int u = nodes[idx];
                int u_int = u - N;
                int ud = up_slot[u_int];
                int d1 = (ud + 1) % 3;
                int d2 = (ud + 2) % 3;
                Adj a1 = tree.adj[u][d1];
                Adj a2 = tree.adj[u][d2];
                const CLVBuf* b1 = (a1.to >= N) ? &dart_clv[static_cast<size_t>(3 * (a1.to - N) + up_slot[a1.to - N])] : nullptr;
                const CLVBuf* b2 = (a2.to >= N) ? &dart_clv[static_cast<size_t>(3 * (a2.to - N) + up_slot[a2.to - N])] : nullptr;
                eng.compute_clv(dart_clv[static_cast<size_t>(3 * u_int + ud)],
                                a1.to, tree.edges[a1.edge].len, b1,
                                a2.to, tree.edges[a2.edge].len, b2, false);
            }
        }

        for (int lvl = 0; lvl < static_cast<int>(levels.size()); ++lvl) {
            const auto& nodes = levels[lvl];
            const int cnt = static_cast<int>(nodes.size());
            #pragma omp parallel for schedule(dynamic, 4) num_threads(eng.n_threads) if (cnt >= 4 && eng.n_threads > 1)
            for (int idx = 0; idx < cnt; ++idx) {
                int u = nodes[idx];
                int u_int = u - N;
                int ud = (lvl == 0) ? -1 : up_slot[u_int];
                for (int dir = 0; dir < 3; ++dir) {
                    if (dir == ud) continue;
                    int d1 = (dir + 1) % 3;
                    int d2 = (dir + 2) % 3;
                    Adj a1 = tree.adj[u][d1];
                    Adj a2 = tree.adj[u][d2];

                    auto resolve_buf = [&](int slot, const Adj& ak) -> const CLVBuf* {
                        if (ak.to < N) return nullptr;
                        if (slot == ud) {
                            return &dart_clv[static_cast<size_t>(3 * (parent[u] - N) + down_slot_in_parent[u_int])];
                        }
                        return &dart_clv[static_cast<size_t>(3 * (ak.to - N) + up_slot[ak.to - N])];
                    };

                    eng.compute_clv(dart_clv[static_cast<size_t>(3 * u_int + dir)],
                                    a1.to, tree.edges[a1.edge].len, resolve_buf(d1, a1),
                                    a2.to, tree.edges[a2.edge].len, resolve_buf(d2, a2), false);
                }
            }
        }
    }

    // Parallel Non-Overlapping Batch NNI sweep across all CPU threads!
    int nni_sweep_parallel(Tree& tree, double& cur_lnL, const std::vector<int>& active_eids,
                           std::vector<uint8_t>& next_active, bool full_5branch) {
        const int N = eng.aln.n_taxa;
        const int n_act = static_cast<int>(active_eids.size());
        if (n_act == 0) return 0;

        if (static_cast<int>(edge_nni_support.size()) != tree.n_edges) {
            edge_nni_support.assign(tree.n_edges, 1e9);
        }

        compute_all_dart_clvs(tree);

        auto get_dart_clv = [&](int node, int out_edge) -> const CLVBuf* {
            if (node < N) return nullptr;
            int u_int = node - N;
            for (int d = 0; d < 3; ++d) {
                if (tree.adj[node][d].edge == out_edge) {
                    return &dart_clv[static_cast<size_t>(3 * u_int + d)];
                }
            }
            return nullptr;
        };

        struct ProposedNNI {
            double gain = -1e300;
            int eid = -1;
            int u = -1, v = -1;
            int u_slot = -1, v_slot = -1;
            int a = -1, b = -1, c = -1, d = -1;
            int ea = -1, eb = -1, ec = -1, ed = -1;
            double tc_new = 0.01;
            double ta = 0.01, tb = 0.01, tc = 0.01, td = 0.01;
        };
        std::vector<ProposedNNI> props(n_act);

        #pragma omp parallel for schedule(dynamic, 8) num_threads(eng.n_threads)
        for (int idx = 0; idx < n_act; ++idx) {
            int tid = omp_get_thread_num();
            CLVBuf& su   = eng.scratch[3 * tid + 0];
            CLVBuf& sv   = eng.scratch[3 * tid + 1];
            CLVBuf& stmp = eng.scratch[3 * tid + 2];
            auto& loc_A    = thr_A[tid];
            auto& loc_wt   = thr_wt[tid];
            auto& loc_pats = thr_pats[tid];

            int eid = active_eids[idx];
            int u = tree.edges[eid].u;
            int v = tree.edges[eid].v;
            if (u < N || v < N) continue;

            const CLVBuf* bu = get_dart_clv(u, eid);
            const CLVBuf* bv = get_dart_clv(v, eid);

            double lnl0 = 0.0;
            double t0 = eng.optimize_edge_length_ws(
                u, bu, v, bv, tree.edges[eid].len, 5, lnl0, loc_A, loc_wt, loc_pats, false);

            int u_slots[2], v_slots[2];
            int uc = 0, vc = 0;
            for (int i = 0; i < 3; ++i) {
                if (tree.adj[u][i].edge != eid) u_slots[uc++] = i;
                if (tree.adj[v][i].edge != eid) v_slots[vc++] = i;
            }
            Adj adj_a = tree.adj[u][u_slots[0]];
            Adj adj_b = tree.adj[u][u_slots[1]];
            Adj adj_c = tree.adj[v][v_slots[0]];
            Adj adj_d = tree.adj[v][v_slots[1]];

            const CLVBuf* ba = get_dart_clv(adj_a.to, adj_a.edge);
            const CLVBuf* bb = get_dart_clv(adj_b.to, adj_b.edge);
            const CLVBuf* bc = get_dart_clv(adj_c.to, adj_c.edge);
            const CLVBuf* bd = get_dart_clv(adj_d.to, adj_d.edge);

            double ta0 = tree.edges[adj_a.edge].len;
            double tb0 = tree.edges[adj_b.edge].len;
            double tc0 = tree.edges[adj_c.edge].len;
            double td0 = tree.edges[adj_d.edge].len;

            double ta1 = ta0, tc1 = tc0, tb1 = tb0, td1 = td0, t_c1 = std::max(0.01, t0);
            double lnl1 = eval_nni_config_ws(
                adj_a.to, ta1, ba, adj_c.to, tc1, bc,
                adj_b.to, tb1, bb, adj_d.to, td1, bd,
                t_c1, lnl0, full_5branch, su, sv, stmp, loc_A, loc_wt, loc_pats, false);

            double ta2 = ta0, td2 = td0, tb2 = tb0, tc2 = tc0, t_c2 = std::max(0.01, t0);
            double lnl2 = eval_nni_config_ws(
                adj_a.to, ta2, ba, adj_d.to, td2, bd,
                adj_b.to, tb2, bb, adj_c.to, tc2, bc,
                t_c2, std::max(lnl0, lnl1), full_5branch, su, sv, stmp, loc_A, loc_wt, loc_pats, false);

            if (full_5branch && std::max(lnl1, lnl2) > lnl0 - 0.35) {
                double ta_cur = ta0, tb_cur = tb0, tc_cur = tc0, td_cur = td0, t_cur = t0;
                double lnl0_p = eval_nni_config_ws(
                    adj_a.to, ta_cur, ba, adj_b.to, tb_cur, bb,
                    adj_c.to, tc_cur, bc, adj_d.to, td_cur, bd,
                    t_cur, lnl0, true, su, sv, stmp, loc_A, loc_wt, loc_pats, false);
                if (lnl0_p > lnl0) lnl0 = lnl0_p;
            }

            double scores[3] = {lnl0, lnl1, lnl2};
            std::sort(scores, scores + 3);
            edge_nni_support[eid] = scores[2] - scores[1];

            if (lnl1 > lnl0 + 1e-4 && lnl1 >= lnl2) {
                props[idx] = ProposedNNI{
                    lnl1 - lnl0, eid, u, v, u_slots[1], v_slots[0],
                    adj_a.to, adj_b.to, adj_c.to, adj_d.to,
                    adj_a.edge, adj_b.edge, adj_c.edge, adj_d.edge,
                    t_c1, ta1, tb1, tc1, td1
                };
            } else if (lnl2 > lnl0 + 1e-4 && lnl2 > lnl1) {
                props[idx] = ProposedNNI{
                    lnl2 - lnl0, eid, u, v, u_slots[1], v_slots[1],
                    adj_a.to, adj_b.to, adj_c.to, adj_d.to,
                    adj_a.edge, adj_b.edge, adj_c.edge, adj_d.edge,
                    t_c2, ta2, tb2, tc2, td2
                };
            }
        }

        std::vector<int> win_order;
        for (int i = 0; i < n_act; ++i) {
            if (props[i].gain > 1e-4) win_order.push_back(i);
        }
        if (win_order.empty()) return 0;

        std::sort(win_order.begin(), win_order.end(), [&](int i, int j) {
            return props[i].gain > props[j].gain;
        });

        // Select vertex-disjoint (quartet-disjoint) winning NNI swaps
        std::vector<uint8_t> locked(tree.n_nodes, 0);
        std::vector<int> chosen;
        chosen.reserve(win_order.size());
        for (int idx : win_order) {
            const auto& m = props[idx];
            if (locked[m.u] || locked[m.v] || locked[m.a] || locked[m.b] || locked[m.c] || locked[m.d]) {
                continue;
            }
            chosen.push_back(idx);
            locked[m.u] = locked[m.v] = locked[m.a] = locked[m.b] = locked[m.c] = locked[m.d] = 1;
        }
        if (chosen.empty()) return 0;

        double base_tree_lnL = eng.tree_lnL(tree);
        Tree saved_tree = tree;

        auto apply_one = [&](Tree& t, const ProposedNNI& m) {
            t.apply_nni_swap(m.u, m.v, m.u_slot, m.v_slot);
            t.edges[m.eid].len = m.tc_new;
            t.edges[m.ea].len  = m.ta;
            t.edges[m.eb].len  = m.tb;
            t.edges[m.ec].len  = m.tc;
            t.edges[m.ed].len  = m.td;
        };

        for (int idx : chosen) {
            apply_one(tree, props[idx]);
        }
        eng.invalidate_all();
        double batch_lnL = eng.tree_lnL(tree);

        if (batch_lnL > base_tree_lnL + 1e-4) {
            cur_lnL = batch_lnL;
            for (int idx : chosen) {
                mark_radius2_internal_edges(tree, N, props[idx].u, props[idx].v, next_active);
            }
            return static_cast<int>(chosen.size());
        }

        // Fallback if simultaneous moves overshot: apply top-1 highest-gain swap alone
        tree = saved_tree;
        const auto& top_m = props[chosen[0]];
        apply_one(tree, top_m);
        eng.invalidate_all();
        double single_lnL = eng.tree_lnL(tree);
        if (single_lnL > base_tree_lnL + 1e-4) {
            cur_lnL = single_lnL;
            mark_radius2_internal_edges(tree, N, top_m.u, top_m.v, next_active);
            return 1;
        }

        // Restore exact baseline if even single move was neutral
        tree = std::move(saved_tree);
        eng.invalidate_all();
        cur_lnL = base_tree_lnL;
        return 0;
    }

    int nni_hill_climb(Tree& tree, double& cur_lnL, int max_rounds = 25, bool full_5branch = true) {
        const int N = eng.aln.n_taxa;
        if (N < 4) return 0;

        edge_nni_support.assign(tree.n_edges, 1e9);
        std::vector<uint8_t> active_mask(tree.n_edges, 0);
        for (int e = 0; e < tree.n_edges; ++e) {
            if (tree.edges[e].u >= N && tree.edges[e].v >= N) active_mask[e] = 1;
        }

        size_t dart_bytes = static_cast<size_t>(3 * std::max(0, N - 2)) * eng.bytes_per_clv_buf();
        const bool can_parallel_nni = (eng.n_threads > 1) && !omp_in_parallel() && !eng.is_site_parallel() &&
                                      (dart_bytes <= 4500ULL * 1024ULL * 1024ULL);

        int total_moves = 0;
        for (int r = 0; r < max_rounds; ++r) {
            std::vector<int> active_list;
            active_list.reserve(N - 3);
            for (int e = 0; e < tree.n_edges; ++e) {
                if (active_mask[e] && tree.edges[e].u >= N && tree.edges[e].v >= N) {
                    active_list.push_back(e);
                }
            }
            if (active_list.empty()) break;

            std::vector<uint8_t> next_active(tree.n_edges, 0);
            int m = 0;
            if (can_parallel_nni && static_cast<int>(active_list.size()) >= 64) {
                m = nni_sweep_parallel(tree, cur_lnL, active_list, next_active, full_5branch);
            } else {
                m = nni_sweep_filtered(tree, cur_lnL, &active_mask, &next_active, full_5branch);
            }
            total_moves += m;
            if (m == 0) break;
            active_mask = std::move(next_active);
        }
        return total_moves;
    }

    // Stochastic NNI perturbation of uncertain internal branches (IQ-TREE style escape from local optima)
    int perturb_weak_branches(Tree& tree, double perturb_fraction = 0.25, double max_support_to_perturb = 3.5) {
        const int N = eng.aln.n_taxa;
        if (N < 5) return 0;

        std::vector<int> candidates;
        for (int e = 0; e < tree.n_edges; ++e) {
            if (tree.edges[e].u >= N && tree.edges[e].v >= N) {
                double sup = (e < static_cast<int>(edge_nni_support.size())) ? edge_nni_support[e] : 0.0;
                if (sup <= max_support_to_perturb || tree.edges[e].len < 0.025) {
                    candidates.push_back(e);
                }
            }
        }
        if (candidates.empty()) {
            std::vector<std::pair<double, int>> by_len;
            for (int e = 0; e < tree.n_edges; ++e) {
                if (tree.edges[e].u >= N && tree.edges[e].v >= N) {
                    by_len.push_back({tree.edges[e].len, e});
                }
            }
            std::sort(by_len.begin(), by_len.end());
            int take = std::max(1, static_cast<int>(by_len.size() * 0.20));
            for (int i = 0; i < take; ++i) candidates.push_back(by_len[i].second);
        }

        std::shuffle(candidates.begin(), candidates.end(), rng);
        int target_swaps = std::max(1, static_cast<int>(std::ceil(candidates.size() * perturb_fraction)));

        std::vector<uint8_t> used_node(tree.n_nodes, 0);
        int done = 0;
        for (int eid : candidates) {
            if (done >= target_swaps) break;
            int u = tree.edges[eid].u;
            int v = tree.edges[eid].v;
            if (u < N || v < N || used_node[u] || used_node[v]) continue;

            int u_slots[2], v_slots[2];
            int uc = 0, vc = 0;
            for (int i = 0; i < 3; ++i) {
                if (tree.adj[u][i].edge != eid) u_slots[uc++] = i;
                if (tree.adj[v][i].edge != eid) v_slots[vc++] = i;
            }
            int pick_u = u_slots[rng() & 1];
            int pick_v = v_slots[rng() & 1];
            tree.apply_nni_swap(u, v, pick_u, pick_v);
            used_node[u] = used_node[v] = 1;
            ++done;
        }
        if (done > 0) {
            eng.invalidate_all();
        }
        return done;
    }

    // Best-First Priority-Queue walk over T \ S to collect up to max_cands_per_prune regraft candidates
    template <typename GetClvFn>
    void expand_best_first_cands(const Tree& tree, int s, const CLVBuf* bs, double ts_orig,
                                 int a, const CLVBuf* ba, int ea,
                                 int b, const CLVBuf* bb, int eb,
                                 double t_ab, double base_lnL,
                                 int max_radius, int max_cands_per_prune, double lazy_drop_thresh,
                                 std::vector<CLVBuf>& frontier, CLVBuf& sc_eval,
                                 std::vector<RegraftCand>& cands,
                                 GetClvFn&& get_clv, bool allow_omp) const {
        const int N = eng.aln.n_taxa;
        cands.clear();
        std::vector<std::pair<double, int>> pq;
        pq.reserve(max_cands_per_prune + 4);
        int next_fbuf = 0;

        auto push_cand = [&](int et, int x, int y, int depth, int fidx, int prev_idx) {
            const CLVBuf* bx = &frontier[fidx];
            const CLVBuf* by = get_clv(y, et);
            double t_xy = tree.edges[et].len;
            double half_t = std::max(BL_MIN, 0.5 * t_xy);
            eng.compute_clv(sc_eval, x, half_t, bx, y, half_t, by, allow_omp);
            double fast_lnL = eng.eval_edge_lnL(N, &sc_eval, s, bs, ts_orig, allow_omp);

            int ci = static_cast<int>(cands.size());
            cands.push_back(RegraftCand{et, x, y, depth, fidx, prev_idx, fast_lnL});

            if (y >= N && depth < max_radius && (depth <= 2 || fast_lnL > base_lnL - lazy_drop_thresh)) {
                double prio = (depth == 1) ? (fast_lnL + 1.0e6) : (fast_lnL - 0.08 * depth);
                pq.push_back({prio, ci});
                std::push_heap(pq.begin(), pq.end());
            }
        };

        auto seed_side = [&](int root_side, int opp_side, const CLVBuf* b_opp, int excluded_edge) {
            if (root_side < N) return;
            Adj ch[2];
            int k = 0;
            for (int i = 0; i < 3; ++i) {
                if (tree.adj[root_side][i].edge != excluded_edge) ch[k++] = tree.adj[root_side][i];
            }
            if (k != 2) return;
            const CLVBuf* bc0 = get_clv(ch[0].to, ch[0].edge);
            const CLVBuf* bc1 = get_clv(ch[1].to, ch[1].edge);

            for (int side = 0; side < 2; ++side) {
                if (static_cast<int>(cands.size()) >= max_cands_per_prune) break;
                Adj target = ch[side];
                Adj sib    = ch[1 - side];
                const CLVBuf* b_sib = (side == 0) ? bc1 : bc0;

                int fidx = next_fbuf++;
                eng.compute_clv(frontier[fidx],
                                opp_side, t_ab, b_opp,
                                sib.to, tree.edges[sib.edge].len, b_sib, allow_omp);
                push_cand(target.edge, root_side, target.to, 1, fidx, -1);
            }
        };

        seed_side(a, b, bb, ea);
        seed_side(b, a, ba, eb);

        while (!pq.empty() && static_cast<int>(cands.size()) < max_cands_per_prune) {
            std::pop_heap(pq.begin(), pq.end());
            int ci = pq.back().second;
            pq.pop_back();

            RegraftCand rc = cands[ci];
            Adj ch[2];
            int k = 0;
            for (int i = 0; i < 3; ++i) {
                if (tree.adj[rc.y][i].edge != rc.et) ch[k++] = tree.adj[rc.y][i];
            }
            if (k != 2) continue;

            const CLVBuf* bc0 = get_clv(ch[0].to, ch[0].edge);
            const CLVBuf* bc1 = get_clv(ch[1].to, ch[1].edge);
            const CLVBuf* bx  = &frontier[rc.clv_x_idx];
            double t_xy = tree.edges[rc.et].len;

            for (int side = 0; side < 2; ++side) {
                if (static_cast<int>(cands.size()) >= max_cands_per_prune) break;
                Adj target = ch[side];
                Adj sib    = ch[1 - side];
                const CLVBuf* b_sib = (side == 0) ? bc1 : bc0;

                int fidx = next_fbuf++;
                eng.compute_clv(frontier[fidx],
                                rc.x, t_xy, bx,
                                sib.to, tree.edges[sib.edge].len, b_sib, allow_omp);
                push_cand(target.edge, rc.y, target.to, rc.depth + 1, fidx, ci);
            }
        }
    }

    // Sequential / Site-Parallel Best-First ML SPR sweep (zero per-dart heap allocations!)
    int spr_sweep(Tree& tree, double& cur_lnL, int max_radius, int max_cands_per_prune,
                  double lazy_drop_thresh = 30.0, int stride_step = 1, int phase_offset = 0) {
        const int N = eng.aln.n_taxa;
        if (N < 5 || max_radius < 2) return 0;

        std::vector<PruneDart> darts;
        collect_prune_darts(tree, N, darts);

        size_t needed_f = static_cast<size_t>(max_cands_per_prune + 4);
        if (spr_frontier.size() < needed_f) {
            size_t old_sz = spr_frontier.size();
            spr_frontier.resize(needed_f);
            for (size_t i = old_sz; i < needed_f; ++i) {
                spr_frontier[i].allocate(eng.aln.n_patterns, eng.aln.n_words, eng.aln.n_states);
            }
        }

        std::vector<RegraftCand> cands;
        cands.reserve(needed_f);
        std::vector<int> ord;
        ord.reserve(needed_f);
        int accepted_spr = 0;

        const int max_top_k = (eng.aln.n_patterns >= 10000) ? 4 : 8;

        for (size_t di = static_cast<size_t>(phase_offset); di < darts.size(); di += static_cast<size_t>(stride_step)) {
            PruneDart pd = darts[di];
            int es = pd.es;
            if (!((tree.edges[es].u == pd.p && tree.edges[es].v == pd.s) ||
                  (tree.edges[es].v == pd.p && tree.edges[es].u == pd.s))) {
                continue;
            }
            int p = pd.p;
            int s = pd.s;
            if (p < N || tree.deg[p] != 3) continue;

            Adj nb[2];
            int nc = 0;
            for (int i = 0; i < 3; ++i) {
                if (tree.adj[p][i].edge != es) nb[nc++] = tree.adj[p][i];
            }
            if (nc != 2) continue;
            int a = nb[0].to, ea = nb[0].edge;
            int b = nb[1].to, eb = nb[1].edge;
            if (a < N && b < N) continue;

            const CLVBuf* bs = eng.ensure_clv(tree, s, es);
            const CLVBuf* bp = eng.ensure_clv(tree, p, es);
            const CLVBuf* ba = eng.ensure_clv(tree, a, ea);
            const CLVBuf* bb = eng.ensure_clv(tree, b, eb);

            double base_lnL = 0.0;
            double ts_orig = eng.optimize_edge_length(p, bp, s, bs, tree.edges[es].len, 4, base_lnL);
            tree.edges[es].len = ts_orig;
            cur_lnL = base_lnL;

            double t_ab_init = std::clamp(tree.edges[ea].len + tree.edges[eb].len, BL_MIN, BL_MAX);
            double pruned_lnL = 0.0;
            double t_ab = eng.optimize_edge_length(a, ba, b, bb, t_ab_init, 4, pruned_lnL);

            expand_best_first_cands(
                tree, s, bs, ts_orig, a, ba, ea, b, bb, eb, t_ab, base_lnL,
                max_radius, max_cands_per_prune, lazy_drop_thresh,
                spr_frontier, eng.scratch[0], cands,
                [&](int node, int out_edge) -> const CLVBuf* {
                    return eng.ensure_clv(tree, node, out_edge);
                },
                true);

            if (cands.empty()) continue;

            ord.clear();
            for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
                if (cands[i].depth >= 2 || cands[i].fast_lnL > base_lnL - 6.0) {
                    ord.push_back(i);
                }
            }
            std::sort(ord.begin(), ord.end(), [&](int i, int j) {
                return cands[i].fast_lnL > cands[j].fast_lnL;
            });

            int top_k = std::min<int>(static_cast<int>(ord.size()), max_top_k);
            while (top_k > 2 && cands[ord[top_k - 1]].fast_lnL < base_lnL - 16.0) {
                --top_k;
            }
            if (top_k == 0) continue;

            struct RefinedResult {
                double lnl = -1e300;
                double t_xp = 0.01;
                double t_py = 0.01;
                double t_ps = 0.01;
                int cand_idx = -1;
            };
            std::vector<RefinedResult> refined(top_k);

            std::vector<const CLVBuf*> by_ptrs(top_k, nullptr);
            for (int r = 0; r < top_k; ++r) {
                const RegraftCand& rc = cands[ord[r]];
                by_ptrs[r] = eng.ensure_clv(tree, rc.y, rc.et);
            }

            const bool parallel_cands = (eng.n_threads > 1) && !omp_in_parallel() && !eng.is_site_parallel() && (top_k >= 2);

            if (parallel_cands) {
                #pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(eng.n_threads, top_k))
                for (int r = 0; r < top_k; ++r) {
                    int tid = omp_get_thread_num();
                    CLVBuf& sc0 = eng.scratch[3 + 2 * tid];
                    CLVBuf& sc1 = eng.scratch[3 + 2 * tid + 1];
                    auto& loc_A    = thr_A[tid];
                    auto& loc_wt   = thr_wt[tid];
                    auto& loc_pats = thr_pats[tid];

                    int cidx = ord[r];
                    const RegraftCand& rc = cands[cidx];
                    const CLVBuf* bx = &spr_frontier[rc.clv_x_idx];
                    const CLVBuf* by = by_ptrs[r];

                    double t_xy = tree.edges[rc.et].len;
                    double txp = std::max(BL_MIN, 0.5 * t_xy);
                    double tpy = std::max(BL_MIN, 0.5 * t_xy);
                    double tps = ts_orig;
                    double lnl = 0.0;

                    eng.compute_clv(sc0, rc.x, txp, bx, rc.y, tpy, by, false);
                    tps = eng.optimize_edge_length_ws(N, &sc0, s, bs, tps, 4, lnl, loc_A, loc_wt, loc_pats, false);

                    eng.compute_clv(sc1, s, tps, bs, rc.y, tpy, by, false);
                    txp = eng.optimize_edge_length_ws(rc.x, bx, N, &sc1, txp, 4, lnl, loc_A, loc_wt, loc_pats, false);

                    eng.compute_clv(sc1, s, tps, bs, rc.x, txp, bx, false);
                    tpy = eng.optimize_edge_length_ws(rc.y, by, N, &sc1, tpy, 4, lnl, loc_A, loc_wt, loc_pats, false);

                    eng.compute_clv(sc0, rc.x, txp, bx, rc.y, tpy, by, false);
                    tps = eng.optimize_edge_length_ws(N, &sc0, s, bs, tps, 4, lnl, loc_A, loc_wt, loc_pats, false);

                    refined[r] = RefinedResult{lnl, txp, tpy, tps, cidx};
                }
            } else {
                // Reuse LikelihoodEngine's persistent eigenspace workspace (zero mmap/munmap page faults!)
                CLVBuf& sc0 = eng.scratch[3];
                CLVBuf& sc1 = eng.scratch[4];
                for (int r = 0; r < top_k; ++r) {
                    int cidx = ord[r];
                    const RegraftCand& rc = cands[cidx];
                    const CLVBuf* bx = &spr_frontier[rc.clv_x_idx];
                    const CLVBuf* by = by_ptrs[r];

                    double t_xy = tree.edges[rc.et].len;
                    double txp = std::max(BL_MIN, 0.5 * t_xy);
                    double tpy = std::max(BL_MIN, 0.5 * t_xy);
                    double tps = ts_orig;
                    double lnl = 0.0;

                    eng.compute_clv(sc0, rc.x, txp, bx, rc.y, tpy, by, true);
                    tps = eng.optimize_edge_length(N, &sc0, s, bs, tps, 4, lnl);

                    eng.compute_clv(sc1, s, tps, bs, rc.y, tpy, by, true);
                    txp = eng.optimize_edge_length(rc.x, bx, N, &sc1, txp, 4, lnl);

                    eng.compute_clv(sc1, s, tps, bs, rc.x, txp, bx, true);
                    tpy = eng.optimize_edge_length(rc.y, by, N, &sc1, tpy, 4, lnl);

                    eng.compute_clv(sc0, rc.x, txp, bx, rc.y, tpy, by, true);
                    tps = eng.optimize_edge_length(N, &sc0, s, bs, tps, 4, lnl);

                    refined[r] = RefinedResult{lnl, txp, tpy, tps, cidx};
                }
            }

            int best_r = -1;
            double best_spr_lnL = base_lnL + 1e-4;
            for (int r = 0; r < top_k; ++r) {
                if (refined[r].lnl > best_spr_lnL) {
                    best_spr_lnL = refined[r].lnl;
                    best_r = r;
                }
            }

            if (best_r != -1) {
                const RefinedResult& win = refined[best_r];
                const RegraftCand& rc = cands[win.cand_idx];

                tree.apply_spr_move(p, s, a, b, rc.et, rc.x, rc.y,
                                    t_ab, win.t_xp, win.t_py, win.t_ps);

                eng.invalidate_node(p);
                eng.invalidate_node(a);
                eng.invalidate_node(b);
                eng.invalidate_node(rc.x);
                eng.invalidate_node(rc.y);
                int walk = rc.prev_cand_idx;
                while (walk != -1) {
                    eng.invalidate_node(cands[walk].x);
                    eng.invalidate_node(cands[walk].y);
                    walk = cands[walk].prev_cand_idx;
                }

                const CLVBuf* ba_new = eng.ensure_clv(tree, a, ea);
                const CLVBuf* bb_new = eng.ensure_clv(tree, b, ea);
                double polished_lnL = 0.0;
                double t_ab_new = eng.optimize_edge_length(a, ba_new, b, bb_new, tree.edges[ea].len, 4, polished_lnL);
                tree.edges[ea].len = t_ab_new;
                cur_lnL = polished_lnL;
                ++accepted_spr;
            }
        }
        return accepted_spr;
    }

    // Parallel Non-Overlapping Batch ML SPR sweep across all CPU threads!
    int spr_sweep_parallel(Tree& tree, double& cur_lnL, int max_radius, int max_cands_per_prune,
                           double lazy_drop_thresh = 30.0) {
        const int N = eng.aln.n_taxa;
        if (N < 5 || max_radius < 2) return 0;

        cur_lnL = eng.optimize_all_branches(tree, 4);
        compute_all_dart_clvs(tree);

        auto get_dart_clv = [&](int node, int out_edge) -> const CLVBuf* {
            if (node < N) return nullptr;
            int u_int = node - N;
            for (int d = 0; d < 3; ++d) {
                if (tree.adj[node][d].edge == out_edge) {
                    return &dart_clv[static_cast<size_t>(3 * u_int + d)];
                }
            }
            return nullptr;
        };

        std::vector<PruneDart> darts;
        collect_prune_darts(tree, N, darts);
        const int n_darts = static_cast<int>(darts.size());
        if (n_darts == 0) return 0;

        struct ProposedSPR {
            double gain = -1e300;
            int p = -1, s = -1, a = -1, b = -1;
            int es = -1, ea = -1, eb = -1, et = -1;
            int x = -1, y = -1;
            double t_ab = 0.01, t_xp = 0.01, t_py = 0.01, t_ps = 0.01;
            std::vector<int> path_nodes;
        };
        std::vector<ProposedSPR> proposals(n_darts);

        #pragma omp parallel num_threads(eng.n_threads)
        {
            int tid = omp_get_thread_num();
            std::vector<CLVBuf> loc_frontier(max_cands_per_prune + 4);
            for (auto& buf : loc_frontier) {
                buf.allocate(eng.aln.n_patterns, eng.aln.n_words, eng.aln.n_states);
            }
            CLVBuf& sc0 = eng.scratch[3 * tid + 0];
            CLVBuf& sc1 = eng.scratch[3 * tid + 1];
            auto& loc_A    = thr_A[tid];
            auto& loc_wt   = thr_wt[tid];
            auto& loc_pats = thr_pats[tid];

            std::vector<RegraftCand> cands;
            cands.reserve(max_cands_per_prune + 4);
            std::vector<int> ord;

            #pragma omp for schedule(dynamic, 4)
            for (int di = 0; di < n_darts; ++di) {
                PruneDart pd = darts[di];
                int p = pd.p, s = pd.s, es = pd.es;
                if (p < N || tree.deg[p] != 3) continue;

                Adj nb[2];
                int nc = 0;
                for (int i = 0; i < 3; ++i) {
                    if (tree.adj[p][i].edge != es) nb[nc++] = tree.adj[p][i];
                }
                if (nc != 2) continue;
                int a = nb[0].to, ea = nb[0].edge;
                int b = nb[1].to, eb = nb[1].edge;
                if (a < N && b < N) continue;

                const CLVBuf* bs = get_dart_clv(s, es);
                const CLVBuf* bp = get_dart_clv(p, es);
                const CLVBuf* ba = get_dart_clv(a, ea);
                const CLVBuf* bb = get_dart_clv(b, eb);

                double base_lnL = 0.0;
                double ts_orig = eng.optimize_edge_length_ws(
                    p, bp, s, bs, tree.edges[es].len, 4, base_lnL, loc_A, loc_wt, loc_pats, false);

                double t_ab_init = std::clamp(tree.edges[ea].len + tree.edges[eb].len, BL_MIN, BL_MAX);
                double pruned_lnL = 0.0;
                double t_ab = eng.optimize_edge_length_ws(
                    a, ba, b, bb, t_ab_init, 4, pruned_lnL, loc_A, loc_wt, loc_pats, false);

                expand_best_first_cands(
                    tree, s, bs, ts_orig, a, ba, ea, b, bb, eb, t_ab, base_lnL,
                    max_radius, max_cands_per_prune, lazy_drop_thresh,
                    loc_frontier, sc0, cands, get_dart_clv, false);

                if (cands.empty()) continue;

                ord.clear();
                for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
                    if (cands[i].depth >= 2 || cands[i].fast_lnL > base_lnL - 6.0) {
                        ord.push_back(i);
                    }
                }
                std::sort(ord.begin(), ord.end(), [&](int i, int j) {
                    return cands[i].fast_lnL > cands[j].fast_lnL;
                });

                int top_k = std::min<int>(static_cast<int>(ord.size()), 7);
                while (top_k > 2 && cands[ord[top_k - 1]].fast_lnL < base_lnL - 16.0) {
                    --top_k;
                }
                if (top_k == 0) continue;

                double best_lnL = base_lnL + 1e-4;
                int best_cidx = -1;
                double best_txp = 0.01, best_tpy = 0.01, best_tps = ts_orig;

                for (int r = 0; r < top_k; ++r) {
                    int cidx = ord[r];
                    const RegraftCand& rc = cands[cidx];
                    const CLVBuf* bx = &loc_frontier[rc.clv_x_idx];
                    const CLVBuf* by = get_dart_clv(rc.y, rc.et);

                    double t_xy = tree.edges[rc.et].len;
                    double txp = std::max(BL_MIN, 0.5 * t_xy);
                    double tpy = std::max(BL_MIN, 0.5 * t_xy);
                    double tps = ts_orig;
                    double lnl = 0.0;

                    eng.compute_clv(sc0, rc.x, txp, bx, rc.y, tpy, by, false);
                    tps = eng.optimize_edge_length_ws(N, &sc0, s, bs, tps, 4, lnl, loc_A, loc_wt, loc_pats, false);

                    eng.compute_clv(sc1, s, tps, bs, rc.y, tpy, by, false);
                    txp = eng.optimize_edge_length_ws(rc.x, bx, N, &sc1, txp, 4, lnl, loc_A, loc_wt, loc_pats, false);

                    eng.compute_clv(sc1, s, tps, bs, rc.x, txp, bx, false);
                    tpy = eng.optimize_edge_length_ws(rc.y, by, N, &sc1, tpy, 4, lnl, loc_A, loc_wt, loc_pats, false);

                    eng.compute_clv(sc0, rc.x, txp, bx, rc.y, tpy, by, false);
                    tps = eng.optimize_edge_length_ws(N, &sc0, s, bs, tps, 4, lnl, loc_A, loc_wt, loc_pats, false);

                    if (lnl > best_lnL) {
                        best_lnL = lnl;
                        best_cidx = cidx;
                        best_txp = txp;
                        best_tpy = tpy;
                        best_tps = tps;
                    }
                }

                if (best_cidx != -1) {
                    const RegraftCand& rc = cands[best_cidx];
                    ProposedSPR prop;
                    prop.gain = best_lnL - base_lnL;
                    prop.p = p; prop.s = s; prop.a = a; prop.b = b;
                    prop.es = es; prop.ea = ea; prop.eb = eb; prop.et = rc.et;
                    prop.x = rc.x; prop.y = rc.y;
                    prop.t_ab = t_ab; prop.t_xp = best_txp; prop.t_py = best_tpy; prop.t_ps = best_tps;

                    prop.path_nodes = {p, s, a, b, rc.x, rc.y};
                    int walk = rc.prev_cand_idx;
                    while (walk != -1) {
                        prop.path_nodes.push_back(cands[walk].x);
                        prop.path_nodes.push_back(cands[walk].y);
                        walk = cands[walk].prev_cand_idx;
                    }
                    std::sort(prop.path_nodes.begin(), prop.path_nodes.end());
                    prop.path_nodes.erase(std::unique(prop.path_nodes.begin(), prop.path_nodes.end()),
                                          prop.path_nodes.end());
                    proposals[di] = std::move(prop);
                }
            }
        }

        std::vector<int> win_indices;
        for (int di = 0; di < n_darts; ++di) {
            if (proposals[di].gain > 1e-4) {
                win_indices.push_back(di);
            }
        }
        if (win_indices.empty()) return 0;

        std::sort(win_indices.begin(), win_indices.end(), [&](int i, int j) {
            return proposals[i].gain > proposals[j].gain;
        });

        // Fast batch commit of vertex-disjoint SPR moves (avoids O(accepted * N) single-threaded cache walks on N=10,000!)
        std::vector<uint8_t> locked(tree.n_nodes, 0);
        std::vector<int> chosen;
        for (int di : win_indices) {
            const ProposedSPR& mv = proposals[di];
            bool conflict = false;
            for (int u : mv.path_nodes) {
                if (locked[u]) { conflict = true; break; }
            }
            if (conflict) continue;
            chosen.push_back(di);
            for (int u : mv.path_nodes) {
                locked[u] = 1;
                for (int d = 0; d < tree.deg[u]; ++d) {
                    locked[tree.adj[u][d].to] = 1;
                }
            }
        }
        if (chosen.empty()) return 0;

        if (chosen.size() >= 8) {
            // Try committing the full disjoint batch + 1 parallel tree evaluation!
            Tree saved_tree = tree;
            int batch_applied = 0;
            for (int di : chosen) {
                const ProposedSPR& mv = proposals[di];
                bool es_ok = (tree.edges[mv.es].u == mv.p && tree.edges[mv.es].v == mv.s) ||
                             (tree.edges[mv.es].v == mv.p && tree.edges[mv.es].u == mv.s);
                bool et_ok = (tree.edges[mv.et].u == mv.x && tree.edges[mv.et].v == mv.y) ||
                             (tree.edges[mv.et].v == mv.x && tree.edges[mv.et].u == mv.y);
                if (!es_ok || !et_ok || tree.find_adj_slot(mv.p, mv.a) == -1 || tree.find_adj_slot(mv.p, mv.b) == -1) {
                    continue;
                }
                tree.apply_spr_move(mv.p, mv.s, mv.a, mv.b, mv.et, mv.x, mv.y,
                                    mv.t_ab, mv.t_xp, mv.t_py, mv.t_ps);
                ++batch_applied;
            }
            eng.invalidate_all();
            double batch_lnL = eng.tree_lnL(tree);
            if (batch_applied > 0 && batch_lnL > cur_lnL + 1e-4) {
                cur_lnL = batch_lnL;
                return batch_applied;
            }
            // If full batch overshot due to rare long-range epistasis, fall through to incremental verified commits!
            tree = std::move(saved_tree);
            eng.invalidate_all();
            cur_lnL = eng.tree_lnL(tree);
        }

        // Incremental verified commit for small batches (or fallback)
        int accepted_spr = 0;
        for (int di : chosen) {
            const ProposedSPR& mv = proposals[di];
            bool es_ok = (tree.edges[mv.es].u == mv.p && tree.edges[mv.es].v == mv.s) ||
                         (tree.edges[mv.es].v == mv.p && tree.edges[mv.es].u == mv.s);
            bool et_ok = (tree.edges[mv.et].u == mv.x && tree.edges[mv.et].v == mv.y) ||
                         (tree.edges[mv.et].v == mv.x && tree.edges[mv.et].u == mv.y);
            if (!es_ok || !et_ok || tree.find_adj_slot(mv.p, mv.a) == -1 || tree.find_adj_slot(mv.p, mv.b) == -1) {
                continue;
            }

            eng.ensure_clv(tree, mv.p, mv.es);
            eng.ensure_clv(tree, mv.s, mv.es);
            eng.ensure_clv(tree, mv.y, mv.et);

            auto bk_p = tree.adj[mv.p], bk_a = tree.adj[mv.a], bk_b = tree.adj[mv.b],
                 bk_x = tree.adj[mv.x], bk_y = tree.adj[mv.y];
            Edge bk_es = tree.edges[mv.es], bk_ea = tree.edges[mv.ea],
                 bk_eb = tree.edges[mv.eb], bk_et = tree.edges[mv.et];

            tree.apply_spr_move(mv.p, mv.s, mv.a, mv.b, mv.et, mv.x, mv.y,
                                mv.t_ab, mv.t_xp, mv.t_py, mv.t_ps);
            for (int u : mv.path_nodes) eng.invalidate_node(u);

            const CLVBuf* ba_new = eng.ensure_clv(tree, mv.a, mv.ea);
            const CLVBuf* bb_new = eng.ensure_clv(tree, mv.b, mv.ea);
            double new_lnL = 0.0;
            double t_ab_new = eng.optimize_edge_length(mv.a, ba_new, mv.b, bb_new, tree.edges[mv.ea].len, 4, new_lnL);
            tree.edges[mv.ea].len = t_ab_new;

            if (new_lnL > cur_lnL + 1e-4) {
                cur_lnL = new_lnL;
                ++accepted_spr;
            } else {
                tree.adj[mv.p] = bk_p;
                tree.adj[mv.a] = bk_a;
                tree.adj[mv.b] = bk_b;
                tree.adj[mv.x] = bk_x;
                tree.adj[mv.y] = bk_y;
                tree.edges[mv.es] = bk_es;
                tree.edges[mv.ea] = bk_ea;
                tree.edges[mv.eb] = bk_eb;
                tree.edges[mv.et] = bk_et;
                for (int u : mv.path_nodes) eng.invalidate_node(u);
            }
        }

        return accepted_spr;
    }

    // Automatically select batch-parallel SPR (narrow/medium alignments) vs site-parallel sequential SPR (wide supermatrices)
    int spr_round(Tree& tree, double& cur_lnL, int max_radius, int max_cands_per_prune, double lazy_drop_thresh = 30.0) {
        const int N = eng.aln.n_taxa;
        if (N < 5) return 0;
        size_t buf_bytes = eng.bytes_per_clv_buf();
        size_t dart_bytes = static_cast<size_t>(3 * std::max(0, N - 2)) * buf_bytes;
        size_t thr_bytes  = static_cast<size_t>(eng.n_threads) * static_cast<size_t>(max_cands_per_prune + 6) * buf_bytes;

        if (eng.n_threads > 1 && !omp_in_parallel() && !eng.is_site_parallel() &&
            (dart_bytes + thr_bytes <= 4500ULL * 1024ULL * 1024ULL)) {
            return spr_sweep_parallel(tree, cur_lnL, max_radius, max_cands_per_prune, lazy_drop_thresh);
        }
        return spr_sweep(tree, cur_lnL, max_radius, max_cands_per_prune, lazy_drop_thresh);
    }
};

} // namespace crestml
