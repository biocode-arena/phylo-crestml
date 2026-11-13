#pragma once

#include "alignment.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace crestml {

inline constexpr double BL_MIN = 1e-6;
inline constexpr double BL_MAX = 10.0;

struct Adj {
    int to = -1;
    int edge = -1;
};

struct Edge {
    int u = -1;
    int v = -1;
    double len = 0.05;

    inline int other(int x) const noexcept { return (x == u) ? v : u; }
};

struct Tree {
    int n_taxa = 0;  // unique taxa count (>= 3 for standard unrooted tree)
    int n_nodes = 0; // 2 * n_taxa - 2
    int n_edges = 0; // 2 * n_taxa - 3

    std::vector<std::array<Adj, 3>> adj;
    std::vector<int> deg;
    std::vector<Edge> edges;

    void init(int n_uniq_taxa) {
        n_taxa = n_uniq_taxa;
        if (n_taxa < 3) {
            n_nodes = n_taxa;
            n_edges = std::max(0, n_taxa - 1);
            adj.assign(n_nodes, {});
            deg.assign(n_nodes, 0);
            edges.assign(n_edges, {});
            return;
        }
        n_nodes = 2 * n_taxa - 2;
        n_edges = 2 * n_taxa - 3;
        adj.assign(n_nodes, {});
        deg.assign(n_nodes, 0);
        edges.assign(n_edges, {});
    }

    int add_edge(int e_idx, int u, int v, double length) {
        length = std::clamp(length, BL_MIN, BL_MAX);
        edges[e_idx] = Edge{u, v, length};
        adj[u][deg[u]++] = Adj{v, e_idx};
        adj[v][deg[v]++] = Adj{u, e_idx};
        return e_idx;
    }

    inline int find_adj_slot(int u, int nb) const noexcept {
        for (int i = 0; i < deg[u]; ++i) {
            if (adj[u][i].to == nb) return i;
        }
        return -1;
    }

    inline void set_edge_endpoint(int e_idx, int old_end, int new_end) noexcept {
        if (edges[e_idx].u == old_end) edges[e_idx].u = new_end;
        else edges[e_idx].v = new_end;
    }

    // Swap neighbor adj[u][u_slot] (which is b, via edge eb) with adj[v][v_slot] (which is c, via edge ec)
    void apply_nni_swap(int u, int v, int u_slot, int v_slot) noexcept {
        Adj b_adj = adj[u][u_slot];
        Adj c_adj = adj[v][v_slot];

        // Update b's neighbor pointer from u to v
        int b_back = find_adj_slot(b_adj.to, u);
        adj[b_adj.to][b_back].to = v;
        set_edge_endpoint(b_adj.edge, u, v);

        // Update c's neighbor pointer from v to u
        int c_back = find_adj_slot(c_adj.to, v);
        adj[c_adj.to][c_back].to = u;
        set_edge_endpoint(c_adj.edge, v, u);

        adj[u][u_slot] = c_adj;
        adj[v][v_slot] = b_adj;
    }

    // Prune subtree s attached to internal node p (neighbors of p are s, a, b with edges es, ea, eb)
    // and regraft p onto target edge et = (x, y).
    // Edge ea becomes the merged edge (a, b) with length len_ab;
    // Edge et becomes (x, p) with length len_xp;
    // Edge eb becomes (p, y) with length len_py;
    // Edge es stays (p, s) with length len_ps.
    void apply_spr_move(int p, int s, int a, int b, int et, int x, int y,
                        double len_ab, double len_xp, double len_py, double len_ps) noexcept {
        int slot_ps = find_adj_slot(p, s);
        int slot_pa = find_adj_slot(p, a);
        int slot_pb = find_adj_slot(p, b);
        int es = adj[p][slot_ps].edge;
        int ea = adj[p][slot_pa].edge;
        int eb = adj[p][slot_pb].edge;

        // 1. Detach p from (a, b): connect a <-> b using edge ea
        int slot_ap = find_adj_slot(a, p);
        int slot_bp = find_adj_slot(b, p);
        adj[a][slot_ap] = Adj{b, ea};
        adj[b][slot_bp] = Adj{a, ea};
        edges[ea] = Edge{a, b, std::clamp(len_ab, BL_MIN, BL_MAX)};

        // 2. Split target edge et = (x, y) by inserting p:
        //    x <-> p uses edge et, p <-> y uses edge eb
        int slot_xy = find_adj_slot(x, y);
        int slot_yx = find_adj_slot(y, x);
        adj[x][slot_xy] = Adj{p, et};
        adj[y][slot_yx] = Adj{p, eb};
        edges[et] = Edge{x, p, std::clamp(len_xp, BL_MIN, BL_MAX)};
        edges[eb] = Edge{p, y, std::clamp(len_py, BL_MIN, BL_MAX)};

        // 3. Update p's 3 neighbors: (s via es), (x via et), (y via eb)
        edges[es].len = std::clamp(len_ps, BL_MIN, BL_MAX);
        adj[p][0] = Adj{s, es};
        adj[p][1] = Adj{x, et};
        adj[p][2] = Adj{y, eb};
        deg[p] = 3;
    }

    static std::string format_taxon_label(const std::string& raw) {
        bool needs_quote = false;
        for (char c : raw) {
            if (c == '(' || c == ')' || c == ',' || c == ':' || c == ';' ||
                c == '[' || c == ']' || c == '\'' || c == ' ' || c == '\t') {
                needs_quote = true;
                break;
            }
        }
        if (!needs_quote) return raw;
        std::string out = "'";
        for (char c : raw) {
            if (c == '\'') out += "''";
            else out.push_back(c);
        }
        out.push_back('\'');
        return out;
    }

    static inline void append_bl(std::string& out, double len) {
        char buf[32];
        double clamped = std::clamp(len, BL_MIN, BL_MAX);
        int n = std::snprintf(buf, sizeof(buf), ":%.8f", clamped);
        // Trim trailing zeros while keeping at least one digit after '.'
        while (n > 3 && buf[n - 1] == '0' && buf[n - 2] != '.') --n;
        out.append(buf, n);
    }

    // Build balanced binary Newick string (without trailing ':len') for duplicate original taxa
    static std::string build_duplicate_clade(const std::vector<int>& members,
                                             const std::vector<std::string>& orig_names,
                                             int lo, int hi) {
        if (hi - lo == 1) {
            return format_taxon_label(orig_names[members[lo]]);
        }
        int mid = lo + (hi - lo) / 2;
        std::string left = build_duplicate_clade(members, orig_names, lo, mid);
        std::string right = build_duplicate_clade(members, orig_names, mid, hi);
        std::string res = "(";
        res += left;
        append_bl(res, BL_MIN);
        res += ",";
        res += right;
        append_bl(res, BL_MIN);
        res += ")";
        return res;
    }

    // Write unrooted, strictly resolved Newick tree covering all original taxa
    std::string to_newick(const Alignment& aln, double pair_dist_if_two = 0.01) const {
        // Pre-format each unique leaf's clade string
        std::vector<std::string> leaf_str(n_taxa);
        for (int u = 0; u < n_taxa; ++u) {
            const auto& mem = aln.rep_members[u];
            leaf_str[u] = build_duplicate_clade(mem, aln.orig_names, 0, static_cast<int>(mem.size()));
        }

        // Edge case 1: all original sequences were identical (n_taxa == 1)
        if (n_taxa == 1) {
            const auto& mem = aln.rep_members[0];
            int m = static_cast<int>(mem.size());
            if (m == 1) {
                return format_taxon_label(aln.orig_names[mem[0]]) + ":0.000001;";
            } else if (m == 2) {
                std::string s = "(" + format_taxon_label(aln.orig_names[mem[0]]);
                append_bl(s, BL_MIN);
                s += "," + format_taxon_label(aln.orig_names[mem[1]]);
                append_bl(s, BL_MIN);
                s += ");";
                return s;
            } else {
                // Unrooted trifurcation at top level: (t0, t1, rest)
                std::string s = "(" + format_taxon_label(aln.orig_names[mem[0]]);
                append_bl(s, BL_MIN);
                s += "," + format_taxon_label(aln.orig_names[mem[1]]);
                append_bl(s, BL_MIN);
                s += "," + build_duplicate_clade(mem, aln.orig_names, 2, m);
                append_bl(s, BL_MIN);
                s += ");";
                return s;
            }
        }

        // Edge case 2: exactly 2 unique sequences
        if (n_taxa == 2) {
            const auto& m0 = aln.rep_members[0];
            const auto& m1 = aln.rep_members[1];
            if (m0.size() == 1 && m1.size() == 1) {
                std::string s = "(" + leaf_str[0];
                append_bl(s, 0.5 * pair_dist_if_two);
                s += "," + leaf_str[1];
                append_bl(s, 0.5 * pair_dist_if_two);
                s += ");";
                return s;
            }
            // Promote the multi-member group to provide a degree-3 unrooted root
            int big = (m0.size() >= m1.size()) ? 0 : 1;
            int other = 1 - big;
            const auto& mb = aln.rep_members[big];
            int mid = static_cast<int>(mb.size()) / 2;
            std::string b1 = build_duplicate_clade(mb, aln.orig_names, 0, mid);
            std::string b2 = build_duplicate_clade(mb, aln.orig_names, mid, static_cast<int>(mb.size()));
            std::string s = "(" + b1;
            append_bl(s, BL_MIN);
            s += "," + b2;
            append_bl(s, BL_MIN);
            s += "," + leaf_str[other];
            append_bl(s, pair_dist_if_two);
            s += ");";
            return s;
        }

        // Standard case: n_taxa >= 3, root at internal node n_taxa (degree 3 -> unrooted trifurcation)
        int root = n_taxa;
        struct Frame {
            int u;
            int parent;
            double edge_len;
            int child_idx;
        };
        std::string out;
        out.reserve(static_cast<size_t>(aln.n_orig_taxa) * 32);

        std::vector<Frame> stack;
        stack.reserve(n_nodes);
        stack.push_back(Frame{root, -1, 0.0, 0});
        out.push_back('(');

        while (!stack.empty()) {
            Frame& fr = stack.back();
            int u = fr.u;
            if (u < n_taxa) {
                out += leaf_str[u];
                append_bl(out, fr.edge_len);
                stack.pop_back();
                continue;
            }
            // Advance past parent slot if needed
            while (fr.child_idx < deg[u] && adj[u][fr.child_idx].to == fr.parent) {
                ++fr.child_idx;
            }
            if (fr.child_idx < deg[u]) {
                // Count how many non-parent children already emitted
                int emitted = 0;
                for (int k = 0; k < fr.child_idx; ++k) {
                    if (adj[u][k].to != fr.parent) ++emitted;
                }
                if (emitted > 0) out.push_back(',');

                Adj c = adj[u][fr.child_idx++];
                double elen = edges[c.edge].len;
                if (c.to >= n_taxa) out.push_back('(');
                stack.push_back(Frame{c.to, u, elen, 0});
            } else {
                out.push_back(')');
                if (fr.parent != -1) {
                    append_bl(out, fr.edge_len);
                } else {
                    out.push_back(';');
                }
                stack.pop_back();
            }
        }
        return out;
    }

    void write_newick_file(const std::string& path, const Alignment& aln, double pair_dist_if_two = 0.01) const {
        std::string nwk = to_newick(aln, pair_dist_if_two);
        nwk.push_back('\n');
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            throw std::runtime_error("Failed to open output Newick path: " + path);
        }
        out.write(nwk.data(), static_cast<std::streamsize>(nwk.size()));
        if (!out) {
            throw std::runtime_error("Failed writing Newick tree to: " + path);
        }
    }
};

} // namespace crestml
