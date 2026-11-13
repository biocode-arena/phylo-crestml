#pragma once

#include "models.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace crestml {

inline constexpr uint8_t GAP_STATE = 255;

struct Alignment {
    bool is_protein = false;
    int n_states = 4;

    // Original input taxa (all N_orig sequences)
    int n_orig_taxa = 0;
    int raw_length = 0;
    std::vector<std::string> orig_names;

    // Deduplicated unique sequences (N_uniq <= N_orig)
    int n_taxa = 0;
    std::vector<std::vector<int>> rep_members; // rep_members[u] = list of orig taxon indices

    // Compressed non-all-gap site patterns
    int n_patterns = 0;
    int n_words = 0; // ceil(n_patterns / 64)
    double total_non_gap_sites = 0.0;
    std::vector<uint32_t> weight;              // size n_patterns

    // Contiguous tip states: tip_states[u * n_patterns + p]
    // Values: 0..n_states-1 for unambiguous state, GAP_STATE (255) for gap/missing,
    //         100..115 for partial IUPAC ambiguities
    std::vector<uint8_t> tip_states;

    // Bitmask of gaps per tip: tip_gap_bits[u * n_words + w], bit (p&63) == 1 iff tip is GAP_STATE
    // Padding bits beyond n_patterns in the last word are set to 1.
    std::vector<uint64_t> tip_gap_bits;

    // DNA 4-bitmask per original/compressed site for ultra-fast popcnt pairwise distances
    // dna_bit_masks[(u * 4 + s) * n_words + w] has bit (p&63)=1 iff tip u has unambiguous state s
    std::vector<uint64_t> dna_state_bits;

    double empirical_pi[20]{};
    double init_gtr_rates[6]{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

    // Convert partial ambiguity code (100..115) to 20-bit state mask
    static inline uint32_t ambiguity_mask(bool prot, uint8_t code) {
        if (!prot) {
            // code = 100 + 4-bit mask (A=1, C=2, G=4, T=8)
            return static_cast<uint32_t>(code - 100) & 0xFu;
        } else {
            // AA_ORDER: A=0,R=1,N=2,D=3,C=4,Q=5,E=6,G=7,H=8,I=9,L=10,K=11,M=12,F=13,P=14,S=15,T=16,W=17,Y=18,V=19
            if (code == 100) return (1u << 2) | (1u << 3);  // B = N, D
            if (code == 101) return (1u << 5) | (1u << 6);  // Z = Q, E
            if (code == 102) return (1u << 9) | (1u << 10); // J = I, L
            return (1u << 20) - 1u;
        }
    }

    static uint8_t encode_dna_char(char ch) {
        switch (std::toupper(static_cast<unsigned char>(ch))) {
            case 'A': return 0;
            case 'C': return 1;
            case 'G': return 2;
            case 'T': case 'U': return 3;
            case 'M': return 100 + (1 | 2);       // A,C
            case 'R': return 100 + (1 | 4);       // A,G
            case 'W': return 100 + (1 | 8);       // A,T
            case 'S': return 100 + (2 | 4);       // C,G
            case 'Y': return 100 + (2 | 8);       // C,T
            case 'K': return 100 + (4 | 8);       // G,T
            case 'V': return 100 + (1 | 2 | 4);   // A,C,G
            case 'H': return 100 + (1 | 2 | 8);   // A,C,T
            case 'D': return 100 + (1 | 4 | 8);   // A,G,T
            case 'B': return 100 + (2 | 4 | 8);   // C,G,T
            default:  return GAP_STATE;           // -, ., ?, N, X
        }
    }

    static uint8_t encode_aa_char(char ch) {
        switch (std::toupper(static_cast<unsigned char>(ch))) {
            case 'A': return 0;
            case 'R': return 1;
            case 'N': return 2;
            case 'D': return 3;
            case 'C': return 4;
            case 'Q': return 5;
            case 'E': return 6;
            case 'G': return 7;
            case 'H': return 8;
            case 'I': return 9;
            case 'L': return 10;
            case 'K': return 11;
            case 'M': return 12;
            case 'F': return 13;
            case 'P': return 14;
            case 'S': return 15;
            case 'T': return 16;
            case 'W': return 17;
            case 'Y': return 18;
            case 'V': return 19;
            case 'B': return 100; // N or D
            case 'Z': return 101; // Q or E
            case 'J': return 102; // I or L
            default:  return GAP_STATE; // -, ., ?, X, *, U, O
        }
    }

    static Alignment load_fasta(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("Failed to open FASTA file: " + path);
        }

        std::vector<std::string> names;
        std::vector<std::string> raw_seqs;
        std::string line;
        while (std::getline(in, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
                line.pop_back();
            }
            if (line.empty()) continue;
            if (line[0] == '>') {
                size_t pos = 1;
                while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
                size_t end = pos;
                while (end < line.size() && line[end] != ' ' && line[end] != '\t') ++end;
                names.push_back(line.substr(pos, end - pos));
                raw_seqs.emplace_back();
                if (raw_seqs.size() > 1) {
                    raw_seqs.back().reserve(raw_seqs[0].size());
                }
            } else {
                if (raw_seqs.empty()) {
                    throw std::runtime_error("FASTA sequence content appeared before header");
                }
                for (char c : line) {
                    if (c != ' ' && c != '\t' && c != '\r') {
                        raw_seqs.back().push_back(c);
                    }
                }
            }
        }

        if (names.empty()) {
            throw std::runtime_error("Empty FASTA alignment");
        }
        const size_t L = raw_seqs[0].size();
        for (size_t i = 1; i < raw_seqs.size(); ++i) {
            if (raw_seqs[i].size() != L) {
                throw std::runtime_error("Inconsistent sequence lengths in MSA for taxon " + names[i]);
            }
        }

        // Detect DNA vs Protein over all characters
        uint64_t total_informative = 0;
        uint64_t acgtu_count = 0;
        uint64_t strict_aa_count = 0; // E, F, I, L, P, Q, J, O, Z
        for (const auto& s : raw_seqs) {
            for (unsigned char ch : s) {
                unsigned char u = static_cast<unsigned char>(std::toupper(ch));
                if (u == '-' || u == '.' || u == '?' || u == '*' || u == 'N' || u == 'X') continue;
                if (u >= 'A' && u <= 'Z') {
                    ++total_informative;
                    if (u == 'A' || u == 'C' || u == 'G' || u == 'T' || u == 'U') {
                        ++acgtu_count;
                    } else if (u == 'E' || u == 'F' || u == 'I' || u == 'L' || u == 'P' ||
                               u == 'Q' || u == 'J' || u == 'O' || u == 'Z') {
                        ++strict_aa_count;
                    }
                }
            }
        }

        Alignment aln;
        aln.n_orig_taxa = static_cast<int>(names.size());
        aln.raw_length = static_cast<int>(L);
        aln.orig_names = std::move(names);

        if (total_informative > 0 &&
            (static_cast<double>(strict_aa_count) / total_informative > 0.005 ||
             static_cast<double>(acgtu_count) / total_informative < 0.85)) {
            aln.is_protein = true;
            aln.n_states = 20;
        } else {
            aln.is_protein = false;
            aln.n_states = 4;
        }

        // Encode sequences into canonical uint8_t vectors & accumulate empirical frequencies
        for (int s = 0; s < aln.n_states; ++s) aln.empirical_pi[s] = 1.0; // tiny pseudocount

        std::vector<std::vector<uint8_t>> encoded(aln.n_orig_taxa, std::vector<uint8_t>(L));
        for (int i = 0; i < aln.n_orig_taxa; ++i) {
            const std::string& src = raw_seqs[i];
            uint8_t* dst = encoded[i].data();
            if (!aln.is_protein) {
                for (size_t c = 0; c < L; ++c) {
                    uint8_t code = encode_dna_char(src[c]);
                    dst[c] = code;
                    if (code < 4) {
                        aln.empirical_pi[code] += 1.0;
                    } else if (code != GAP_STATE) {
                        uint32_t m = ambiguity_mask(false, code);
                        int pc = __builtin_popcount(m);
                        double w = 1.0 / pc;
                        for (int s = 0; s < 4; ++s) if (m & (1u << s)) aln.empirical_pi[s] += w;
                    }
                }
            } else {
                for (size_t c = 0; c < L; ++c) {
                    uint8_t code = encode_aa_char(src[c]);
                    dst[c] = code;
                    if (code < 20) {
                        aln.empirical_pi[code] += 1.0;
                    } else if (code != GAP_STATE) {
                        uint32_t m = ambiguity_mask(true, code);
                        int pc = __builtin_popcount(m);
                        double w = 1.0 / pc;
                        for (int s = 0; s < 20; ++s) if (m & (1u << s)) aln.empirical_pi[s] += w;
                    }
                }
            }
            // Free raw string memory progressively
            std::string().swap(raw_seqs[i]);
        }

        double sum_pi = 0.0;
        for (int s = 0; s < aln.n_states; ++s) sum_pi += aln.empirical_pi[s];
        for (int s = 0; s < aln.n_states; ++s) aln.empirical_pi[s] /= sum_pi;

        // Deduplicate exact identical encoded sequences
        struct VecHash {
            size_t operator()(const std::vector<uint8_t>* v) const noexcept {
                uint64_t h = 14695981039346656037ULL;
                const uint8_t* p = v->data();
                size_t n = v->size();
                for (size_t i = 0; i < n; ++i) {
                    h ^= p[i];
                    h *= 1099511628211ULL;
                }
                return static_cast<size_t>(h);
            }
        };
        struct VecEq {
            bool operator()(const std::vector<uint8_t>* a, const std::vector<uint8_t>* b) const noexcept {
                return *a == *b;
            }
        };

        std::unordered_map<const std::vector<uint8_t>*, int, VecHash, VecEq> uniq_map;
        uniq_map.reserve(aln.n_orig_taxa * 2);
        std::vector<int> uniq_rep_orig;
        for (int i = 0; i < aln.n_orig_taxa; ++i) {
            auto [it, inserted] = uniq_map.emplace(&encoded[i], static_cast<int>(aln.rep_members.size()));
            if (inserted) {
                aln.rep_members.push_back({i});
                uniq_rep_orig.push_back(i);
            } else {
                aln.rep_members[it->second].push_back(i);
            }
        }
        aln.n_taxa = static_cast<int>(aln.rep_members.size());

        // Compress site patterns across the n_taxa unique sequences, skipping all-gap columns
        struct ColKey {
            std::vector<uint8_t> col;
            bool operator==(const ColKey& o) const noexcept { return col == o.col; }
        };
        struct ColHash {
            size_t operator()(const ColKey& k) const noexcept {
                uint64_t h = 14695981039346656037ULL;
                for (uint8_t b : k.col) {
                    h ^= b;
                    h *= 1099511628211ULL;
                }
                return static_cast<size_t>(h);
            }
        };

        std::unordered_map<ColKey, int, ColHash> pat_map;
        pat_map.reserve(L * 2);
        std::vector<std::vector<uint8_t>> pat_cols;
        pat_cols.reserve(L);

        ColKey key;
        key.col.resize(aln.n_taxa);
        for (size_t c = 0; c < L; ++c) {
            bool all_gap = true;
            for (int u = 0; u < aln.n_taxa; ++u) {
                uint8_t code = encoded[uniq_rep_orig[u]][c];
                key.col[u] = code;
                if (code != GAP_STATE) all_gap = false;
            }
            if (all_gap) continue;
            aln.total_non_gap_sites += 1.0;
            auto [it, inserted] = pat_map.emplace(key, static_cast<int>(pat_cols.size()));
            if (inserted) {
                pat_cols.push_back(key.col);
                aln.weight.push_back(1);
            } else {
                aln.weight[it->second] += 1;
            }
        }

        // Ensure at least 1 dummy pattern if input MSA is 100% gaps
        if (pat_cols.empty()) {
            pat_cols.push_back(std::vector<uint8_t>(aln.n_taxa, GAP_STATE));
            aln.weight.push_back(1);
            aln.total_non_gap_sites = 1.0;
        }

        aln.n_patterns = static_cast<int>(pat_cols.size());
        aln.n_words = (aln.n_patterns + 63) / 64;

        aln.tip_states.assign(static_cast<size_t>(aln.n_taxa) * aln.n_patterns, GAP_STATE);
        aln.tip_gap_bits.assign(static_cast<size_t>(aln.n_taxa) * aln.n_words, ~0ULL);

        for (int u = 0; u < aln.n_taxa; ++u) {
            uint8_t* ts = &aln.tip_states[static_cast<size_t>(u) * aln.n_patterns];
            uint64_t* gb = &aln.tip_gap_bits[static_cast<size_t>(u) * aln.n_words];
            for (int p = 0; p < aln.n_patterns; ++p) {
                uint8_t code = pat_cols[p][u];
                ts[p] = code;
                if (code != GAP_STATE) {
                    gb[p >> 6] &= ~(1ULL << (p & 63));
                }
            }
        }

        if (!aln.is_protein) {
            aln.dna_state_bits.assign(static_cast<size_t>(aln.n_taxa) * 4 * aln.n_words, 0ULL);
            for (int u = 0; u < aln.n_taxa; ++u) {
                const uint8_t* ts = &aln.tip_states[static_cast<size_t>(u) * aln.n_patterns];
                for (int p = 0; p < aln.n_patterns; ++p) {
                    uint8_t code = ts[p];
                    if (code < 4) {
                        aln.dna_state_bits[(static_cast<size_t>(u) * 4 + code) * aln.n_words + (p >> 6)] |=
                            (1ULL << (p & 63));
                    }
                }
            }
            aln.estimate_initial_gtr();
        }

        return aln;
    }

    void estimate_initial_gtr() {
        // Sample up to ~2000 sequence pairs to estimate empirical GTR exchangeabilities
        if (n_taxa < 2) return;
        double pair_counts[4][4]{};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                pair_counts[i][j] = (i == j) ? 0.0 : 0.5; // pseudocount

        int step = std::max(1, n_taxa / 60);
        for (int u = 0; u < n_taxa; u += step) {
            const uint8_t* su = &tip_states[static_cast<size_t>(u) * n_patterns];
            for (int v = u + 1; v < n_taxa; v += step) {
                const uint8_t* sv = &tip_states[static_cast<size_t>(v) * n_patterns];
                double local[4][4]{};
                double same = 0.0, tot = 0.0;
                for (int p = 0; p < n_patterns; ++p) {
                    uint8_t a = su[p], b = sv[p];
                    if (a < 4 && b < 4) {
                        double w = weight[p];
                        local[a][b] += w;
                        tot += w;
                        if (a == b) same += w;
                    }
                }
                if (tot >= 20.0) {
                    // Weight moderately close pairs higher to reduce saturation distortion
                    double pdiff = 1.0 - same / tot;
                    double pair_w = (pdiff < 0.45) ? 2.0 : 0.3;
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b)
                            if (a != b) pair_counts[a][b] += pair_w * local[a][b];
                }
            }
        }

        int idx = 0;
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                double sym = 0.5 * (pair_counts[i][j] + pair_counts[j][i]);
                init_gtr_rates[idx++] = std::max(0.05, sym / (empirical_pi[i] * empirical_pi[j]));
            }
        }
        // Normalize relative to GT (init_gtr_rates[5])
        double ref = init_gtr_rates[5];
        for (int k = 0; k < 6; ++k) {
            init_gtr_rates[k] = std::clamp(init_gtr_rates[k] / ref, 0.02, 50.0);
        }
    }
};

} // namespace crestml
