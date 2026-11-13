# CrestML (v0.1.0) — Technical Notes

## 1. Overview

**CrestML** (`{"name": "CrestML", "version": "0.1.0"}` in `tool.json`) is an original, standalone C++20 / OpenMP / AVX2 maximum-likelihood (ML) phylogenetic tree inference engine for nucleotide (DNA/RNA) and protein (amino acid) multiple sequence alignments. It is implemented from scratch in `treebuild/src/` (`models.hpp`, `alignment.hpp`, `tree.hpp`, `bionj.hpp`, `likelihood.hpp`, `search.hpp`, `main.cpp`) using only the C++20 standard library, OpenMP, and x86-64 AVX2/FMA intrinsics (with portable scalar fallbacks). No external phylogenetics programs or libraries are called, linked, vendored, or copied, and no GPU is used.

---

## 2. Algorithm

### 2.1 Alignment Preprocessing, Deduplication & Site-Pattern Compression (`src/alignment.hpp`, `src/tree.hpp`)
- **FASTA Parsing & Alphabet Detection**: Streams single- or multi-line FASTA records, classifying the alignment as Protein when strict amino acid characters (`E, F, I, L, P, Q, J, O, Z`) exceed `0.5%` of informative characters or `A, C, G, T, U` fall below `85%`, and DNA otherwise. Full IUPAC partial ambiguity codes (`M, R, W, S, Y, K, V, H, D, B` for DNA; `B, Z, J` for Protein) are represented exactly as multi-state 1.0 masks at tips; gaps and unknown characters (`-`, `.`, `?`, `N`, `X`, `*`) map to `GAP_STATE`.
- **Exact Sequence Deduplication & Binary Resolution**: Identical encoded sequences are collapsed via 64-bit FNV-1a hashing before distance and likelihood computation (`N_uniq <= N_orig`). During Newick output (`Tree::to_newick`), any multi-member equivalence class is expanded deterministically into a balanced strictly-binary clade with minimum branch length `1e-6`, ensuring an unrooted, fully resolved (`estimated_is_binary = True`, `2N - 3` edges) Newick tree containing every input sequence name (including edge cases `N_uniq = 1` or `2`, and iterative stack-safe serialization that cannot stack-overflow on deep caterpillar topologies).
- **Pattern Compression & 64-Site Gap Bitmasks**: 100%-gap columns are stripped and identical site columns across the `N_uniq` unique taxa are merged with integer pattern weights (`weight[p]`). Each tip stores a packed 64-pattern gap bitmask (`tip_gap_bits`, `W = ceil(P / 64)`), enabling bitwise `AND` propagation (`gap_bits = left & right`) to skip entire 64-pattern blocks in $O(1)$ whenever a subtree contains only gaps.

### 2.2 Substitution Models & Rate Heterogeneity Across Sites (`src/models.hpp`, `src/likelihood.hpp`)
- **Nucleotides (`GTR+G4` / `GTR+F+G4`)**: General Time Reversible Markov model parameterized by 6 symmetric exchangeabilities ($r_{AC}, r_{AG}, r_{AT}, r_{CG}, r_{CT}, r_{GT}$, initialized from saturation-weighted empirical transition/transversion pair counts) and stationary frequencies $\pi = (\pi_A, \pi_C, \pi_G, \pi_T)$. BIC (`df = 3`) selects between empirical alignment frequencies (`+F`) and uniform frequencies (`0.25`). All 6 exchangeabilities are optimized by coordinatewise log-space Brent maximization interleaved with branch updates.
- **Proteins (`LG+G4` / `LG+F+G4`)**: Published Le & Gascuel (2008) empirical amino acid exchangeability matrix (`190` lower-triangular exchangeabilities and `20` equilibrium frequencies embedded directly in `models.hpp`). BIC (`df = 19`) selects between published LG equilibrium frequencies and empirical alignment frequencies (`+F`).
- **Reversible Spectral Decomposition**: Constructs the symmetric matrix $S_{ij} = \pi_i^{1/2} Q_{ij} \pi_j^{-1/2}$ normalized to unit mean substitution rate ($-\sum_i \pi_i Q_{ii} = 1$) and diagonalizes $S = V \Lambda V^T$ via a cyclic real-symmetric Jacobi eigensolver to $10^{-14}$ precision. Transition probability matrices $P_c(t) = U \exp(\Lambda r_c t) U^{-1}$ ($U = \Pi^{-1/2} V$, $U^{-1} = V^T \Pi^{1/2}$) are evaluated analytically for any branch length $t \in [10^{-6}, 10.0]$.
- **Discrete Gamma Rate Variation (`+G4`)**: Implements Yang's (1994) 4-category discrete Gamma rate heterogeneity using **exact** equal-probability ($1/4$) category means $r_c = 4 [P(\alpha + 1, x_c) - P(\alpha + 1, x_{c-1})]$, where $x_c = P^{-1}(\alpha, c/4)$ is computed via series / Lentz continued-fraction incomplete gamma (`gammp`) and Wilson-Hilferty + Halley root-finding (`inv_gammp`). The shape parameter $\alpha \in [0.02, 50.0]$ is optimized by ML Brent search in $\log \alpha$.

### 2.3 Starting Tree: Rate-Normalized ML/SIMD BioNJ & Diverse Candidate Pool (`src/bionj.hpp`, `src/main.cpp`)
- **Per-Site Relative Rate Normalization for Gappy Supermatrices**: In multi-gene supermatrices with heavy missing data (up to 80% gaps), different sequence pairs overlap on genes with different evolutionary rates. CrestML estimates empirical per-pattern Nei site diversity $h_p = 1 - \sum_s \binom{c_s}{2} / \binom{m_p}{2}$ with empirical-Bayes shrinkage (`0.20 * mean_h`) and normalizes pairwise distances by the mean relative rate of shared non-gap sites.
- **Model-Aware Pairwise Distances & Imputation**:
  - For $N \le 3000$, evaluates exact 2-taxon marginal `+G4` log-likelihoods across a 64-point cubic distance grid with 3-point parabolic refinement (strided subsampling when $P > 4000$).
  - For $N > 3000$, runs an 8-wide AVX2 SIMD mismatch/overlap kernel (`_mm256_cvtepu8_epi32`) inverted through a 512-point model+Gamma expected-mismatch curve.
  - Zero-overlap taxon pairs in sparse supermatrices are imputed via minimum-variance 2-hop bridge taxa ($d_{ik} + d_{kj}$).
- **Parallel AVX2 BioNJ**: Variance-weighted BioNJ (Gascuel 1997) with compacted dense rows and 8-wide AVX2 `Q`-criterion row scans across OpenMP threads (`~23s` at $N = 10,000$).
- **Diverse Starting-Tree Pool**: For $N \le 2500$, CrestML constructs up to 4 starting topologies—initial BioNJ, BioNJ recomputed under the ML-fitted substitution model and $\hat\alpha$, and 2 Poisson-bootstrap-reweighted BioNJ trees—polishes each with ML branch optimization + NNI hill climbing in parallel, and retains the highest-likelihood topology.

### 2.4 Felsenstein Pruning Kernel & Eigenspace Branch Optimization (`src/likelihood.hpp`)
- **Moving Virtual Root (`clv_out_edge`) Cache**: Stores one conditional likelihood vector (`CLVBuf`) per internal node tagged with the directed edge across which it points, managed by a clock-eviction pool capped at `42 GiB` so peak RAM stays safely below `64 GiB`. Local tree walks reuse cached subtrees and re-orient only $O(1)$ nodes per move.
- **AVX2 Pruning & Exact Power-of-2 Scaling**: Single-precision (`float`) CLVs (`P * 4 * S`) are evaluated with specialized `tip-tip`, `tip-inner`, and `inner-inner` kernels using 4-wide (`S = 4`, `_mm_fmadd_ps`) and 8+8+4-wide (`S = 20`, `_mm256_fmadd_ps`) FMA intrinsics. Whenever $\max_{c,s} L_p(c,s) < 2^{-32}$, the site vector is multiplied by $2^{+32}$ (`int32_t scale_exp[p]`), preventing underflow even at $N = 10,000$ while accumulating site log-likelihoods in `double`.
- **AVX2 Eigenspace Newton-Raphson Branch Optimizer**: Projects both endpoint tips/CLVs once into the reversible eigenbasis ($A_{p,c,k} = (U^{-1} L_u)_{c,k} (U L_v)_{c,k}$) via 4-wide `__m256d` row broadcasts, reducing each safeguarded Newton-Raphson iteration ($f(t), f'(t), f''(t)$) to fast `__m256d` dot products over $4S$ eigenvalues without recomputing $P(t)$ transition matrices.

### 2.5 Topology Search: Active/Batch NNI, Best-First/Batch SPR & Parallel Perturbation Islands (`src/search.hpp`, `src/main.cpp`)
1. **5-Branch ML NNI (`nni_sweep` / `nni_sweep_parallel`)**:
   - Screens both alternative quartet swaps per internal edge via 1-branch eigenspace ML optimization, applies full 5-branch local optimization (`t_center, ta, tc, tb, td`) whenever `lnL > ref_lnL - 4.5`, and records per-edge NNI log-likelihood support $\Delta \ln L = \ln L_{\text{best}} - \ln L_{\text{2nd}}$.
   - **Active-Neighborhood Filtering**: Tracks internal edges within topological distance $\le 2$ of accepted swaps so subsequent sweeps skip converged subtrees.
   - **Parallel Batch NNI**: On narrow/medium alignments, precomputes all $2N-3$ directed dart CLVs in a 2-pass level-parallel upward/downward sweep, evaluates edges across all threads, greedily packs node-disjoint improving moves (`min_sep = 2`), and verifies exact batch `lnL` gain with single-move fallback.
2. **Best-First Priority-Queue & Batch-Parallel ML SPR (`spr_sweep` / `spr_sweep_parallel`)**:
   - Prunes subtrees $S$ (radius $R \in [16, 24]$), re-optimizes the merged edge $(a, b)$, and expands regraft edges in $T \setminus S$ using a **best-first max-heap** prioritized by fast mid-edge eigenspace insertion log-likelihood (preventing promising regraft regions behind mediocre branches from being truncated). Top candidates (`24..48`) undergo full 3-branch Newton-Raphson refinement (`t_xp, t_py, t_ps`).
   - **Parallel All-Darts Batch SPR**: On narrow/medium alignments, evaluates all prune darts across 8 threads using persistent per-thread eigenspace workspaces (eliminating per-dart `mmap`/`munmap` page faults), greedily applies path-disjoint improving SPRs, and verifies global `lnL` with incremental prefix rollback.
3. **Stochastic Weak-Branch Perturbation Islands (`perturb_weak_branches`)**:
   - Perturbs a fraction (`18%–42%`) of weakly supported internal edges ($\Delta \ln L < 4.0$) with node-disjoint random NNI swaps, followed by ML NNI + SPR hill-climbing. When per-worker CLV pools fit under `3 GiB`, CrestML executes 8 independent perturbation trajectories concurrently per wave (`par_islands`), followed by post-perturbation SPR+NNI polish, final model re-estimation, two 8-sweep global branch polishes, and a cold `invalidate_all() + tree_lnL()` verification check.

---

## 3. CPU Parallelism, SIMD Vectorization & GPU Usage

- **GPU Usage**: None. No GPU is allocated in this run environment; CrestML is pure CPU code.
- **Adaptive Dual-Regime OpenMP Parallelism**:
  - **Site-Parallel Regime** (wide alignments: `P >= 1,024` for Protein or `P >= 4,096` for DNA, and `Q * S >= 8,000` active site-states in Newton-Raphson): OpenMP parallelizes across 64-pattern site blocks inside `compute_clv`, `optimize_edge_length_ws`, and `edge_lnL` within a single shared `LikelihoodEngine`. This avoids duplicating multi-gigabyte CLV pools on wide supermatrices while sustaining high multi-core efficiency.
  - **Tree / Batch / Island-Parallel Regime** (narrow and medium alignments where per-node site loops take `< 5 µs` and site-level OpenMP barriers would dominate): OpenMP parallelizes (a) level-by-level across tree nodes during cold CLV warm-up (`warm_rooted_clvs_parallel`) and 2-pass all-dart precomputation (`compute_all_dart_clvs`), (b) across edges and prune subtrees in `nni_sweep_parallel` and `spr_sweep_parallel`, and (c) across independent starting-tree candidates and stochastic perturbation waves in `main.cpp`.

---

## 4. Research References

Algorithmic design was informed by established phylogenetic ML literature (all code in `CrestML` was written independently from scratch):
- Felsenstein, J. (1981). Evolutionary trees from DNA sequences: a maximum likelihood approach. *Journal of Molecular Evolution*, 17(6), 368–376.
- Yang, Z. (1994). Maximum likelihood phylogenetic estimation from DNA sequences with variable rates over sites: approximate methods. *Journal of Molecular Evolution*, 39(3), 306–314.
- Gascuel, O. (1997). BIONJ: an improved version of the NJ algorithm based on a simple model of sequence data. *Molecular Biology and Evolution*, 14(7), 685–695.
- Guindon, S., & Gascuel, O. (2003). A simple, fast, and accurate algorithm to estimate large phylogenies by maximum likelihood. *Systematic Biology*, 52(5), 696–704.
- Le, S. Q., & Gascuel, O. (2008). An improved general amino acid replacement matrix. *Molecular Biology and Evolution*, 25(7), 1307–1320.
- Guindon, S., Dufayard, J.-F., Lefort, V., Anisimova, M., Hordijk, W., & Gascuel, O. (2010). New algorithms and methods to estimate maximum-likelihood phylogenies: assessing the performance of PhyML 3.0. *Systematic Biology*, 59(3), 307–321.
- Nguyen, L.-T., Schmidt, H. A., von Haeseler, A., & Minh, B. Q. (2015). IQ-TREE: a fast and effective stochastic algorithm for estimating maximum-likelihood phylogenies. *Molecular Biology and Evolution*, 32(1), 268–274.
- Kozlov, A. M., Darriba, D., Flouri, T., Morel, B., & Stamatakis, A. (2019). RAxML-NG: a fast, scalable and user-friendly tool for maximum likelihood phylogenetic inference. *Bioinformatics*, 35(21), 4453–4455.

---

## 5. Exact Commands Run During Development

All builds and benchmark runs were performed in clean temporary copies (`./_test_copy/`) outside `treebuild/` so `treebuild/` remains free of compiled binaries:

```bash
# Clean-copy build (inside treebuild/build.sh):
g++ -O3 -march=native -fopenmp -funroll-loops -fno-math-errno -std=c++20 src/main.cpp -o crestml

# Entry-point execution (8 CPU threads):
rm -rf ./_test_copy && cp -r treebuild ./_test_copy && ./_test_copy/build.sh
/usr/bin/time -v ./_test_copy/run.sh ../dev/mini/msa.fasta ./mini_est_v04.nwk 8
python3 self_score.py ../dev/mini/true.nwk ./mini_est_v04.nwk

# Independent SciPy matrix-exponential (scipy.linalg.expm) GTR+F+G4 likelihood cross-check on ../dev/mini:
python3 eval_true_lnl.py ../dev/mini/msa.fasta ../dev/mini/true.nwk ./mini_est_v04.nwk

# AddressSanitizer + UndefinedBehaviorSanitizer verification (DNA, Protein LG+G4, parallel NNI/SPR, edge cases):
g++ -O2 -g -fsanitize=address,undefined -march=native -fopenmp -std=c++20 treebuild/src/main.cpp -o ./_test_copy/crestml_asan
OMP_NUM_THREADS=8 ./_test_copy/crestml_asan ../dev/mini/msa.fasta ./mini_asan4.nwk 8
OMP_NUM_THREADS=8 ./_test_copy/crestml_asan ./_synth/aa_asan/msa.fasta ./aa_asan.nwk 8
OMP_NUM_THREADS=8 ./_test_copy/crestml_asan ./_synth/dna_150_asan/msa.fasta ./dna150_asan4.nwk 8

# Synthetic scaling & stress benchmarks (generated locally in ./_synth/ via synth_test.py):
/usr/bin/time -v ./_test_copy/run.sh ./_synth/aa_500/msa.fasta ./aa_500_v04.nwk 8 && python3 self_score.py ./_synth/aa_500/true.nwk ./aa_500_v04.nwk
/usr/bin/time -v ./_test_copy/run.sh ./_synth/dna_1250/msa.fasta ./dna_1250_v04.nwk 8 && python3 self_score.py ./_synth/dna_1250/true.nwk ./dna_1250_v04.nwk
/usr/bin/time -v ./_test_copy/run.sh ./_synth/dna_10000/msa.fasta ./dna_10000_v04.nwk 8 && python3 self_score.py ./_synth/dna_10000/true.nwk ./dna_10000_v04.nwk
/usr/bin/time -v ./_test_copy/run.sh ./_synth/aa_super_1000/msa.fasta ./aa_super_1000_v04.nwk 8 && python3 self_score.py ./_synth/aa_super_1000/true.nwk ./aa_super_1000_v04.nwk
```

---

## 6. Measured Results, Tradeoffs & Limitations

### 6.1 Supplied Development Set (`../dev/mini/`, 8 threads on AMD EPYC 7543)
- **Dataset**: 60 DNA sequences, 800 columns (777 unique patterns), 0% gaps.
- **Measured Metrics**:
  - **Normalized Robinson-Foulds (`nrf`)**: **`0.1228`** (`rf = 14 / 114`, `1 - nrf = 0.8772`, `estimated_is_binary = True`, `taxa_missing = 0`).
  - **Wall Time (8 threads)**: **`1.53 s`** (`324%` CPU, `62.3 MiB` Peak RSS).
  - **Likelihood Verification**: CrestML `Final lnL = -39,416.4770` (`fresh verify = -39,416.4770`, $\hat\alpha = 0.6238$), exceeding the branch-optimized `true.nwk` log-likelihood (`-39,425.38` evaluated via `scipy.linalg.expm` under GTR+F+G4) by `+8.3` log-likelihood units—confirming the remaining `7` split differences arise from finite-length (`800 bp`) stochastic sampling noise on very short deep branches rather than search under-convergence.

### 6.2 Local Synthetic Scaling & Stress Benchmarks (8 threads, clearly separated from `../dev/mini/`)
To validate scaling across 500–10,000 taxa, amino acid `LG+G4` likelihoods, duplicate sequences, and high-indel supermatrices without touching hidden benchmark data, we generated challenging short/deep-divergence alignments in `./_synth/`:

| Dataset (Synthetic) | Taxa ($N$) | Columns ($L$) | Gaps | Model | Wall Time (8 thr) | CPU % | Peak RSS | Est. $\hat\alpha$ (True $\alpha$) | Final $\ln L$ | `nrf` (`1 - nrf`) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| `aa_500` | 500 | 500 | 40% | `LG+G4` | **39.96 s** | 686% | 0.97 GiB | `0.5544` (`0.55`) | `-164,761.60` | `0.3260` (`0.6740`) |
| `dna_1250` | 1,250 | 600 | 25% | `GTR+F+G4` | **39.11 s** | 514% | 0.59 GiB | `0.4460` (`0.45`) | `-310,363.16` | `0.3889` (`0.6111`) |
| `dna_10000` | 10,000 | 800 | 30% | `GTR+F+G4` | **189.80 s (3m 10s)** | 629% | 2.06 GiB | `0.4974` (`0.50`) | `-3,201,022.70` | `0.3545` (`0.6455`) |
| `aa_super_1000` | 1,000 | 41,000 | 80% | `LG+G4` | **1,096.35 s (18m 16s)** | 789% | 13.17 GiB | `0.6005` (`0.60`) | `-12,593,659.46` | `0.0191` (`0.9809`) |

Every output passed strict binary validation (`estimated_is_binary = True`, `taxa_missing = 0`, `taxa_extra = 0`, `missing_branch_lengths = 0`) and cold-cache likelihood verification (`|Final lnL - fresh verify| <= 1e-3`).

### 6.3 Key Engineering Tradeoffs & Known Limitations
- **Batch Topology Parallelism vs. Strict Sequential Greedy Search**: Applying node/path-disjoint NNI and SPR moves in parallel batches (`nni_sweep_parallel`, `spr_sweep_parallel`) accelerated `dna_10000` by **4.24x** (`805 s -> 190 s`) while simultaneously improving both log-likelihood (`+249.4 lnL`) and `nrf` (`0.3568 -> 0.3545`), though occasional batch interactions require fallback prefix verification (`O(log B)` / `O(B)` overhead when moves conflict).
- **Persistent Eigenspace Workspaces & Memory vs. Recomputation on Ultra-Wide Supermatrices**: Reusing pre-allocated eigenspace buffers (`eig_flat_A`, `thr_A`) instead of allocating temporary `P * 4 * S` `double` arrays per prune dart eliminated per-dart `mmap`/`munmap` churn (`271 s -> 51 s` kernel system time) and combined with `__m256d` AVX2 eigenspace derivatives to cut `aa_super_1000` runtime by **1.91x** (`2,093 s -> 1,096 s` at `789%` CPU across 8 cores). Storing full `float32` `P * 4 * 20` CLVs across all internal nodes requires `~13.1 MB` per node on a `41,000`-pattern protein alignment (`13.17 GiB` Peak RSS at $N = 1,000$). For hypothetical inputs with both $N = 10,000$ and $P = 41,000$ (`~130 GiB` uncached), CrestML's `42 GiB` clock-eviction pool prevents OOM within the `64 GiB` limit at the cost of partial CLV recomputation on cache misses.
- **Model Scope**: Implements reversible stationary continuous-time Markov models (`GTR(+F)+G4` for nucleotides, `LG(+F)+G4` for amino acids). Partitioned gene-specific branch-scale models, free-rate (`+R`) mixtures, and empirical profile mixture models (`C20`/`C60`) are not implemented, trading extra model complexity for fast analytical eigenspace branch derivatives and deeper topological SPR+NNI exploration.
