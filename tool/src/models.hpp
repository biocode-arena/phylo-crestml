#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace crestml {

// Published Le & Gascuel (2008) LG amino-acid order:
// A, R, N, D, C, Q, E, G, H, I, L, K, M, F, P, S, T, W, Y, V
inline constexpr char AA_ORDER[20] = {
    'A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
    'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V'
};

inline constexpr double LG_FREQ[20] = {
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937,
    0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
    0.099081, 0.064600, 0.022951, 0.042302, 0.044040,
    0.061197, 0.053287, 0.012066, 0.034155, 0.069147
};

// Lower-triangular 190 exchangeabilities of LG (i = 1..19, j = 0..i-1)
inline constexpr double LG_LOWER[190] = {
    // R (1)
    0.425093,
    // N (2)
    0.276818, 0.751878,
    // D (3)
    0.395144, 0.123954, 5.076149,
    // C (4)
    2.489084, 0.534551, 0.528768, 0.062556,
    // Q (5)
    0.969894, 2.807908, 1.695752, 0.523386, 0.084808,
    // E (6)
    1.038545, 0.363970, 0.541712, 5.243870, 0.003499, 4.128591,
    // G (7)
    2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847,
    // H (8)
    0.358858, 2.426601, 4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484,
    // I (9)
    0.149830, 0.126991, 0.191503, 0.010690, 0.320627, 0.072854, 0.044265, 0.008705, 0.108882,
    // L (10)
    0.395337, 0.301848, 0.068427, 0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067,
    // K (11)
    0.536518, 6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500,
    // M (12)
    1.124035, 0.484133, 0.371004, 0.025548, 0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604,
    // F (13)
    0.253701, 0.052722, 0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918, 1.798853,
    // P (14)
    1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.249060, 0.390322, 0.099849, 0.094464,
    // S (15)
    4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
    // T (16)
    2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279,
    // W (17)
    0.180717, 0.593607, 0.045376, 0.029890, 0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862, 0.140825,
    // Y (18)
    0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037, 0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841, 3.151815,
    // V (19)
    2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313
};

// Regularized lower incomplete gamma P(a, x) = gamma(a, x) / Gamma(a)
inline double gammp(double a, double x) {
    if (x <= 0.0) return 0.0;
    const double gln = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a;
        double del = 1.0 / a;
        double sum = del;
        for (int n = 1; n <= 500; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
        }
        double res = sum * std::exp(-x + a * std::log(x) - gln);
        return std::clamp(res, 0.0, 1.0);
    } else {
        // Lentz continued fraction for Q(a, x) = 1 - P(a, x)
        const double FPMIN = 1e-300;
        double b = x + 1.0 - a;
        double c = 1.0 / FPMIN;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 500; ++i) {
            double an = -1.0 * i * (i - a);
            b += 2.0;
            d = an * d + b;
            if (std::fabs(d) < FPMIN) d = FPMIN;
            c = b + an / c;
            if (std::fabs(c) < FPMIN) c = FPMIN;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) < 1e-15) break;
        }
        double q = std::exp(-x + a * std::log(x) - gln) * h;
        return std::clamp(1.0 - q, 0.0, 1.0);
    }
}

// Inverse of gammp(a, x) = p for p in (0, 1)
inline double inv_gammp(double a, double p) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1e12;
    const double gln = std::lgamma(a);

    // Initial guess
    double x = a;
    if (a > 1.0) {
        // Inverse normal approximation + Wilson-Hilferty
        double pp = (p < 0.5) ? p : (1.0 - p);
        double t = std::sqrt(-2.0 * std::log(pp));
        double z = t - (2.30753 + 0.27061 * t) / (1.0 + (0.99229 + 0.04481 * t) * t);
        if (p < 0.5) z = -z;
        double wh = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * std::sqrt(a));
        x = (wh > 0.05) ? a * wh * wh * wh : 0.01 * a;
    } else {
        double t = 1.0 - a * (0.253 + a * 0.12);
        if (p < t) {
            x = std::pow(p / t, 1.0 / a);
        } else {
            x = 1.0 - std::log(1.0 - (p - t) / (1.0 - t));
        }
    }
    if (x <= 1e-30) x = 1e-30;

    // Bracket + Halley/Newton refinement
    double lo = 0.0;
    double hi = std::max(x * 4.0 + 10.0, a + 40.0 * std::sqrt(a) + 20.0);
    while (gammp(a, hi) < p && hi < 1e12) hi *= 2.0;

    for (int iter = 0; iter < 50; ++iter) {
        double err = gammp(a, x) - p;
        if (err < 0.0) lo = std::max(lo, x);
        else hi = std::min(hi, x);

        if (std::fabs(err) < 1e-14) break;
        double log_pdf = (a - 1.0) * std::log(x) - x - gln;
        double pdf = (log_pdf > -700.0) ? std::exp(log_pdf) : 0.0;
        if (pdf <= 0.0) {
            x = 0.5 * (lo + hi);
            continue;
        }
        double u = err / pdf;
        double step = u / std::max(0.2, 1.0 - 0.5 * u * ((a - 1.0) / x - 1.0));
        double xn = x - step;
        if (xn <= lo || xn >= hi || !std::isfinite(xn)) {
            xn = 0.5 * (lo + hi);
        }
        if (std::fabs(xn - x) <= 1e-14 * x) {
            x = xn;
            break;
        }
        x = xn;
    }
    return x;
}

// Yang (1994) 4-category discrete Gamma category means
inline void compute_gamma4_rates(double alpha, double rates[4]) {
    alpha = std::clamp(alpha, 0.02, 200.0);
    if (alpha >= 150.0) {
        rates[0] = rates[1] = rates[2] = rates[3] = 1.0;
        return;
    }
    double x1 = inv_gammp(alpha, 0.25);
    double x2 = inv_gammp(alpha, 0.50);
    double x3 = inv_gammp(alpha, 0.75);

    double c1 = gammp(alpha + 1.0, x1);
    double c2 = gammp(alpha + 1.0, x2);
    double c3 = gammp(alpha + 1.0, x3);

    rates[0] = std::max(1e-8, 4.0 * c1);
    rates[1] = std::max(1e-8, 4.0 * (c2 - c1));
    rates[2] = std::max(1e-8, 4.0 * (c3 - c2));
    rates[3] = std::max(1e-8, 4.0 * (1.0 - c3));

    double mean = 0.25 * (rates[0] + rates[1] + rates[2] + rates[3]);
    for (int k = 0; k < 4; ++k) rates[k] /= mean;
}

// Cyclic Jacobi eigensolver for real symmetric matrix A of size S <= 20
inline void jacobi_eigen(int S, double A[20][20], double evals[20], double evecs[20][20]) {
    for (int i = 0; i < S; ++i) {
        for (int j = 0; j < S; ++j) {
            evecs[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int sweep = 0; sweep < 100; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < S - 1; ++p) {
            for (int q = p + 1; q < S; ++q) {
                max_off = std::max(max_off, std::fabs(A[p][q]));
            }
        }
        if (max_off < 1e-15) break;

        for (int p = 0; p < S - 1; ++p) {
            for (int q = p + 1; q < S; ++q) {
                double apq = A[p][q];
                if (std::fabs(apq) < 1e-18) continue;
                double diff = A[q][q] - A[p][p];
                double t;
                if (std::fabs(apq) < 1e-20 * std::fabs(diff)) {
                    t = apq / diff;
                } else {
                    double theta = 0.5 * diff / apq;
                    t = 1.0 / (std::fabs(theta) + std::hypot(1.0, theta));
                    if (theta < 0.0) t = -t;
                }
                double c = 1.0 / std::hypot(1.0, t);
                double s = t * c;
                double tau = s / (1.0 + c);

                A[p][p] -= t * apq;
                A[q][q] += t * apq;
                A[p][q] = A[q][p] = 0.0;

                for (int r = 0; r < S; ++r) {
                    if (r != p && r != q) {
                        double arp = A[r][p];
                        double arq = A[r][q];
                        A[r][p] = A[p][r] = arp - s * (arq + tau * arp);
                        A[r][q] = A[q][r] = arq + s * (arp - tau * arq);
                    }
                }
                for (int r = 0; r < S; ++r) {
                    double vrp = evecs[r][p];
                    double vrq = evecs[r][q];
                    evecs[r][p] = vrp - s * (vrq + tau * vrp);
                    evecs[r][q] = vrq + s * (vrp - tau * vrq);
                }
            }
        }
    }
    for (int i = 0; i < S; ++i) evals[i] = A[i][i];

    // Sort descending so evals[0] == 0 > evals[1] >= ...
    for (int i = 0; i < S - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < S; ++j) {
            if (evals[j] > evals[best]) best = j;
        }
        if (best != i) {
            std::swap(evals[i], evals[best]);
            for (int r = 0; r < S; ++r) std::swap(evecs[r][i], evecs[r][best]);
        }
    }
}

struct SubstModel {
    int n_states = 4;            // 4 for DNA, 20 for Protein
    bool is_protein = false;
    double pi[20]{};             // Stationary frequencies
    double exch[20][20]{};       // Symmetric exchangeabilities S_ij
    double alpha = 1.0;          // Gamma shape parameter
    double gamma_rates[4]{1.0, 1.0, 1.0, 1.0};

    // Eigendecomposition Q = U * diag(lambda) * Uinv
    double lambda[20]{};
    double U[20][20]{};
    double Uinv[20][20]{};
    double Uinv_T[20][20]{};     // Uinv_T[state][m] = Uinv[m][state]
    double diag_weights[20]{};   // w_m = sum_i pi_i * V_{im}^2 for expected p_diff(d)

    // Monotone expected mismatch lookup table for fast evolutionary distances
    static constexpr int DIST_GRID = 512;
    double grid_d[DIST_GRID]{};
    double grid_pdiff[DIST_GRID]{};

    void update_decomposition() {
        int S = n_states;
        // Clamp and normalize pi
        double pi_sum = 0.0;
        for (int i = 0; i < S; ++i) {
            pi[i] = std::max(1e-6, pi[i]);
            pi_sum += pi[i];
        }
        for (int i = 0; i < S; ++i) pi[i] /= pi_sum;

        // Build Q and normalize mean rate to 1.0
        double Q[20][20]{};
        double mu = 0.0;
        for (int i = 0; i < S; ++i) {
            double row_sum = 0.0;
            for (int j = 0; j < S; ++j) {
                if (i != j) {
                    Q[i][j] = exch[i][j] * pi[j];
                    row_sum += Q[i][j];
                }
            }
            Q[i][i] = -row_sum;
            mu += pi[i] * row_sum;
        }
        double inv_mu = (mu > 1e-15) ? (1.0 / mu) : 1.0;

        // Symmetric matrix B_ij = sqrt(pi_i / pi_j) * Q_ij
        double B[20][20]{};
        double sqrt_pi[20]{}, inv_sqrt_pi[20]{};
        for (int i = 0; i < S; ++i) {
            sqrt_pi[i] = std::sqrt(pi[i]);
            inv_sqrt_pi[i] = 1.0 / sqrt_pi[i];
        }
        for (int i = 0; i < S; ++i) {
            B[i][i] = Q[i][i] * inv_mu;
            for (int j = i + 1; j < S; ++j) {
                double val = exch[i][j] * sqrt_pi[i] * sqrt_pi[j] * inv_mu;
                B[i][j] = B[j][i] = val;
            }
        }

        double V[20][20]{};
        jacobi_eigen(S, B, lambda, V);

        // Enforce exact stationary eigenpair m=0: lambda[0]=0, V[i][0] = +sqrt(pi[i])
        double dot0 = 0.0;
        for (int i = 0; i < S; ++i) dot0 += V[i][0] * sqrt_pi[i];
        if (dot0 < 0.0) {
            for (int i = 0; i < S; ++i) V[i][0] = -V[i][0];
        }
        lambda[0] = 0.0;
        for (int m = 1; m < S; ++m) {
            if (lambda[m] > -1e-12) lambda[m] = -1e-12;
        }

        for (int i = 0; i < S; ++i) {
            for (int m = 0; m < S; ++m) {
                U[i][m] = inv_sqrt_pi[i] * V[i][m];
                Uinv[m][i] = sqrt_pi[i] * V[i][m];
                Uinv_T[i][m] = Uinv[m][i];
            }
        }
        for (int m = 0; m < S; ++m) {
            double wm = 0.0;
            for (int i = 0; i < S; ++i) wm += pi[i] * V[i][m] * V[i][m];
            diag_weights[m] = wm;
        }

        compute_gamma4_rates(alpha, gamma_rates);
        build_distance_table();
    }

    double expected_pdiff(double d) const {
        if (d <= 0.0) return 0.0;
        double psame = 0.0;
        for (int k = 0; k < 4; ++k) {
            double rk_d = gamma_rates[k] * d;
            for (int m = 0; m < n_states; ++m) {
                psame += diag_weights[m] * std::exp(lambda[m] * rk_d);
            }
        }
        return std::clamp(1.0 - 0.25 * psame, 0.0, 0.999999);
    }

    void build_distance_table() {
        grid_d[0] = 0.0;
        grid_pdiff[0] = 0.0;
        for (int g = 1; g < DIST_GRID; ++g) {
            // Smooth log-quadratic spacing from 1e-5 to 8.0
            double u = static_cast<double>(g) / (DIST_GRID - 1);
            double d = 8.0 * u * u * u + 0.05 * u;
            grid_d[g] = d;
            grid_pdiff[g] = std::max(grid_pdiff[g - 1], expected_pdiff(d));
        }
    }

    double invert_pdiff(double p_obs) const {
        if (p_obs <= 0.0) return 1e-6;
        double p_max = grid_pdiff[DIST_GRID - 1];
        if (p_obs >= p_max * 0.985) {
            return grid_d[DIST_GRID - 1];
        }
        const double* it = std::lower_bound(grid_pdiff, grid_pdiff + DIST_GRID, p_obs);
        int idx = static_cast<int>(it - grid_pdiff);
        if (idx <= 0) return 1e-6;
        if (idx >= DIST_GRID) return grid_d[DIST_GRID - 1];
        double p0 = grid_pdiff[idx - 1], p1 = grid_pdiff[idx];
        double d0 = grid_d[idx - 1], d1 = grid_d[idx];
        double frac = (p1 > p0 + 1e-15) ? ((p_obs - p0) / (p1 - p0)) : 0.0;
        return std::max(1e-6, d0 + frac * (d1 - d0));
    }

    // Compute transition probability matrices P[k][i][j] and transposed PT[k][j][i]
    void compute_P_all_rates(double t, float P_f[4][20][20], float PT_f[4][20][20]) const {
        t = std::clamp(t, 1e-8, 20.0);
        const int S = n_states;
        for (int k = 0; k < 4; ++k) {
            double rt = gamma_rates[k] * t;
            double exp_l[20];
            exp_l[0] = 1.0;
            for (int m = 1; m < S; ++m) {
                double arg = lambda[m] * rt;
                exp_l[m] = (arg > -700.0) ? std::exp(arg) : 0.0;
            }
            for (int i = 0; i < S; ++i) {
                double row_U_exp[20];
                for (int m = 0; m < S; ++m) {
                    row_U_exp[m] = U[i][m] * exp_l[m];
                }
                for (int j = 0; j < S; ++j) {
                    double sum = 0.0;
                    for (int m = 0; m < S; ++m) {
                        sum += row_U_exp[m] * Uinv_T[j][m];
                    }
                    float val = static_cast<float>((sum > 1e-30) ? sum : 1e-30);
                    P_f[k][i][j] = val;
                    PT_f[k][j][i] = val;
                }
            }
        }
    }

    void compute_P_double(double t, double P_d[4][20][20]) const {
        t = std::clamp(t, 1e-8, 20.0);
        const int S = n_states;
        for (int k = 0; k < 4; ++k) {
            double rt = gamma_rates[k] * t;
            double exp_l[20];
            exp_l[0] = 1.0;
            for (int m = 1; m < S; ++m) {
                double arg = lambda[m] * rt;
                exp_l[m] = (arg > -700.0) ? std::exp(arg) : 0.0;
            }
            for (int i = 0; i < S; ++i) {
                for (int j = 0; j < S; ++j) {
                    double sum = 0.0;
                    for (int m = 0; m < S; ++m) {
                        sum += U[i][m] * exp_l[m] * Uinv_T[j][m];
                    }
                    P_d[k][i][j] = (sum > 1e-300) ? sum : 1e-300;
                }
            }
        }
    }

    static SubstModel make_gtr(const double rates6[6], const double freqs4[4], double alpha_val) {
        SubstModel m;
        m.n_states = 4;
        m.is_protein = false;
        m.alpha = alpha_val;
        for (int i = 0; i < 4; ++i) m.pi[i] = freqs4[i];
        // Order of 6 GTR rates: AC, AG, AT, CG, CT, GT
        int idx = 0;
        for (int i = 0; i < 4; ++i) {
            m.exch[i][i] = 0.0;
            for (int j = i + 1; j < 4; ++j) {
                m.exch[i][j] = m.exch[j][i] = std::max(1e-4, rates6[idx++]);
            }
        }
        m.update_decomposition();
        return m;
    }

    static SubstModel make_lg(const double* custom_freqs, double alpha_val) {
        SubstModel m;
        m.n_states = 20;
        m.is_protein = true;
        m.alpha = alpha_val;
        for (int i = 0; i < 20; ++i) {
            m.pi[i] = custom_freqs ? custom_freqs[i] : LG_FREQ[i];
            m.exch[i][i] = 0.0;
        }
        int idx = 0;
        for (int i = 1; i < 20; ++i) {
            for (int j = 0; j < i; ++j) {
                m.exch[i][j] = m.exch[j][i] = LG_LOWER[idx++];
            }
        }
        m.update_decomposition();
        return m;
    }
};

} // namespace crestml
