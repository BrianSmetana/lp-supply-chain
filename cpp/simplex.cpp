#include "simplex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>

#include "sparse_lu.hpp"

namespace lpcore {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Adds the scope's duration to time_pricing, excluding FTRAN/BTRAN time spent
// inside it (already counted in time_solve), so the categories don't overlap.
class PricingTimer {
public:
    explicit PricingTimer(SimplexResult& res) : res_(res), t0_(Clock::now()), solve0_(res.time_solve) {}
    ~PricingTimer() { res_.time_pricing += seconds_since(t0_) - (res_.time_solve - solve0_); }
    PricingTimer(const PricingTimer&) = delete;
    PricingTimer& operator=(const PricingTimer&) = delete;

private:
    SimplexResult& res_;
    Clock::time_point t0_;
    double solve0_;
};

class Engine {
public:
    Engine(int m, int n, std::vector<int> Ap, std::vector<int> Ai, std::vector<double> Ax,
           std::vector<double> b, const SimplexOptions& opt, SimplexResult& res)
        : m_(m), n_(n), Ap_(std::move(Ap)), Ai_(std::move(Ai)), Ax_(std::move(Ax)), b_(std::move(b)),
          opt_(opt), res_(res), art_of_row_(m, -1) {
        refactor_every_ = opt_.refactor_every;
        b_orig_ = b_;
        // Row-wise copy of A (CSR) for row-wise PRICE, built by counting sort.
        Rp_.assign(m_ + 1, 0);
        for (int i : Ai_) Rp_[i + 1]++;
        for (int i = 0; i < m_; ++i) Rp_[i + 1] += Rp_[i];
        Rj_.resize(Ai_.size());
        Rx_.resize(Ai_.size());
        std::vector<int> next(Rp_.begin(), Rp_.end() - 1);
        for (int j = 0; j < n_; ++j) {
            for (int p = Ap_[j]; p < Ap_[j + 1]; ++p) {
                const int q = next[Ai_[p]]++;
                Rj_[q] = j;
                Rx_[q] = Ax_[p];
            }
        }
    }

    // Columns 0..n-1 are A; columns n.. are artificial unit columns.
    SparseCol col(int j) const {
        if (j < n_) return {Ai_.data() + Ap_[j], Ax_.data() + Ap_[j], Ap_[j + 1] - Ap_[j]};
        return {&art_row_[j - n_], &one_, 1};
    }

    int n_total() const { return n_ + static_cast<int>(art_row_.size()); }

    void add_artificial(int row) {
        art_of_row_[row] = static_cast<int>(art_row_.size());
        art_row_.push_back(row);
    }

    void set_basis(std::vector<int> basis) {
        basis_ = std::move(basis);
        pos_.assign(n_total(), -1);
        for (int r = 0; r < m_; ++r) pos_[basis_[r]] = r;
    }

    // Factorise the current basis. If it is numerically singular, repair it:
    // each dependent column is replaced by the artificial (unit) column of a
    // row that was left without a pivot, and the basis is factorised again.
    // An artificial brought back this way may be positive; the driver then
    // returns to phase 1.
    bool refactor() {
        for (int attempt = 0; attempt < 3; ++attempt) {
            auto t0 = Clock::now();
            const bool ok = lu_.factor(m_, [&](int k) { return col(basis_[k]); });
            res_.time_factor += seconds_since(t0);
            res_.refactorizations++;
            if (ok) {
                xB_ = b_;
                timed_ftran(xB_);
                clip();
                return true;
            }
            const std::vector<int>& bad = lu_.deficient_positions();
            const std::vector<int>& rows = lu_.unpivoted_rows();
            if (bad.size() != rows.size()) break;
            for (size_t k = 0; k < bad.size(); ++k) {
                const int j = n_ + art_of_row_[rows[k]];
                if (pos_[j] >= 0) return false;              // cannot happen: its row would have pivoted
                pos_[basis_[bad[k]]] = -1;
                basis_[bad[k]] = j;
                pos_[j] = bad[k];
            }
            res_.basis_repairs += static_cast<long long>(bad.size());
        }
        res_.message = "basis repair failed";
        return false;
    }

    void clip() {
        double mx = 0.0;
        for (double v : xB_) mx = std::max(mx, std::fabs(v));
        const double lim = -1e-7 * (1.0 + mx);
        for (double& v : xB_)
            if (v < 0.0 && v > lim) v = 0.0;
    }

    void timed_ftran(std::vector<double>& v) {
        auto t0 = Clock::now();
        lu_.ftran(v);
        res_.time_solve += seconds_since(t0);
    }

    void timed_btran(std::vector<double>& v) {
        auto t0 = Clock::now();
        lu_.btran(v);
        res_.time_solve += seconds_since(t0);
    }

    // FTRAN of column j into d (indexed by basis position).
    void column_ftran(int j, std::vector<double>& d) {
        std::fill(d.begin(), d.end(), 0.0);
        const SparseCol a = col(j);
        for (int p = 0; p < a.nnz; ++p) d[a.idx[p]] = a.val[p];
        timed_ftran(d);
    }

    // Row duals y with B^T y = cost_B.
    std::vector<double> duals(const std::vector<double>& cost) {
        std::vector<double> y(m_);
        for (int r = 0; r < m_; ++r) y[r] = cost[basis_[r]];
        timed_btran(y);
        return y;
    }

    double dot_col(int j, const std::vector<double>& y) const {
        const SparseCol a = col(j);
        double s = 0.0;
        for (int p = 0; p < a.nnz; ++p) s += a.val[p] * y[a.idx[p]];
        return s;
    }

    double objective(const std::vector<double>& cost) const {
        double s = 0.0;
        for (int r = 0; r < m_; ++r) s += cost[basis_[r]] * xB_[r];
        return s;
    }

    bool pivot(int r, int q, const std::vector<double>& d) {
        // The Harris ratio test can pick a row whose value is a hair below zero;
        // never step backwards.
        const double theta = std::max(xB_[r], 0.0) / d[r];
        for (int i = 0; i < m_; ++i) xB_[i] -= theta * d[i];
        xB_[r] = theta;
        lu_.add_eta(r, d);
        pos_[basis_[r]] = -1;
        basis_[r] = q;
        pos_[q] = r;
        if (lu_.n_etas() >= refactor_every_) return refactor();
        clip();
        return true;
    }

    Status run(const std::vector<double>& cost, const std::vector<char>& allowed, long long budget, bool phase1) {
        // Dual feasibility is judged per column, relative to that column's own
        // cost: a single tolerance tied to the largest cost would hide every
        // improving column whose cost is many orders of magnitude smaller.
        const int N = n_total();
        std::vector<double> opt_tol(N);
        for (int j = 0; j < N; ++j) opt_tol[j] = opt_.tol * (1.0 + std::fabs(cost[j]));
        const bool devex = opt_.pricing == Pricing::Devex;
        int streak = 0;
        std::vector<double> d(m_), rho(m_);
        // Devex keeps reduced costs up to date from the pivot row; refresh them
        // from scratch at the start, after every refactorisation, and before
        // declaring optimality.
        bool fresh = false, retried = false;
        if (devex) {
            const PricingTimer timer(res_);
            recompute_reduced_costs(cost, allowed);
            fresh = true;
            weight_.assign(N, 1.0);
        }
        while (true) {
            int q;
            // A long run of zero-length (degenerate) pivots: first perturb the basic
            // values to break the ties; only if that stalls too, fall back to Bland.
            if (streak >= opt_.bland_after && !perturbed_ && opt_.pricing != Pricing::Bland) {
                perturb();
                streak = 0;
            }
            const bool bland = opt_.pricing == Pricing::Bland || streak >= opt_.bland_after;
            {
                const PricingTimer timer(res_);
                if (!devex) recompute_reduced_costs(cost, allowed);
                q = select_entering(allowed, opt_tol, bland, devex);
                if (q < 0 && devex && !fresh) {      // confirm optimality with exact reduced costs
                    recompute_reduced_costs(cost, allowed);
                    fresh = true;
                    q = select_entering(allowed, opt_tol, bland, devex);
                }
            }
            if (q < 0) return Status::Optimal;
            if (budget <= 0) return Status::IterationLimit;

            column_ftran(q, d);
            int r = ratio_test(d, bland);
            if (r < 0) {
                // No acceptable pivot. If the factors carry eta updates, round-off may
                // be to blame: refactorise and retry the iteration once.
                if (lu_.n_etas() > 0 && !retried) {
                    retried = true;
                    if (!refactor()) return Status::NumericalError;
                    if (devex) {
                        const PricingTimer timer(res_);
                        recompute_reduced_costs(cost, allowed);
                        fresh = true;
                    }
                    continue;
                }
                // Accept a small pivot rather than claim an unbounded ray.
                r = ratio_test(d, bland, opt_.tol);
            }
            if (r < 0) {
                if (phase1) {  // the phase-1 objective is bounded below by 0
                    res_.message = "phase 1 found no blocking pivot (numerical difficulty)";
                    return Status::NumericalError;
                }
                res_.ray.assign(n_, 0.0);
                if (q < n_) res_.ray[q] = 1.0;
                for (int i = 0; i < m_; ++i)
                    if (basis_[i] < n_) res_.ray[basis_[i]] = -d[i];
                return Status::Unbounded;
            }
            retried = false;
            streak = (xB_[r] / d[r] <= opt_.tol) ? streak + 1 : 0;
            if (opt_.trace_from >= 0 && res_.iterations >= opt_.trace_from &&
                res_.iterations < opt_.trace_from + opt_.trace_count) {
                const double t = std::max(xB_[r], 0.0) / d[r];
                for (double v : {static_cast<double>(res_.iterations), phase1 ? 1.0 : 2.0, static_cast<double>(q),
                                 static_cast<double>(basis_[r]), t, d[r], xB_[r], bland ? 1.0 : 0.0})
                    res_.trace.push_back(v);
            }
            bool stale = false;   // Devex reduced costs were not updated for this pivot
            if (devex && !update_devex(r, q, d, rho, allowed)) {
                // Inconsistent pivot: refactorise and redo the iteration. With fresh
                // factors (no etas) there is nothing better to do than go ahead, then
                // recompute the reduced costs exactly.
                if (lu_.n_etas() > 0) {
                    if (!refactor()) return Status::NumericalError;
                    const PricingTimer timer(res_);
                    recompute_reduced_costs(cost, allowed);
                    fresh = true;
                    continue;
                }
                weight_.assign(N, 1.0);
                stale = true;
            }
            if (!pivot(r, q, d)) return Status::NumericalError;
            res_.iterations++;
            budget--;
            fresh = false;
            if (devex && (stale || lu_.n_etas() == 0)) {   // stale, or pivot() just refactorised
                const PricingTimer timer(res_);
                recompute_reduced_costs(cost, allowed);
                fresh = true;
            }
        }
    }

    // Leaving row for the column with FTRAN d, or -1 if no row blocks.
    //
    // Only pivots above a tolerance count: by default max(tol, 1e-7 * max_i d_i),
    // so tiny, error-prone pivots are never chosen while a sound one exists;
    // with min_pivot given, that value is used instead. Under Bland's rule the
    // classic minimum ratio is taken, ties going to the smallest variable index.
    // Otherwise the Harris two-pass test applies: pass 1 finds the largest step
    // that keeps every basic variable above -delta; pass 2 picks, among rows
    // whose exact ratio is within that step, the one with the largest pivot.
    int ratio_test(const std::vector<double>& d, bool bland, double min_pivot = -1.0) const {
        double dmax = 0.0, xmax = 0.0;
        for (int i = 0; i < m_; ++i) {
            dmax = std::max(dmax, d[i]);
            xmax = std::max(xmax, std::fabs(xB_[i]));
        }
        const double piv_tol = min_pivot > 0 ? min_pivot : std::max(opt_.tol, pivot_rel_ * dmax);
        int r = -1;
        if (bland) {
            // Bland's anti-cycling proof needs every row with a positive pivot to be
            // eligible. Excluding small pivots (the relative tolerance above) lets the
            // rule cycle on degenerate vertices, so only the absolute floor applies.
            const double bland_tol = min_pivot > 0 ? min_pivot : opt_.tol;
            double tmin = std::numeric_limits<double>::infinity();
            for (int i = 0; i < m_; ++i)
                if (d[i] > bland_tol) tmin = std::min(tmin, xB_[i] / d[i]);
            for (int i = 0; i < m_; ++i) {
                if (d[i] <= bland_tol || xB_[i] / d[i] > tmin + opt_.tol) continue;
                if (r < 0 || basis_[i] < basis_[r]) r = i;
            }
            return r;
        }
        const double delta = 1e-9 * (1.0 + xmax);
        double theta_max = std::numeric_limits<double>::infinity();
        for (int i = 0; i < m_; ++i)
            if (d[i] > piv_tol) theta_max = std::min(theta_max, (xB_[i] + delta) / d[i]);
        for (int i = 0; i < m_; ++i) {
            if (d[i] <= piv_tol || xB_[i] / d[i] > theta_max) continue;
            if (r < 0 || d[i] > d[r]) r = i;
        }
        return r;
    }

    bool has_basic_artificial() const {
        for (int r = 0; r < m_; ++r)
            if (basis_[r] >= n_) return true;
        return false;
    }

    // Final check of a basic solution, done before anything is reported as
    // optimal: every basic variable must be non-negative and Bx_B = b must hold,
    // both to a relative tolerance. A basis repair can leave the basis primal
    // infeasible (negative basics), which the primal simplex cannot recover
    // from; this check turns that into a reported failure, never a wrong optimum.
    bool primal_ok(double rel_tol = 1e-6) const {
        double xmax = 0.0, bmax = 0.0;
        for (double v : xB_) xmax = std::max(xmax, std::fabs(v));
        for (double v : b_) bmax = std::max(bmax, std::fabs(v));
        for (double v : xB_)
            if (v < -rel_tol * (1.0 + xmax)) return false;
        std::vector<double> r = b_;
        for (int k = 0; k < m_; ++k) {
            const SparseCol a = col(basis_[k]);
            for (int p = 0; p < a.nnz; ++p) r[a.idx[p]] -= a.val[p] * xB_[k];
        }
        for (double v : r)
            if (std::fabs(v) > rel_tol * (1.0 + bmax + xmax)) return false;
        return true;
    }

    // Break primal degeneracy: give every basic variable a small random positive
    // increase eps_k = 1e-7 (1 + |x_B,k|)(1 + u), u in [0, 1). The right-hand
    // side moves by B eps to stay consistent with the factors, so the change
    // survives refactorisation. The seed is fixed, so runs are reproducible.
    void perturb() {
        std::mt19937 rng(20260 + static_cast<unsigned>(res_.perturbations));
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        for (int k = 0; k < m_; ++k) {
            const double eps = 1e-7 * (1.0 + std::fabs(xB_[k])) * (1.0 + unif(rng));
            xB_[k] += eps;
            const SparseCol a = col(basis_[k]);
            for (int p = 0; p < a.nnz; ++p) b_[a.idx[p]] += a.val[p] * eps;
        }
        perturbed_ = true;
        res_.perturbations++;
    }

    // Restore the original right-hand side and recompute the basic values.
    bool remove_perturbation() {
        if (!perturbed_) return true;
        b_ = b_orig_;
        perturbed_ = false;
        return refactor();
    }

    bool perturbed() const { return perturbed_; }

    // Return to the starting (crash) basis after losing primal feasibility, and
    // continue more conservatively so the restart doesn't retrace the same path:
    // a 100x larger relative pivot tolerance and more frequent refactorisation.
    bool reset(const std::vector<int>& start) {
        pivot_rel_ = std::min(pivot_rel_ * 100.0, 1e-3);
        refactor_every_ = std::max(5, refactor_every_ / 5);
        res_.restarts++;
        set_basis(start);
        return refactor();
    }

    // d_j = cost_j - y'a_j for nonbasic allowed j (0 for basic columns).
    void recompute_reduced_costs(const std::vector<double>& cost, const std::vector<char>& allowed) {
        const std::vector<double> y = duals(cost);
        const int N = n_total();
        dj_.assign(N, 0.0);
        for (int j = 0; j < N; ++j)
            if (allowed[j] && pos_[j] < 0) dj_[j] = cost[j] - dot_col(j, y);
    }

    int select_entering(const std::vector<char>& allowed, const std::vector<double>& opt_tol, bool bland,
                        bool devex) const {
        const int N = n_total();
        int q = -1;
        double best = 0.0;
        for (int j = 0; j < N; ++j) {
            if (!allowed[j] || pos_[j] >= 0) continue;
            const double dj = dj_[j];
            if (dj >= -opt_tol[j]) continue;
            if (bland) return j;
            const double score = devex ? dj * dj / weight_[j] : -dj;
            if (score > best) { best = score; q = j; }
        }
        return q;
    }

    // Before the pivot (q enters at basis position r; alpha = B^-1 a_q):
    // compute the pivot row alpha_r = (e_r' B^-1) A, update the reduced costs
    // and the Devex reference weights.
    // Returns false, changing nothing, if the pivot element is unreliable: it is
    // computed twice, from the column (FTRAN: alpha[r]) and from the pivot row
    // (BTRAN: rho' a_q). When the two disagree, eta updates have degraded the
    // factors, and pivoting on that element can make the next basis singular.
    bool update_devex(int r, int q, const std::vector<double>& alpha, std::vector<double>& rho,
                      const std::vector<char>& allowed) {
        const PricingTimer timer(res_);
        std::fill(rho.begin(), rho.end(), 0.0);
        rho[r] = 1.0;
        timed_btran(rho);
        const double arq = alpha[r];
        if (std::fabs(dot_col(q, rho) - arq) > 1e-7 * (1.0 + std::fabs(arq))) {
            res_.pivot_mismatches++;
            return false;
        }
        const double ratio = dj_[q] / arq;
        const double wq = weight_[q];
        const int N = n_total();
        auto update = [&](int j, double arj) {
            if (!allowed[j] || pos_[j] >= 0 || j == q || arj == 0.0) return;
            dj_[j] -= ratio * arj;
            const double t = arj / arq;
            weight_[j] = std::max(weight_[j], t * t * wq);
        };

        rho_nz_.clear();
        long long row_work = 0;   // entries row-wise PRICE would touch
        for (int i = 0; i < m_; ++i) {
            if (rho[i] != 0.0) {
                rho_nz_.push_back(i);
                row_work += Rp_[i + 1] - Rp_[i] + 1;
            }
        }
        res_.rho_density_sum += static_cast<double>(rho_nz_.size()) / m_;
        const long long col_work = static_cast<long long>(Ai_.size()) + N;   // every column is visited
        const bool rowwise = opt_.price_mode == PriceMode::Row ||
                             (opt_.price_mode == PriceMode::Auto && row_work < col_work);
        if (rowwise) {
            // alpha_r = sum over nonzero rho_i of rho_i * A(i, :), accumulated sparsely.
            res_.price_rowwise++;
            if (static_cast<int>(row_mark_.size()) < N) {
                row_mark_.assign(N, 0);
                row_val_.assign(N, 0.0);
            }
            ++row_stamp_;
            touched_.clear();
            auto add = [&](int j, double v) {
                if (row_mark_[j] != row_stamp_) {
                    row_mark_[j] = row_stamp_;
                    row_val_[j] = 0.0;
                    touched_.push_back(j);
                }
                row_val_[j] += v;
            };
            for (int i : rho_nz_) {
                const double ri = rho[i];
                for (int p = Rp_[i]; p < Rp_[i + 1]; ++p) add(Rj_[p], ri * Rx_[p]);
                if (art_of_row_[i] >= 0) add(n_ + art_of_row_[i], ri);
            }
            for (int j : touched_) update(j, row_val_[j]);
        } else {
            res_.price_columnwise++;
            for (int j = 0; j < N; ++j) {
                if (!allowed[j] || pos_[j] >= 0 || j == q) continue;
                update(j, dot_col(j, rho));
            }
        }
        const int leaving = basis_[r];
        dj_[leaving] = allowed[leaving] ? -ratio : 0.0;
        weight_[leaving] = std::max(wq / (arq * arq), 1.0);
        dj_[q] = 0.0;
        if (weight_[leaving] > 1e6) std::fill(weight_.begin(), weight_.end(), 1.0);  // reset the framework
        return true;
    }

    // Pivot zero-level artificials out of the basis where a structural column allows it.
    bool drive_out_artificials() {
        std::vector<double> rho(m_), d(m_);
        for (int r = 0; r < m_; ++r) {
            if (basis_[r] < n_) continue;
            std::fill(rho.begin(), rho.end(), 0.0);
            rho[r] = 1.0;
            timed_btran(rho);                               // row r of B^-1
            int best_j = -1;
            double best = 1e-7;
            for (int j = 0; j < n_; ++j) {
                if (pos_[j] >= 0) continue;
                const double v = std::fabs(dot_col(j, rho));
                if (v > best) { best = v; best_j = j; }
            }
            if (best_j < 0) continue;                       // redundant row
            column_ftran(best_j, d);
            if (!pivot(r, best_j, d)) return false;
        }
        return true;
    }

    std::vector<double> primal() const {
        std::vector<double> x(n_, 0.0);
        for (int r = 0; r < m_; ++r)
            if (basis_[r] < n_) x[basis_[r]] = xB_[r];
        return x;
    }

    const std::vector<int>& basis() const { return basis_; }

private:
    int m_, n_;
    std::vector<int> Ap_, Ai_;
    std::vector<double> Ax_, b_;
    const SimplexOptions& opt_;
    SimplexResult& res_;
    std::vector<int> art_row_;
    double one_ = 1.0;
    std::vector<int> art_of_row_;                 // row -> artificial index, or -1
    std::vector<int> Rp_, Rj_;                    // CSR copy of A
    std::vector<double> Rx_;
    std::vector<int> basis_, pos_;
    std::vector<double> xB_, dj_, weight_;
    std::vector<int> rho_nz_, touched_, row_mark_;
    std::vector<double> row_val_;
    int row_stamp_ = 0;
    double pivot_rel_ = 1e-7;      // relative pivot tolerance in the ratio test
    int refactor_every_ = 50;
    std::vector<double> b_orig_;   // right-hand side before any perturbation
    bool perturbed_ = false;
    SparseLU lu_;
};

}  // namespace

SimplexResult solve_simplex(int m, int n,
                            const std::vector<int>& Ap, const std::vector<int>& Ai, const std::vector<double>& Ax_in,
                            const std::vector<double>& b_in, const std::vector<double>& c,
                            const SimplexOptions& opt_in) {
    const auto t_start = Clock::now();
    SimplexResult res;
    SimplexOptions opt = opt_in;
    if (opt.max_iter < 0) opt.max_iter = std::max<long long>(10000, 50LL * (m + n));

    if (m == 0) {
        res.x.assign(n, 0.0);
        res.s = c;
        res.status = Status::Optimal;
        for (int j = 0; j < n; ++j)
            if (c[j] < -opt.tol) { res.status = Status::Unbounded; res.message = "no constraints and a negative cost"; }
        res.time_total = seconds_since(t_start);
        return res;
    }

    // Flip rows with b < 0 so that b >= 0.
    std::vector<double> b = b_in, Ax = Ax_in;
    std::vector<char> flip(m, 0);
    for (int i = 0; i < m; ++i)
        if (b[i] < 0) { flip[i] = 1; b[i] = -b[i]; }
    for (size_t p = 0; p < Ax.size(); ++p)
        if (flip[Ai[p]]) Ax[p] = -Ax[p];

    // Crash basis: positive singleton columns, preferring later columns (slacks).
    std::vector<int> basis(m, -1);
    for (int j = n - 1; j >= 0; --j) {
        if (Ap[j + 1] - Ap[j] != 1) continue;
        const int r = Ai[Ap[j]];
        if (basis[r] < 0 && Ax[Ap[j]] > 0) basis[r] = j;
    }

    // Every row gets an artificial column n + r. Those of rows the crash basis
    // leaves uncovered start in the basis; the rest stand by for basis repair.
    // Artificials never enter the basis through pricing.
    Engine eng(m, n, Ap, Ai, Ax, b, opt, res);
    for (int r = 0; r < m; ++r) {
        eng.add_artificial(r);
        if (basis[r] < 0) basis[r] = n + r;
    }
    eng.set_basis(basis);
    if (!eng.refactor()) {
        res.status = Status::NumericalError;
        res.message = "singular starting basis";
        return res;
    }

    const int N = n + m;
    std::vector<char> allowed(N, 0);
    std::fill(allowed.begin(), allowed.begin() + n, 1);
    auto finish = [&](Status st, const std::vector<double>& cost, const std::string& msg) {
        res.status = st;
        if (!msg.empty()) res.message = res.message.empty() ? msg : msg + ": " + res.message;
        res.x = eng.primal();
        std::vector<double> y = eng.duals(cost);
        res.s.assign(n, 0.0);
        for (int j = 0; j < n; ++j) res.s[j] = cost[j] - eng.dot_col(j, y);
        for (int i = 0; i < m; ++i)
            if (flip[i]) y[i] = -y[i];
        res.y = y;
        res.basis = eng.basis();
        res.time_total = seconds_since(t_start);
        return res;
    };

    std::vector<double> cost1(N, 0.0), cost2(N, 0.0);
    for (int j = n; j < N; ++j) cost1[j] = 1.0;
    std::copy(c.begin(), c.end(), cost2.begin());
    double bmax = 0.0;
    for (double v : b) bmax = std::max(bmax, v);
    const double feas_limit = opt.feas_tol * (1.0 + bmax);

    // Phase 1 drives the artificials to zero, phase 2 optimises. A basis repair
    // can bring an artificial back at a positive level (then the two phases run
    // again from the repaired basis) or leave basic variables negative, which
    // the primal simplex cannot fix (then it restarts from the crash basis).
    // Nothing is reported optimal without passing the final primal check.
    const std::vector<int> start = basis;
    std::string last_problem;
    for (int round = 0; round < 8; ++round) {
        if (!eng.primal_ok()) {
            last_problem = "a basis repair left the basis primal infeasible";
            if (!eng.reset(start)) break;
        }
        if (eng.has_basic_artificial()) {
            Status st = eng.run(cost1, allowed, opt.max_iter - res.iterations, true);
            if (st == Status::IterationLimit) return finish(st, cost1, "stopped during phase 1");
            if (st == Status::NumericalError) return finish(st, cost1, "stopped during phase 1");
            if (eng.perturbed()) {                                // finish phase 1 on the real problem
                if (!eng.remove_perturbation()) return finish(Status::NumericalError, cost1, "refactorisation failed");
                continue;
            }
            if (!eng.primal_ok()) continue;                      // recover from the crash basis
            if (eng.objective(cost1) > feas_limit)
                return finish(Status::Infeasible, cost1, "phase 1 ended with positive infeasibility");
            if (!eng.drive_out_artificials()) return finish(Status::NumericalError, cost1, "refactorisation failed");
        }
        Status st = eng.run(cost2, allowed, opt.max_iter - res.iterations, false);
        if (eng.perturbed()) {                                    // confirm on the real problem
            if (!eng.remove_perturbation()) return finish(Status::NumericalError, cost2, "refactorisation failed");
            if (st == Status::Optimal) continue;
        }
        if (st == Status::Unbounded && eng.primal_ok())
            return finish(st, cost2, "found an improving ray with no blocking constraint");
        if (st != Status::Optimal && st != Status::Unbounded) return finish(st, cost2, "");
        if (!eng.primal_ok()) continue;
        if (eng.objective(cost1) <= feas_limit) return finish(Status::Optimal, cost2, "");
    }
    return finish(Status::NumericalError, cost2,
                  last_problem.empty() ? "could not recover a primal feasible basis" : last_problem);
}

}  // namespace lpcore
