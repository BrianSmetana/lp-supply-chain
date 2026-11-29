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
        if (start_basis_.empty()) start_basis_ = basis;   // remember the crash basis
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

    // Round-off guard for the primal simplex, whose basic values should never
    // be negative. Disabled while the dual simplex runs: there, negative basic
    // values are the primal infeasibilities it is working on, and zeroing them
    // would make x_B inconsistent with B^-1 b.
    void clip() {
        if (no_clip_) return;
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

    // Column q enters at basis position r (d = B^-1 a_q). The primal simplex
    // clamps the step at 0: its Harris test can pick a row a hair below zero,
    // and it must never step backwards. The dual simplex passes clamp = false:
    // its leaving row is infeasible by construction and the step is exact.
    bool pivot(int r, int q, const std::vector<double>& d, bool clamp = true) {
        const double theta = (clamp ? std::max(xB_[r], 0.0) : xB_[r]) / d[r];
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
        bool devex = opt_.pricing == Pricing::Devex && !devex_off_;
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
                // Inconsistent pivot. If this keeps happening, the model is too badly
                // conditioned for Devex's updated reduced costs: switch the rest of the
                // solve to Dantzig pricing, which recomputes them from fresh duals.
                if (++mismatches_ >= kMismatchLimit) {
                    devex = false;
                    devex_off_ = true;
                    res_.pricing_fallbacks++;
                    // By now Devex has usually steered into badly conditioned bases
                    // (repairs at every refactorisation), so start again cleanly from
                    // the crash basis, unperturbed, with Dantzig pricing. If this is
                    // phase 2, the driver sends any positive artificials back
                    // through phase 1.
                    b_ = b_orig_;
                    perturbed_ = false;
                    set_basis(start_basis_);
                    if (!refactor()) return Status::NumericalError;
                    streak = 0;
                    continue;
                }
                // Otherwise refactorise and redo the iteration. With fresh factors (no
                // etas) there is nothing better to do than go ahead, then recompute the
                // reduced costs exactly.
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

    // Check an unboundedness certificate before it is reported: the ray must
    // satisfy A ray = 0 and ray >= 0 (relative to its size and A's entries) and
    // strictly improve the objective. The ray lives in structural space, so a
    // basic artificial that moves along it - possible after basis repairs -
    // shows up here as A ray != 0.
    bool ray_ok(const std::vector<double>& c) const {
        const std::vector<double>& ray = res_.ray;
        if (static_cast<int>(ray.size()) != n_) return false;
        double rmax = 0.0, amax = 0.0, cmax = 0.0, cr = 0.0;
        for (int j = 0; j < n_; ++j) {
            rmax = std::max(rmax, std::fabs(ray[j]));
            cmax = std::max(cmax, std::fabs(c[j]));
            cr += c[j] * ray[j];
        }
        for (double v : Ax_) amax = std::max(amax, std::fabs(v));
        if (rmax == 0.0) return false;
        std::vector<double> r(m_, 0.0);
        for (int j = 0; j < n_; ++j) {
            if (ray[j] < -1e-9 * rmax) return false;
            if (ray[j] == 0.0) continue;
            for (int p = Ap_[j]; p < Ap_[j + 1]; ++p) r[Ai_[p]] += Ax_[p] * ray[j];
        }
        for (double v : r)
            if (std::fabs(v) > 1e-7 * amax * rmax) return false;
        return cr < -1e-9 * cmax * rmax;
    }

    // Back to the crash basis without the conservative settings of reset().
    bool restore(const std::vector<int>& start) {
        b_ = b_orig_;
        perturbed_ = false;
        set_basis(start);
        return refactor();
    }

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

    // ------------------------------------------------------------ dual simplex
    //
    // Works on the same standard form and basis as the primal, with these
    // conventions:
    //   * structural variables have bounds [0, inf); artificials are fixed at 0,
    //     so a positive artificial is a primal infeasibility like a negative
    //     structural, and artificials never enter;
    //   * every nonbasic variable sits at 0, so x_B = B^-1 b throughout;
    //   * the dual simplex keeps reduced costs d_j >= 0 (dual feasibility) and
    //     drives out primal infeasibilities. When none remain, the basis is
    //     optimal for the working costs.
    // Working costs = original costs + a tiny random perturbation (against dual
    // degeneracy) + shifts that make any negative reduced cost slightly
    // positive. The driver then restores the original costs and lets the
    // primal simplex finish: its basis is already primal feasible.

    // Pivot row alpha_r = rho' A over nonbasic structural columns, row-wise or
    // column-wise as in update_devex. Results: touched_ (columns) and row_val_.
    void dual_pivot_row(const std::vector<double>& rho) {
        const PricingTimer timer(res_);
        const int N = n_total();
        if (static_cast<int>(row_mark_.size()) < N) {
            row_mark_.assign(N, 0);
            row_val_.assign(N, 0.0);
        }
        ++row_stamp_;
        touched_.clear();
        long long row_work = 0;
        rho_nz_.clear();
        for (int i = 0; i < m_; ++i) {
            if (rho[i] != 0.0) {
                rho_nz_.push_back(i);
                row_work += Rp_[i + 1] - Rp_[i];
            }
        }
        res_.rho_density_sum += static_cast<double>(rho_nz_.size()) / m_;
        const long long col_work = static_cast<long long>(Ai_.size()) + n_;
        const bool rowwise = opt_.price_mode == PriceMode::Row ||
                             (opt_.price_mode == PriceMode::Auto && row_work < col_work);
        if (rowwise) {
            res_.price_rowwise++;
            for (int i : rho_nz_) {
                const double ri = rho[i];
                for (int p = Rp_[i]; p < Rp_[i + 1]; ++p) {
                    const int j = Rj_[p];
                    if (row_mark_[j] != row_stamp_) {
                        row_mark_[j] = row_stamp_;
                        row_val_[j] = 0.0;
                        touched_.push_back(j);
                    }
                    row_val_[j] += ri * Rx_[p];
                }
            }
        } else {
            res_.price_columnwise++;
            for (int j = 0; j < n_; ++j) {
                if (pos_[j] >= 0) continue;
                const double v = dot_col(j, rho);
                if (v == 0.0) continue;
                row_mark_[j] = row_stamp_;
                row_val_[j] = v;
                touched_.push_back(j);
            }
        }
    }

    // Exact dual steepest-edge weights ||e_r' B^-1||^2 where cheap: a basis
    // column with a single entry a contributes 1/a^2 (exact when the basis is a
    // permuted diagonal, as the crash basis is). Otherwise 1.
    void init_dse_weights() {
        dse_.assign(m_, 1.0);
        for (int k = 0; k < m_; ++k) {
            const SparseCol a = col(basis_[k]);
            if (a.nnz == 1 && a.val[0] != 0.0) dse_[k] = 1.0 / (a.val[0] * a.val[0]);
        }
    }

    // Keep the working costs dual feasible: shift any column whose reduced cost
    // fell below -tol so that it becomes slightly positive.
    void shift_costs(std::vector<double>& cost, double dtol) {
        for (int j = 0; j < n_; ++j) {
            if (pos_[j] >= 0 || dj_[j] >= -dtol) continue;
            const double delta = -dj_[j] + dtol * (1.0 + std::fabs(cost[j]));
            cost[j] += delta;
            dj_[j] += delta;
            res_.cost_shifts++;
        }
    }

    Status run_dual(const std::vector<double>& cost_in, long long budget) {
        struct NoClip {
            bool& flag;
            explicit NoClip(bool& f) : flag(f) { flag = true; }
            ~NoClip() { flag = false; }
        } no_clip(no_clip_);
        const int N = n_total();
        const double ptol = 1e-7;      // primal feasibility tolerance (scaled problem)
        const double dtol = 1e-7;      // dual feasibility tolerance
        std::vector<char> allowed(N, 0);
        std::fill(allowed.begin(), allowed.begin() + n_, 1);   // artificials are fixed at 0
        std::vector<double> cost = cost_in;
        {
            std::mt19937 rng(777);
            std::uniform_real_distribution<double> unif(0.0, 1.0);
            for (int j = 0; j < n_; ++j) cost[j] += 1e-7 * (1.0 + std::fabs(cost[j])) * (1.0 + unif(rng));
        }
        std::vector<double> rho(m_), alpha(m_), tau(m_);
        init_dse_weights();
        recompute_reduced_costs(cost, allowed);
        shift_costs(cost, dtol);
        bool retried = false;
        long long repairs_seen = res_.basis_repairs;

        auto refresh = [&]() {          // after a refactorisation
            if (res_.basis_repairs != repairs_seen) {   // repaired positions have stale weights
                std::fill(dse_.begin(), dse_.end(), 1.0);
                repairs_seen = res_.basis_repairs;
            }
            recompute_reduced_costs(cost, allowed);
            shift_costs(cost, dtol);
        };

        while (true) {
            // CHUZR: the most infeasible basic variable, weighted by DSE.
            int r = -1;
            bool to_upper = false;
            double best = 0.0;
            for (int i = 0; i < m_; ++i) {
                double infeas = 0.0;
                bool up = false;
                if (xB_[i] < -ptol) infeas = -xB_[i];
                else if (basis_[i] >= n_ && xB_[i] > ptol) { infeas = xB_[i]; up = true; }
                if (infeas == 0.0) continue;
                const double score = infeas * infeas / dse_[i];
                if (score > best) { best = score; r = i; to_upper = up; }
            }
            if (r < 0) return Status::Optimal;
            if (budget <= 0) return Status::IterationLimit;

            // BTRAN for row r of B^-1, and refresh its DSE weight exactly.
            std::fill(rho.begin(), rho.end(), 0.0);
            rho[r] = 1.0;
            timed_btran(rho);
            double rr = 0.0;
            for (double v : rho) rr += v * v;
            dse_[r] = std::max(rr, 1e-12);

            // PRICE: pivot row. CHUZC: Harris two-pass dual ratio test.
            // Leaving to its lower bound (x_r < 0) needs alpha_rj < 0; an
            // artificial leaving to its upper bound 0 (x_r > 0) needs alpha_rj > 0.
            dual_pivot_row(rho);
            const double sgn = to_upper ? 1.0 : -1.0;
            double tmax = 0.0;
            for (int j : touched_)
                if (pos_[j] < 0) tmax = std::max(tmax, sgn * row_val_[j]);
            const double piv_tol = std::max(1e-9, 1e-7 * tmax);
            double theta_max = std::numeric_limits<double>::infinity();
            for (int j : touched_) {
                if (pos_[j] >= 0) continue;
                const double t = sgn * row_val_[j];
                if (t > piv_tol) theta_max = std::min(theta_max, std::max(dj_[j] + dtol, 0.0) / t);
            }
            int q = -1;
            for (int j : touched_) {
                if (pos_[j] >= 0) continue;
                const double t = sgn * row_val_[j];
                if (t <= piv_tol || dj_[j] / t > theta_max) continue;
                if (q < 0 || t > sgn * row_val_[q]) q = j;
            }
            if (q < 0) {
                if (lu_.n_etas() > 0 && !retried) {      // rule out stale factors first
                    retried = true;
                    if (!refactor()) return Status::NumericalError;
                    refresh();
                    continue;
                }
                res_.message = "dual ray found: no column can repair row infeasibility";
                return Status::Infeasible;
            }
            const double t_q = sgn * row_val_[q];

            // FTRAN the entering column; check the pivot against the row's value.
            column_ftran(q, alpha);
            if (std::fabs(alpha[r] - row_val_[q]) > 1e-7 * (1.0 + std::fabs(alpha[r]))) {
                res_.pivot_mismatches++;
                if (lu_.n_etas() > 0) {
                    if (!refactor()) return Status::NumericalError;
                    refresh();
                    continue;
                }
            }
            retried = false;

            // Update reduced costs along the pivot row.
            const double theta_d = std::max(dj_[q], 0.0) / t_q;
            for (int j : touched_) {
                if (pos_[j] >= 0 || j == q) continue;
                dj_[j] -= theta_d * sgn * row_val_[j];
            }
            const int leaving = basis_[r];

            // Dual steepest-edge update (needs tau = B^-1 rho before the basis changes).
            tau = rho;
            timed_ftran(tau);
            const double arq = alpha[r];
            const double wr = dse_[r];
            for (int i = 0; i < m_; ++i) {
                if (i == r || alpha[i] == 0.0) continue;
                const double ratio = alpha[i] / arq;
                dse_[i] = std::max(dse_[i] + ratio * (ratio * wr - 2.0 * tau[i]), 1e-12);
            }
            dse_[r] = std::max(wr / (arq * arq), 1e-12);

            if (!pivot(r, q, alpha, /*clamp=*/false)) return Status::NumericalError;
            res_.iterations++;
            res_.dual_iterations++;
            budget--;
            dj_[q] = 0.0;
            if (leaving < n_) dj_[leaving] = theta_d;           // leaves at its lower bound
            if (lu_.n_etas() == 0) refresh();                   // pivot() refactorised
        }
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
    std::vector<double> dse_;                     // dual steepest-edge weights, by basis position
    std::vector<int> rho_nz_, touched_, row_mark_;
    std::vector<double> row_val_;
    int row_stamp_ = 0;
    double pivot_rel_ = 1e-7;      // relative pivot tolerance in the ratio test
    int refactor_every_ = 50;
    std::vector<double> b_orig_;   // right-hand side before any perturbation
    bool perturbed_ = false;
    bool no_clip_ = false;                      // set while the dual simplex runs
    static constexpr int kMismatchLimit = 25;   // pivot mismatches before falling back to Dantzig
    int mismatches_ = 0;
    bool devex_off_ = false;                    // set once the solve has fallen back to Dantzig
    std::vector<int> start_basis_;              // the crash basis, for restarts
    SparseLU lu_;
};

SimplexResult solve_once(int m, int n,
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

    // Dual simplex first, if asked: it ends (on perturbed and shifted costs)
    // with a primal feasible basis, and the primal loop below, started from
    // that basis with the true costs, removes the perturbation and shifts.
    // Anything other than Optimal hands the problem to the primal from the
    // crash basis; the primal's phase 1 is the authority on infeasibility.
    if (opt.algorithm == Algorithm::Dual) {
        // Start from a basis with zero-cost columns only: singleton slacks of
        // cost 0 where there are any, fixed artificials elsewhere. Then y = 0
        // and d = c, so only negative costs need shifting. (The primal crash
        // basis can hold costly singletons, which make y nonzero and could
        // leave thousands of reduced costs negative.)
        std::vector<int> dual_start(m, -1);
        for (int j = n - 1; j >= 0; --j) {
            if (Ap[j + 1] - Ap[j] != 1 || c[j] != 0.0) continue;
            const int r = Ai[Ap[j]];
            if (dual_start[r] < 0 && Ax[Ap[j]] > 0) dual_start[r] = j;
        }
        for (int r = 0; r < m; ++r)
            if (dual_start[r] < 0) dual_start[r] = n + r;
        eng.set_basis(dual_start);
        if (!eng.refactor()) return finish(Status::NumericalError, cost2, "singular starting basis");
        const Status st = eng.run_dual(cost2, opt.max_iter);
        if (st != Status::Optimal || !eng.primal_ok()) {
            res.dual_fallback = true;
            if (st == Status::IterationLimit) return finish(st, cost2, "stopped during the dual simplex");
            if (!eng.restore(start)) return finish(Status::NumericalError, cost2, "refactorisation failed");
        }
    }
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
        if (st == Status::Unbounded && eng.primal_ok()) {
            if (eng.ray_ok(c)) return finish(st, cost2, "found an improving ray with no blocking constraint");
            last_problem = "an unboundedness ray failed verification";
            res.ray.clear();
            if (opt.algorithm == Algorithm::Dual)                  // solve_simplex reruns the primal afresh
                return finish(Status::NumericalError, cost2, last_problem);
            if (!eng.reset(start)) break;                          // retry conservatively
            continue;
        }
        if (st != Status::Optimal && st != Status::Unbounded) return finish(st, cost2, "");
        if (!eng.primal_ok()) continue;
        if (eng.objective(cost1) <= feas_limit) return finish(Status::Optimal, cost2, "");
    }
    return finish(Status::NumericalError, cost2,
                  last_problem.empty() ? "could not recover a primal feasible basis" : last_problem);
}

}  // namespace

// The dual path never does worse than the primal: if it ends in a numerical
// failure, the primal simplex solves the problem again from scratch (a fresh
// engine, so none of the dual run's state carries over).
SimplexResult solve_simplex(int m, int n,
                            const std::vector<int>& Ap, const std::vector<int>& Ai, const std::vector<double>& Ax,
                            const std::vector<double>& b, const std::vector<double>& c,
                            const SimplexOptions& opt) {
    SimplexResult first = solve_once(m, n, Ap, Ai, Ax, b, c, opt);
    if (opt.algorithm != Algorithm::Dual || first.status != Status::NumericalError) return first;
    SimplexOptions primal = opt;
    primal.algorithm = Algorithm::Primal;
    SimplexResult res = solve_once(m, n, Ap, Ai, Ax, b, c, primal);
    res.dual_fallback = true;
    res.dual_iterations = first.dual_iterations;
    res.cost_shifts = first.cost_shifts;
    res.iterations += first.iterations;
    res.refactorizations += first.refactorizations;
    res.basis_repairs += first.basis_repairs;
    res.perturbations += first.perturbations;
    res.pivot_mismatches += first.pivot_mismatches;
    res.price_rowwise += first.price_rowwise;
    res.price_columnwise += first.price_columnwise;
    res.rho_density_sum += first.rho_density_sum;
    res.time_factor += first.time_factor;
    res.time_solve += first.time_solve;
    res.time_pricing += first.time_pricing;
    res.time_total += first.time_total;
    return res;
}

}  // namespace lpcore
