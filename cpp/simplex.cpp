#include "simplex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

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

    bool refactor() {
        auto t0 = Clock::now();
        const bool ok = lu_.factor(m_, [&](int k) { return col(basis_[k]); });
        res_.time_factor += seconds_since(t0);
        res_.refactorizations++;
        if (!ok) return false;
        xB_ = b_;
        timed_ftran(xB_);
        clip();
        return true;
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
        const double theta = xB_[r] / d[r];
        for (int i = 0; i < m_; ++i) xB_[i] -= theta * d[i];
        xB_[r] = theta;
        lu_.add_eta(r, d);
        pos_[basis_[r]] = -1;
        basis_[r] = q;
        pos_[q] = r;
        if (lu_.n_etas() >= opt_.refactor_every) return refactor();
        clip();
        return true;
    }

    Status run(const std::vector<double>& cost, const std::vector<char>& allowed, long long budget) {
        double cmax = 0.0;
        for (double v : cost) cmax = std::max(cmax, std::fabs(v));
        const double opt_tol = opt_.tol * (1.0 + cmax);
        const bool devex = opt_.pricing == Pricing::Devex;
        const int N = n_total();
        int streak = 0;
        std::vector<double> d(m_), rho(m_);
        // Devex keeps reduced costs up to date from the pivot row; refresh them
        // from scratch at the start, after every refactorisation, and before
        // declaring optimality.
        bool fresh = false;
        if (devex) {
            const PricingTimer timer(res_);
            recompute_reduced_costs(cost, allowed);
            fresh = true;
            weight_.assign(N, 1.0);
        }
        while (true) {
            int q;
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
            double tmin = std::numeric_limits<double>::infinity();
            for (int i = 0; i < m_; ++i)
                if (d[i] > opt_.tol) tmin = std::min(tmin, xB_[i] / d[i]);
            if (!std::isfinite(tmin)) {
                res_.ray.assign(n_, 0.0);
                if (q < n_) res_.ray[q] = 1.0;
                for (int i = 0; i < m_; ++i)
                    if (basis_[i] < n_) res_.ray[basis_[i]] = -d[i];
                return Status::Unbounded;
            }
            int r = -1;
            for (int i = 0; i < m_; ++i) {
                if (d[i] <= opt_.tol || xB_[i] / d[i] > tmin + opt_.tol) continue;
                if (r < 0) { r = i; continue; }
                if (bland ? basis_[i] < basis_[r] : d[i] > d[r]) r = i;
            }
            streak = (xB_[r] / d[r] <= opt_.tol) ? streak + 1 : 0;
            if (devex) update_devex(r, q, d, rho, allowed);
            if (!pivot(r, q, d)) return Status::NumericalError;
            res_.iterations++;
            budget--;
            fresh = false;
            if (devex && lu_.n_etas() == 0) {        // pivot() just refactorised
                const PricingTimer timer(res_);
                recompute_reduced_costs(cost, allowed);
                fresh = true;
            }
        }
    }

    // d_j = cost_j - y'a_j for nonbasic allowed j (0 for basic columns).
    void recompute_reduced_costs(const std::vector<double>& cost, const std::vector<char>& allowed) {
        const std::vector<double> y = duals(cost);
        const int N = n_total();
        dj_.assign(N, 0.0);
        for (int j = 0; j < N; ++j)
            if (allowed[j] && pos_[j] < 0) dj_[j] = cost[j] - dot_col(j, y);
    }

    int select_entering(const std::vector<char>& allowed, double opt_tol, bool bland, bool devex) const {
        const int N = n_total();
        int q = -1;
        double best = 0.0;
        for (int j = 0; j < N; ++j) {
            if (!allowed[j] || pos_[j] >= 0) continue;
            const double dj = dj_[j];
            if (dj >= -opt_tol) continue;
            if (bland) return j;
            const double score = devex ? dj * dj / weight_[j] : -dj;
            if (score > best) { best = score; q = j; }
        }
        return q;
    }

    // Before the pivot (q enters at basis position r; alpha = B^-1 a_q):
    // compute the pivot row alpha_r = (e_r' B^-1) A, update the reduced costs
    // and the Devex reference weights.
    void update_devex(int r, int q, const std::vector<double>& alpha, std::vector<double>& rho,
                      const std::vector<char>& allowed) {
        const PricingTimer timer(res_);
        std::fill(rho.begin(), rho.end(), 0.0);
        rho[r] = 1.0;
        timed_btran(rho);
        const double arq = alpha[r];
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

    Engine eng(m, n, Ap, Ai, Ax, b, opt, res);
    int n_art = 0;
    for (int r = 0; r < m; ++r)
        if (basis[r] < 0) { eng.add_artificial(r); basis[r] = n + n_art++; }
    eng.set_basis(basis);
    if (!eng.refactor()) {
        res.status = Status::NumericalError;
        res.message = "singular starting basis";
        return res;
    }

    const int N = n + n_art;
    std::vector<char> allowed(N, 1);
    auto finish = [&](Status st, const std::vector<double>& cost, const std::string& msg) {
        res.status = st;
        res.message = msg;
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

    if (n_art > 0) {
        std::vector<double> cost1(N, 0.0);
        for (int j = n; j < N; ++j) cost1[j] = 1.0;
        Status st = eng.run(cost1, allowed, opt.max_iter);
        if (st != Status::Optimal) return finish(st, cost1, "stopped during phase 1");
        double bmax = 0.0;
        for (double v : b) bmax = std::max(bmax, v);
        const double infeas = eng.objective(cost1);
        if (infeas > opt.feas_tol * (1.0 + bmax))
            return finish(Status::Infeasible, cost1, "phase 1 ended with positive infeasibility");
        if (!eng.drive_out_artificials()) return finish(Status::NumericalError, cost1, "refactorisation failed");
        for (int j = n; j < N; ++j) allowed[j] = 0;
    }

    std::vector<double> cost2(N, 0.0);
    std::copy(c.begin(), c.end(), cost2.begin());
    Status st = eng.run(cost2, allowed, opt.max_iter - res.iterations);
    return finish(st, cost2,
                  st == Status::Unbounded ? "found an improving ray with no blocking constraint" : "");
}

}  // namespace lpcore
