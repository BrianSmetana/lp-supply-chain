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

class Engine {
public:
    Engine(int m, int n, std::vector<int> Ap, std::vector<int> Ai, std::vector<double> Ax,
           std::vector<double> b, const SimplexOptions& opt, SimplexResult& res)
        : m_(m), n_(n), Ap_(std::move(Ap)), Ai_(std::move(Ai)), Ax_(std::move(Ax)), b_(std::move(b)),
          opt_(opt), res_(res) {}

    // Columns 0..n-1 are A; columns n.. are artificial unit columns.
    SparseCol col(int j) const {
        if (j < n_) return {Ai_.data() + Ap_[j], Ax_.data() + Ap_[j], Ap_[j + 1] - Ap_[j]};
        return {&art_row_[j - n_], &one_, 1};
    }

    int n_total() const { return n_ + static_cast<int>(art_row_.size()); }

    void add_artificial(int row) { art_row_.push_back(row); }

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
        int streak = 0;
        std::vector<double> d(m_);
        while (true) {
            const std::vector<double> y = duals(cost);

            auto t0 = Clock::now();
            const bool bland = opt_.bland || streak >= opt_.bland_after;
            int q = -1;
            double best = -opt_tol;
            const int N = n_total();
            for (int j = 0; j < N; ++j) {
                if (!allowed[j] || pos_[j] >= 0) continue;
                const double dj = cost[j] - dot_col(j, y);
                if (dj < -opt_tol) {
                    if (bland) { q = j; break; }
                    if (dj < best) { best = dj; q = j; }
                }
            }
            res_.time_pricing += seconds_since(t0);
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
            if (!pivot(r, q, d)) return Status::NumericalError;
            res_.iterations++;
            budget--;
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
    std::vector<int> basis_, pos_;
    std::vector<double> xB_;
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
