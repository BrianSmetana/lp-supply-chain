// Sparse LU factorisation of a simplex basis, with product-form (eta) updates.
//
// Factorisation: P B Q = L U, computed left-looking one column at a time
// (Gilbert & Peierls, 1988; the structure follows Davis's CSparse cs_lu).
// For each column the sparse triangular solve L x = B(:, q_k) only touches the
// nonzeros reachable in the graph of L, found by depth-first search, so the
// work is proportional to the flops rather than to m. Rows are chosen by
// threshold partial pivoting. Before the numerical factorisation, a symbolic
// pass peels off the triangular part of the basis (Suhl & Suhl, 1990):
// column singletons, then row singletons, repeatedly, each with its pivot row
// fixed in advance. These cause no fill. The remaining "bump" columns follow
// in order of increasing nonzero count within the bump, and each picks, among
// the rows whose entry is within a factor `kThreshold` of the column's largest,
// the row with the fewest bump nonzeros (a static Markowitz-style tie-break).
//
// Updates: after a pivot that replaces basis position r by a column whose
// FTRAN is d, B_new^-1 = E B_old^-1, where E is the identity with column r
// replaced by eta: eta_r = 1/d_r, eta_i = -d_i/d_r. Etas are stored sparsely
// and applied after the LU solves in FTRAN, and before them, in reverse
// order, in BTRAN. The basis is refactorised periodically.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace lpcore {

struct SparseCol {
    const int* idx;
    const double* val;
    int nnz;
};

class SparseLU {
public:
    // Factor the m x m basis whose column at basis position k is col(k).
    // Returns false if the basis is numerically singular: a column whose best
    // pivot is below rel_tol times the column's largest entry is dependent on
    // the columns before it. The factorisation then carries on past it, and
    // deficient_positions() / unpivoted_rows() say which basis positions failed
    // and which rows were left without a pivot, so the caller can repair the
    // basis by swapping in unit columns for those rows.
    template <class ColFn>
    bool factor(int m_, ColFn col, double rel_tol = 1e-11) {
        m = m_;
        order_columns(col);

        pinv.assign(m, -1);
        Lp.assign(m + 1, 0);
        Up.assign(m + 1, 0);
        Li.clear(); Lx.clear(); Ui.clear(); Ux.clear();
        xi_.assign(m, 0);
        stack_.assign(m, 0);
        pstack_.assign(m, 0);
        mark_.assign(m, 0);
        stamp_ = 0;
        work_.assign(m, 0.0);
        clear_etas();
        deficient_.clear();
        unpivoted_.clear();

        for (int k = 0; k < m; ++k) {
            Lp[k] = static_cast<int>(Li.size());
            Up[k] = static_cast<int>(Ui.size());
            const SparseCol column = col(q[k]);
            double colmax = 0.0;
            for (int p = 0; p < column.nnz; ++p) colmax = std::max(colmax, std::fabs(column.val[p]));
            const int top = spsolve(column);
            int ipiv = -1;
            double best = -1.0;
            for (int p = top; p < m; ++p) {
                const int i = xi_[p];
                if (pinv[i] < 0) {
                    const double t = std::fabs(work_[i]);
                    if (t > best) { best = t; ipiv = i; }
                } else {
                    Ui.push_back(pinv[i]);
                    Ux.push_back(work_[i]);
                }
            }
            if (ipiv >= 0) {
                const int forced = prow_[k];
                if (forced >= 0 && pinv[forced] < 0 && std::fabs(work_[forced]) >= kThreshold * best) {
                    ipiv = forced;                     // triangular part: no fill
                } else {                               // bump: sparsest acceptable row
                    const double cut = kThreshold * best;
                    int cnt = std::numeric_limits<int>::max();
                    for (int p = top; p < m; ++p) {
                        const int i = xi_[p];
                        if (pinv[i] >= 0) continue;
                        const double t = std::fabs(work_[i]);
                        if (t < cut) continue;
                        if (rcount_[i] < cnt || (rcount_[i] == cnt && t > std::fabs(work_[ipiv]))) {
                            cnt = rcount_[i];
                            ipiv = i;
                        }
                    }
                }
                best = std::fabs(work_[ipiv]);
            }
            if (ipiv < 0 || best <= rel_tol * colmax) {   // dependent column: record it and move on
                deficient_.push_back(q[k]);
                Ui.resize(Up[k]);
                Ux.resize(Up[k]);
                for (int p = top; p < m; ++p) work_[xi_[p]] = 0.0;
                continue;
            }
            const double pivot = work_[ipiv];
            Ui.push_back(k);
            Ux.push_back(pivot);
            pinv[ipiv] = k;
            Li.push_back(ipiv);
            Lx.push_back(1.0);
            for (int p = top; p < m; ++p) {
                const int i = xi_[p];
                if (pinv[i] < 0) {
                    Li.push_back(i);
                    Lx.push_back(work_[i] / pivot);
                }
                work_[i] = 0.0;
            }
        }
        Lp[m] = static_cast<int>(Li.size());
        Up[m] = static_cast<int>(Ui.size());
        if (!deficient_.empty()) {
            for (int i = 0; i < m; ++i)
                if (pinv[i] < 0) unpivoted_.push_back(i);
            return false;
        }
        for (int& i : Li) i = pinv[i];  // rows -> pivot steps
        return true;
    }

    // After a failed factor(): basis positions whose columns were dependent, and
    // rows left without a pivot (the same number of each).
    const std::vector<int>& deficient_positions() const { return deficient_; }
    const std::vector<int>& unpivoted_rows() const { return unpivoted_; }

    // Solve B x = a. In: x indexed by row. Out: x indexed by basis position.
    void ftran(std::vector<double>& x) {
        for (int i = 0; i < m; ++i) work_[pinv[i]] = x[i];
        for (int k = 0; k < m; ++k) {                       // L solve (unit diagonal)
            const double xk = work_[k];
            if (xk == 0.0) continue;
            for (int p = Lp[k] + 1; p < Lp[k + 1]; ++p) work_[Li[p]] -= Lx[p] * xk;
        }
        for (int k = m - 1; k >= 0; --k) {                  // U solve (diagonal last)
            const int last = Up[k + 1] - 1;
            work_[k] /= Ux[last];
            const double xk = work_[k];
            if (xk == 0.0) continue;
            for (int p = Up[k]; p < last; ++p) work_[Ui[p]] -= Ux[p] * xk;
        }
        for (int k = 0; k < m; ++k) x[q[k]] = work_[k];
        for (size_t e = 0; e < eta_r.size(); ++e) {         // etas, oldest first
            const int r = eta_r[e];
            const double xr = x[r];
            if (xr == 0.0) continue;
            for (int p = eta_p[e]; p < eta_p[e + 1]; ++p) {
                const int i = eta_i[p];
                if (i == r) x[r] = eta_x[p] * xr;
                else x[i] += eta_x[p] * xr;
            }
        }
    }

    // Solve B^T y = c. In: y indexed by basis position. Out: y indexed by row.
    void btran(std::vector<double>& y) {
        for (size_t e = eta_r.size(); e-- > 0;) {          // etas, newest first
            double s = 0.0;
            for (int p = eta_p[e]; p < eta_p[e + 1]; ++p) s += eta_x[p] * y[eta_i[p]];
            y[eta_r[e]] = s;
        }
        for (int k = 0; k < m; ++k) work_[k] = y[q[k]];
        for (int k = 0; k < m; ++k) {                       // U^T solve
            const int last = Up[k + 1] - 1;
            double s = work_[k];
            for (int p = Up[k]; p < last; ++p) s -= Ux[p] * work_[Ui[p]];
            work_[k] = s / Ux[last];
        }
        for (int k = m - 1; k >= 0; --k) {                  // L^T solve
            double s = work_[k];
            for (int p = Lp[k] + 1; p < Lp[k + 1]; ++p) s -= Lx[p] * work_[Li[p]];
            work_[k] = s;
        }
        for (int i = 0; i < m; ++i) y[i] = work_[pinv[i]];
    }

    // Record the eta matrix for replacing basis position r; d = FTRAN of the entering column.
    void add_eta(int r, const std::vector<double>& d, double drop = 1e-14) {
        const double dr = d[r];
        for (int i = 0; i < m; ++i) {
            if (i == r) {
                eta_i.push_back(r);
                eta_x.push_back(1.0 / dr);
            } else if (std::fabs(d[i]) > drop) {
                eta_i.push_back(i);
                eta_x.push_back(-d[i] / dr);
            }
        }
        eta_r.push_back(r);
        eta_p.push_back(static_cast<int>(eta_i.size()));
    }

    void clear_etas() {
        eta_r.clear();
        eta_i.clear();
        eta_x.clear();
        eta_p.assign(1, 0);
    }

    int n_etas() const { return static_cast<int>(eta_r.size()); }
    size_t nnz_lu() const { return Lx.size() + Ux.size(); }

private:
    int m = 0;
    std::vector<int> Lp, Li, Up, Ui, pinv, q;
    std::vector<double> Lx, Ux;
    std::vector<int> eta_r, eta_p, eta_i;
    std::vector<double> eta_x;
    std::vector<int> xi_, stack_, pstack_, mark_;
    std::vector<int> deficient_, unpivoted_;
    int stamp_ = 0;
    std::vector<double> work_;
    std::vector<int> prow_;     // fixed pivot row for factorisation step k (-1: choose numerically)
    std::vector<int> rcount_;   // nonzeros per row within the bump (pivot tie-break)
    static constexpr double kThreshold = 0.1;

    // Symbolic preprocessing: fills q (column order) and prow_ (fixed pivot rows).
    template <class ColFn>
    void order_columns(ColFn col) {
        // Pattern of B by columns and by rows.
        std::vector<int> cp(m + 1, 0), rp(m + 1, 0);
        for (int k = 0; k < m; ++k) {
            const SparseCol a = col(k);
            cp[k + 1] = cp[k] + a.nnz;
            for (int p = 0; p < a.nnz; ++p) rp[a.idx[p] + 1]++;
        }
        for (int i = 0; i < m; ++i) rp[i + 1] += rp[i];
        std::vector<int> ci(cp[m]), rj(rp[m]), next(rp.begin(), rp.end() - 1);
        for (int k = 0; k < m; ++k) {
            const SparseCol a = col(k);
            for (int p = 0; p < a.nnz; ++p) {
                ci[cp[k] + p] = a.idx[p];
                rj[next[a.idx[p]]++] = k;
            }
        }
        std::vector<int> ccount(m), rcnt(m);
        for (int k = 0; k < m; ++k) ccount[k] = cp[k + 1] - cp[k];
        std::vector<char> col_done(m, 0), row_done(m, 0);
        std::vector<int> front, front_row, back, back_row;

        // Column singletons: pivot on their only active row; removing that row
        // shortens the other columns through it.
        std::vector<int> stack;
        for (int k = 0; k < m; ++k)
            if (ccount[k] == 1) stack.push_back(k);
        while (!stack.empty()) {
            const int k = stack.back();
            stack.pop_back();
            if (col_done[k] || ccount[k] != 1) continue;
            int row = -1;
            for (int p = cp[k]; p < cp[k + 1]; ++p)
                if (!row_done[ci[p]]) { row = ci[p]; break; }
            if (row < 0) continue;
            col_done[k] = 1; row_done[row] = 1;
            front.push_back(k); front_row.push_back(row);
            for (int p = rp[row]; p < rp[row + 1]; ++p) {
                const int j = rj[p];
                if (col_done[j]) continue;
                if (--ccount[j] == 1) stack.push_back(j);
            }
        }
        // Row singletons among what is left: pivot their only active column
        // there; removing that column shortens the other rows it touches.
        for (int i = 0; i < m; ++i) {
            if (row_done[i]) continue;
            rcnt[i] = 0;
            for (int p = rp[i]; p < rp[i + 1]; ++p)
                if (!col_done[rj[p]]) rcnt[i]++;
            if (rcnt[i] == 1) stack.push_back(i);
        }
        while (!stack.empty()) {
            const int i = stack.back();
            stack.pop_back();
            if (row_done[i] || rcnt[i] != 1) continue;
            int k = -1;
            for (int p = rp[i]; p < rp[i + 1]; ++p)
                if (!col_done[rj[p]]) { k = rj[p]; break; }
            if (k < 0) continue;
            col_done[k] = 1; row_done[i] = 1;
            back.push_back(k); back_row.push_back(i);
            for (int p = cp[k]; p < cp[k + 1]; ++p) {
                const int r = ci[p];
                if (row_done[r]) continue;
                if (--rcnt[r] == 1) stack.push_back(r);
            }
        }
        // The bump: remaining columns, by their count of entries in remaining rows.
        std::vector<int> bump;
        rcount_.assign(m, 0);
        for (int k = 0; k < m; ++k) {
            if (col_done[k]) continue;
            int c = 0;
            for (int p = cp[k]; p < cp[k + 1]; ++p)
                if (!row_done[ci[p]]) { c++; rcount_[ci[p]]++; }
            ccount[k] = c;
            bump.push_back(k);
        }
        std::stable_sort(bump.begin(), bump.end(), [&](int a, int b) { return ccount[a] < ccount[b]; });

        q.clear(); prow_.clear();
        q.insert(q.end(), front.begin(), front.end());
        prow_.insert(prow_.end(), front_row.begin(), front_row.end());
        q.insert(q.end(), back.begin(), back.end());
        prow_.insert(prow_.end(), back_row.begin(), back_row.end());
        q.insert(q.end(), bump.begin(), bump.end());
        prow_.resize(m, -1);
    }

    // Nodes reachable from the pattern of b in the graph of L (during
    // factorisation: L's row indices are original rows, pinv maps row -> L
    // column). Writes them to xi_[top..m-1] in topological order.
    int reach(const SparseCol& b) {
        ++stamp_;
        int top = m;
        for (int p = 0; p < b.nnz; ++p) {
            if (mark_[b.idx[p]] != stamp_) top = dfs(b.idx[p], top);
        }
        return top;
    }

    int dfs(int start, int top) {
        int head = 0;
        stack_[0] = start;
        while (head >= 0) {
            const int j = stack_[head];
            const int J = pinv[j];
            if (mark_[j] != stamp_) {
                mark_[j] = stamp_;
                pstack_[head] = (J < 0) ? 0 : Lp[J] + 1;
            }
            bool done = true;
            const int end = (J < 0) ? 0 : Lp[J + 1];
            for (int p = pstack_[head]; p < end; ++p) {
                const int i = Li[p];
                if (mark_[i] == stamp_) continue;
                pstack_[head] = p + 1;
                stack_[++head] = i;
                done = false;
                break;
            }
            if (done) {
                --head;
                xi_[--top] = j;
            }
        }
        return top;
    }

    // work_ = L \ b over the reach of b (L is the partial factor so far).
    int spsolve(const SparseCol& b) {
        const int top = reach(b);
        for (int p = top; p < m; ++p) work_[xi_[p]] = 0.0;
        for (int p = 0; p < b.nnz; ++p) work_[b.idx[p]] = b.val[p];
        for (int px = top; px < m; ++px) {
            const int j = xi_[px];
            const int J = pinv[j];
            if (J < 0) continue;
            const double xj = work_[j];
            for (int p = Lp[J] + 1; p < Lp[J + 1]; ++p) work_[Li[p]] -= Lx[p] * xj;
        }
        return top;
    }
};

}  // namespace lpcore
