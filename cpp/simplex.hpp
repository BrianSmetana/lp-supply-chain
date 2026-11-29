// Two-phase revised simplex for  min c'x  s.t.  Ax = b, x >= 0,  A sparse (CSC).
//
// Same algorithm and pivoting rules as the Python reference
// (src/lpcore/simplex.py) so the two can be checked against each other:
// crash basis of positive singleton columns, artificials only where needed,
// Dantzig pricing with a switch to Bland's rule after a run of degenerate
// pivots, and ties in the ratio test broken by the largest pivot element.
// The basis inverse is replaced by a sparse LU factorisation with eta updates
// (sparse_lu.hpp), refactorised every `refactor_every` pivots.
#pragma once

#include <string>
#include <vector>

namespace lpcore {

enum class Status : int { Optimal = 0, Infeasible = 1, Unbounded = 2, IterationLimit = 3, NumericalError = 4 };

// Dantzig: most negative reduced cost, recomputed from fresh duals every
//          iteration (identical pivots to the Python reference).
// Bland:   first improving column (anti-cycling).
// Devex:   max d_j^2 / w_j with Devex reference weights (Forrest & Goldfarb,
//          1992). Reduced costs are updated from the pivot row instead of
//          recomputed, so the weights come at little extra cost.
enum class Pricing : int { Dantzig = 0, Bland = 1, Devex = 2 };

// How Devex forms the pivot row alpha_r = rho' A, with rho = e_r' B^-1:
// Column: one dot product rho'a_j per nonbasic column (cost ~ nnz(A)).
// Row:    accumulate rho_i * A(i, :) over the nonzeros of rho from a CSR copy
//         of A (cost ~ nnz of the rows rho touches).
// Auto:   whichever touches fewer entries this iteration: row-wise costs the
//         lengths of the rows where rho is nonzero, column-wise nnz(A) plus
//         one visit per column.
enum class PriceMode : int { Auto = 0, Column = 1, Row = 2 };

// Primal: two-phase primal simplex.
// Dual:   dual simplex with dual steepest-edge pricing, cost perturbation and
//         cost shifting, then a primal clean-up pass on the true costs.
enum class Algorithm : int { Primal = 0, Dual = 1 };

struct SimplexOptions {
    Pricing pricing = Pricing::Dantzig;   // all modes fall back to Bland after `bland_after` degenerate pivots
    PriceMode price_mode = PriceMode::Auto;
    Algorithm algorithm = Algorithm::Primal;
    double tol = 1e-9;           // pricing / pivot tolerance
    double feas_tol = 1e-7;      // phase-1 infeasibility tolerance (relative to max |b|)
    long long max_iter = -1;     // -1: max(10000, 50 (m + n))
    int refactor_every = 50;
    int bland_after = 50;
    long long trace_from = -1;     // debug: record pivots from this iteration on (-1: off)
    int trace_count = 0;           // debug: how many pivots to record
};

struct SimplexResult {
    Status status = Status::NumericalError;
    std::vector<double> x, y, s, ray;
    std::vector<int> basis;
    long long iterations = 0;
    int refactorizations = 0;
    long long basis_repairs = 0;                         // dependent columns swapped for unit columns
    int restarts = 0;                                    // restarts from the crash basis after losing feasibility
    int perturbations = 0;                               // times the basic values were perturbed
    long long pivot_mismatches = 0;                      // pivots rejected by the row/column consistency check
    int pricing_fallbacks = 0;                           // switches from Devex to Dantzig after repeated mismatches
    long long dual_iterations = 0;                       // pivots made by the dual simplex (included in iterations)
    long long cost_shifts = 0;                           // costs shifted to keep the dual simplex dual feasible
    bool dual_fallback = false;                          // the dual simplex gave up and the primal started over
    long long price_rowwise = 0, price_columnwise = 0;   // how each pivot row was formed
    double rho_density_sum = 0;                          // sum of nnz(rho) / m over pivot rows
    double time_factor = 0, time_solve = 0, time_pricing = 0, time_total = 0;
    std::string message;
    // debug trace, 8 values per recorded pivot: iteration, phase (1/2), entering,
    // leaving, step theta, pivot element, leaving value x_B[r], Bland active (0/1)
    std::vector<double> trace;
};

SimplexResult solve_simplex(int m, int n,
                            const std::vector<int>& Ap, const std::vector<int>& Ai, const std::vector<double>& Ax,
                            const std::vector<double>& b, const std::vector<double>& c,
                            const SimplexOptions& opt);

}  // namespace lpcore
