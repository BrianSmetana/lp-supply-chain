// Python bindings for the sparse C++ simplex (module lpcore._cpp).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>

#include "simplex.hpp"
#include "sparse_lu.hpp"

namespace py = pybind11;
using lpcore::SimplexOptions;
using lpcore::SimplexResult;

namespace {

template <class T>
std::vector<T> to_vec(const py::array_t<T, py::array::c_style | py::array::forcecast>& a) {
    return std::vector<T>(a.data(), a.data() + a.size());
}

template <class T>
py::array_t<T> to_array(const std::vector<T>& v) {
    return py::array_t<T>(static_cast<py::ssize_t>(v.size()), v.data());
}

py::dict simplex(int m, int n,
                 py::array_t<int, py::array::c_style | py::array::forcecast> Ap,
                 py::array_t<int, py::array::c_style | py::array::forcecast> Ai,
                 py::array_t<double, py::array::c_style | py::array::forcecast> Ax,
                 py::array_t<double, py::array::c_style | py::array::forcecast> b,
                 py::array_t<double, py::array::c_style | py::array::forcecast> c,
                 const std::string& pricing, const std::string& price, double tol, double feas_tol,
                 long long max_iter, int refactor_every, int bland_after, long long trace_from, int trace_count,
                 const std::string& algorithm) {
    SimplexOptions opt;
    if (algorithm == "primal") opt.algorithm = lpcore::Algorithm::Primal;
    else if (algorithm == "dual") opt.algorithm = lpcore::Algorithm::Dual;
    else throw std::invalid_argument("algorithm must be 'primal' or 'dual'");
    if (price == "auto") opt.price_mode = lpcore::PriceMode::Auto;
    else if (price == "column") opt.price_mode = lpcore::PriceMode::Column;
    else if (price == "row") opt.price_mode = lpcore::PriceMode::Row;
    else throw std::invalid_argument("price must be 'auto', 'column' or 'row'");
    if (pricing == "dantzig") opt.pricing = lpcore::Pricing::Dantzig;
    else if (pricing == "bland") opt.pricing = lpcore::Pricing::Bland;
    else if (pricing == "devex") opt.pricing = lpcore::Pricing::Devex;
    else throw std::invalid_argument("pricing must be 'dantzig', 'bland' or 'devex'");
    opt.tol = tol;
    opt.feas_tol = feas_tol;
    opt.max_iter = max_iter;
    opt.refactor_every = refactor_every;
    opt.bland_after = bland_after;
    opt.trace_from = trace_from;
    opt.trace_count = trace_count;
    auto vAp = to_vec(Ap), vAi = to_vec(Ai);
    auto vAx = to_vec(Ax), vb = to_vec(b), vc = to_vec(c);
    SimplexResult r;
    {
        py::gil_scoped_release release;  // pure C++ from here on
        r = lpcore::solve_simplex(m, n, vAp, vAi, vAx, vb, vc, opt);
    }
    py::dict out;
    out["status"] = static_cast<int>(r.status);
    out["x"] = to_array(r.x);
    out["y"] = to_array(r.y);
    out["s"] = to_array(r.s);
    out["ray"] = to_array(r.ray);
    out["basis"] = to_array(r.basis);
    out["iterations"] = r.iterations;
    out["refactorizations"] = r.refactorizations;
    out["basis_repairs"] = r.basis_repairs;
    out["restarts"] = r.restarts;
    out["perturbations"] = r.perturbations;
    out["pivot_mismatches"] = r.pivot_mismatches;
    out["pricing_fallbacks"] = r.pricing_fallbacks;
    out["dual_iterations"] = r.dual_iterations;
    out["cost_shifts"] = r.cost_shifts;
    out["dual_fallback"] = r.dual_fallback;
    out["price_rowwise"] = r.price_rowwise;
    out["price_columnwise"] = r.price_columnwise;
    const long long prices = r.price_rowwise + r.price_columnwise;
    out["avg_rho_density"] = prices ? r.rho_density_sum / static_cast<double>(prices) : 0.0;
    out["time_factor"] = r.time_factor;
    out["time_solve"] = r.time_solve;
    out["time_pricing"] = r.time_pricing;
    out["time_total"] = r.time_total;
    out["message"] = r.message;
    out["trace"] = to_array(r.trace);
    return out;
}

// Factor a square sparse matrix and solve B x = rhs and B^T y = rhs (for testing the LU).
py::tuple lu_solve(int m,
                   py::array_t<int, py::array::c_style | py::array::forcecast> Ap,
                   py::array_t<int, py::array::c_style | py::array::forcecast> Ai,
                   py::array_t<double, py::array::c_style | py::array::forcecast> Ax,
                   py::array_t<double, py::array::c_style | py::array::forcecast> rhs) {
    auto vAp = to_vec(Ap), vAi = to_vec(Ai);
    auto vAx = to_vec(Ax), x = to_vec(rhs);
    lpcore::SparseLU lu;
    const bool ok = lu.factor(m, [&](int k) {
        return lpcore::SparseCol{vAi.data() + vAp[k], vAx.data() + vAp[k], vAp[k + 1] - vAp[k]};
    });
    if (!ok) throw std::runtime_error("matrix is singular");
    std::vector<double> y = x;
    lu.ftran(x);
    lu.btran(y);
    return py::make_tuple(to_array(x), to_array(y), static_cast<py::ssize_t>(lu.nnz_lu()));
}

}  // namespace

PYBIND11_MODULE(_cpp, mod) {
    mod.doc() = "Sparse revised simplex and LU factorisation in C++";
    mod.def("simplex", &simplex, py::arg("m"), py::arg("n"), py::arg("Ap"), py::arg("Ai"), py::arg("Ax"),
            py::arg("b"), py::arg("c"), py::arg("pricing") = "devex", py::arg("price") = "auto",
            py::arg("tol") = 1e-9,
            py::arg("feas_tol") = 1e-7, py::arg("max_iter") = -1, py::arg("refactor_every") = 50,
            py::arg("bland_after") = 50, py::arg("trace_from") = -1, py::arg("trace_count") = 0,
            py::arg("algorithm") = "primal");
    mod.def("lu_solve", &lu_solve, py::arg("m"), py::arg("Ap"), py::arg("Ai"), py::arg("Ax"), py::arg("rhs"));
}
