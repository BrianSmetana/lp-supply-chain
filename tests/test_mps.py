"""MPS reader/writer and the command-line solver.

The parser is checked independently: HiGHS reads the same files with its own
MPS reader (through highspy), and the answers must match.
"""

import warnings

import numpy as np
import pytest

from lpcore import LinearProgram, MPSError, Status, instances, read_mps, solve, write_mps
from lpcore.__main__ import main as cli
from lpcore.cpp import AVAILABLE as CPP

highspy = pytest.importorskip("highspy")
METHODS = ["highs", "simplex", "ipm"] + (["cpp"] if CPP else [])

# Fixed-format example from the MPS documentation. By hand: z = 7 + y, so the
# objective is x + 5y + 21, minimised at x = 0, y = -1 (z = 6), giving 16.
TESTPROB = """\
NAME          TESTPROB
ROWS
 N  COST
 L  LIM1
 G  LIM2
 E  MYEQN
COLUMNS
    XONE      COST         1   LIM1         1
    XONE      LIM2         1
    YTWO      COST         2   LIM1         1
    YTWO      MYEQN       -1
    ZTHREE    COST         3   LIM2         1
    ZTHREE    MYEQN        1
RHS
    RHS1      LIM1         4   LIM2         1
    RHS1      MYEQN        7
BOUNDS
 UP BND1      XONE         4
 LO BND1      YTWO        -1
 UP BND1      YTWO         1
ENDATA
"""

# Free format, exercising every supported feature: OBJSENSE, an objective
# constant, a second N row, all four RANGES cases, the bound types
# MI/UP/FX/FR/BV, integer markers, a Fortran D exponent and comments.
FEATURES = """\
* a comment line
NAME FEATURES
OBJSENSE
    MAX
ROWS
 N  PROFIT
 N  FREEROW
 L  CAP
 G  DEMAND
 E  BAL
 E  BALNEG
 L  RANGED_L
 G  RANGED_G
COLUMNS
 X1 PROFIT 3 CAP 1
 X1 DEMAND 1 BAL 1
 X1 FREEROW 99
 X2 PROFIT 2 CAP 1
 X2 BALNEG 1 RANGED_L 1
 X3 PROFIT -1 DEMAND 1
 X3 RANGED_G 1 BAL -1
 MARKER 'MARKER' 'INTORG'
 X4 PROFIT 1.5D0 CAP 2
 X4 BALNEG -1
 MARKER 'MARKER' 'INTEND'
 X5 PROFIT -0.5 RANGED_L 1
 X5 RANGED_G 1
 X6 PROFIT 0.1 CAP 1
RHS
 RHS PROFIT -10
 RHS CAP 20 DEMAND 2
 RHS BAL 1 BALNEG 0.5
 RHS RANGED_L 8 RANGED_G 1
RANGES
 RNG BAL 4 BALNEG -3
 RNG RANGED_L 5 RANGED_G -2
BOUNDS
 UP BND X1 8
 MI BND X3
 UP BND X3 6
 FX BND X5 1.5
 FR BND X2
 UP BND X4 5
 BV BND X6
ENDATA
"""


def write(tmp_path, text, name="model.mps"):
    path = tmp_path / name
    path.write_text(text)
    return path


def highs_native(path, relax=True):
    """Objective, column values and row duals from HiGHS reading the file itself."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    if relax:
        h.setOptionValue("solve_relaxation", True)
    h.readModel(str(path))
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    sol = h.getSolution()
    return h.getInfo().objective_function_value, np.array(sol.col_value), np.array(sol.row_dual)


def solve_file(path, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = read_mps(path)
        lp = model.to_linear_program()
    res = solve(lp, method)
    assert res.status is Status.OPTIMAL, res.message
    return model, res


# ------------------------------------------------------------------- reading

def test_testprob_structure(tmp_path):
    m = read_mps(write(tmp_path, TESTPROB))
    assert m.name == "TESTPROB" and m.objective_name == "COST" and not m.maximize
    assert m.row_names == ["LIM1", "LIM2", "MYEQN"] and m.row_types == ["L", "G", "E"]
    assert m.col_names == ["XONE", "YTWO", "ZTHREE"]
    assert m.A.toarray().tolist() == [[1, 1, 0], [1, 0, 1], [0, -1, 1]]
    assert m.c.tolist() == [1, 2, 3] and m.rhs.tolist() == [4, 1, 7]
    assert m.lb.tolist() == [0, -1, 0] and m.ub.tolist() == [4, 1, np.inf]


@pytest.mark.parametrize("method", METHODS)
def test_testprob_solution(tmp_path, method):
    path = write(tmp_path, TESTPROB)
    model, res = solve_file(path, method)
    ref_obj, ref_x, _ = highs_native(path)
    assert model.objective(res.x) == pytest.approx(16.0, abs=1e-8)
    assert model.objective(res.x) == pytest.approx(ref_obj, abs=1e-8)
    assert res.x == pytest.approx(ref_x, abs=1e-6)


def test_row_duals_match_highs(tmp_path):
    path = write(tmp_path, TESTPROB)
    model, res = solve_file(path, "highs")
    _, _, ref_duals = highs_native(path)
    assert model.row_duals(res) == pytest.approx(ref_duals, abs=1e-8)


def test_features_parse(tmp_path):
    with pytest.warns(UserWarning, match="relaxation"):
        m = read_mps(write(tmp_path, FEATURES))
        m.to_linear_program()
    assert m.maximize and m.obj_offset == 10.0
    assert m.col_names == ["X1", "X2", "X3", "X4", "X5", "X6"]
    assert m.integer.tolist() == [False, False, False, True, False, True]
    assert m.c[3] == 1.5                                    # 1.5D0
    lo, hi = m.row_bounds()
    by_name = dict(zip(m.row_names, zip(lo, hi)))
    assert by_name["CAP"] == (-np.inf, 20)
    assert by_name["DEMAND"] == (2, np.inf)
    assert by_name["BAL"] == (1, 5)                        # E, R > 0
    assert by_name["BALNEG"] == (-2.5, 0.5)                # E, R < 0
    assert by_name["RANGED_L"] == (3, 8)                   # L: [rhs - |R|, rhs]
    assert by_name["RANGED_G"] == (1, 3)                   # G: [rhs, rhs + |R|]
    assert m.lb.tolist() == [0, -np.inf, -np.inf, 0, 1.5, 0]
    assert m.ub.tolist() == [8, np.inf, 6, 5, 1.5, 1]
    assert "FREEROW" not in m.row_names


@pytest.mark.parametrize("method", METHODS)
def test_features_solution_matches_highs(tmp_path, method):
    path = write(tmp_path, FEATURES)
    model, res = solve_file(path, method)
    ref_obj, ref_x, _ = highs_native(path)
    assert model.objective(res.x) == pytest.approx(ref_obj, rel=1e-9, abs=1e-8)
    assert res.x == pytest.approx(ref_x, abs=1e-6)


def test_gzip_and_solution_table(tmp_path):
    import gzip
    path = tmp_path / "testprob.mps.gz"
    with gzip.open(path, "wt") as f:
        f.write(TESTPROB)
    model, res = solve_file(path, "highs")
    cols, rows = model.solution_table(res)
    assert cols.loc["YTWO", "value"] == pytest.approx(-1)
    assert rows.loc["MYEQN", "activity"] == pytest.approx(7)
    assert list(rows.columns) == ["type", "activity", "lower", "upper", "dual"]


def _fixed(f1="", f2="", f3="", f4="", f5="", f6=""):
    """A fixed-format MPS data line: fields at columns 2-3, 5-12, 15-22, 25-36, 40-47, 50-61."""
    return (" " + f1.ljust(2) + " " + f2.ljust(8) + "  " + f3.ljust(8) + "  " + f4.ljust(12)
            + "   " + f5.ljust(8) + "  " + f6).rstrip()


def test_fixed_format_names_with_spaces(tmp_path):
    """Like Netlib's FORPLAN: names containing spaces, readable only by column position."""
    lines = ["NAME          SPACED", "ROWS", _fixed("N", "COST"), _fixed("L", "LIM 1"), _fixed("G", "LIM 2"),
             _fixed("E", "MY EQN"), "COLUMNS",
             _fixed("", "X ONE", "COST", "1", "LIM 1", "1"), _fixed("", "X ONE", "LIM 2", "1"),
             _fixed("", "Y TWO", "COST", "2", "LIM 1", "1"), _fixed("", "Y TWO", "MY EQN", "-1"),
             _fixed("", "Z THREE", "COST", "3", "LIM 2", "1"), _fixed("", "Z THREE", "MY EQN", "1"),
             "RHS", _fixed("", "RHS 1", "LIM 1", "4", "LIM 2", "1"), _fixed("", "RHS 1", "MY EQN", "7"),
             "BOUNDS", _fixed("UP", "BND 1", "X ONE", "4"), _fixed("LO", "BND 1", "Y TWO", "-1"),
             _fixed("UP", "BND 1", "Y TWO", "1"), "ENDATA"]
    model, res = solve_file(write(tmp_path, "\n".join(lines) + "\n"), "highs")
    assert model.row_names == ["LIM 1", "LIM 2", "MY EQN"]
    assert model.col_names == ["X ONE", "Y TWO", "Z THREE"]
    assert model.lb.tolist() == [0, -1, 0] and model.ub.tolist() == [4, 1, np.inf]
    assert model.objective(res.x) == pytest.approx(16.0, abs=1e-8)    # same LP as TESTPROB


def test_negative_upper_bound_convention(tmp_path):
    text = TESTPROB.replace(" UP BND1      XONE         4", " UP BND1      XONE        -2")
    with pytest.warns(UserWarning, match="negative UP"):
        m = read_mps(write(tmp_path, text))
    assert m.lb[0] == -np.inf and m.ub[0] == -2


@pytest.mark.parametrize("bad,message", [
    (TESTPROB.replace("XONE      LIM2", "XONE      NOPE"), "unknown row 'NOPE'"),
    (TESTPROB.replace(" UP BND1      XONE", " XX BND1      XONE"), "unknown bound type"),
    (TESTPROB.replace(" UP BND1      XONE", " SC BND1      XONE"), "semi-continuous"),
    (TESTPROB.replace(" N  COST\n", ""), "unknown row 'COST'"),
    (TESTPROB.replace("RHS1      MYEQN        7", "RHS1      MYEQN        seven"), "expected a number"),
    (TESTPROB.replace("ROWS", "ROWZ"), "unknown section"),
])
def test_errors_name_the_line(tmp_path, bad, message):
    with pytest.raises(MPSError, match=message):
        read_mps(write(tmp_path, bad))


# ------------------------------------------------------------------- writing

@pytest.mark.parametrize("seed", range(6))
def test_round_trip_random(tmp_path, seed):
    lp = instances.random_lp(15, 10, 4, seed=seed, maximize=bool(seed % 2))
    path = write_mps(lp, tmp_path / "rt.mps")
    model, res = solve_file(path, "highs")
    ref = solve(lp, "highs")
    assert model.objective(res.x) == pytest.approx(ref.objective, rel=1e-10)
    native_obj, _, _ = highs_native(path)
    assert native_obj == pytest.approx(ref.objective, rel=1e-10)


def test_round_trip_planning_lp_gz(tmp_path):
    from supplychain import STORES, build_planning_data
    from supplychain.model import build_lp
    rng = np.random.default_rng(0)
    demand = np.array([20000.0, 3000.0, 7000.0])[None, :, None] * rng.uniform(0.6, 1.4, (10, 3, 4))
    lp, _, _ = build_lp(build_planning_data(demand, list(STORES)))
    path = write_mps(lp, tmp_path / "plan.mps.gz")
    model, res = solve_file(path, "cpp" if CPP else "highs")
    assert model.n_cols == lp.n_vars and model.n_rows == lp.n_ub + lp.n_eq
    assert model.objective(res.x) == pytest.approx(solve(lp, "highs").objective, rel=1e-9)


def test_write_free_and_fixed_bounds(tmp_path):
    lp = LinearProgram(c=[1, -1, 2], A_eq=[[1, 1, 1]], b_eq=[1],
                       bounds=[(None, None), (2.5, 2.5), (-3, None)])
    m = read_mps(write_mps(lp, tmp_path / "b.mps"))
    assert m.lb.tolist() == [-np.inf, 2.5, -3] and m.ub.tolist() == [np.inf, 2.5, np.inf]


# ---------------------------------------------------------------------- CLI

def test_cli_solves_and_writes_csv(tmp_path, capsys):
    path = write(tmp_path, TESTPROB)
    out = tmp_path / "sol.csv"
    assert cli([str(path), "--method", "highs", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "status     : optimal" in printed and "objective  : 16" in printed
    assert out.exists() and (tmp_path / "sol.rows.csv").exists()


def test_cli_reports_infeasible_and_bad_files(tmp_path, capsys):
    infeasible = TESTPROB.replace("RHS1      LIM1         4   LIM2         1",
                                  "RHS1      LIM1        -9   LIM2         1")
    assert cli([str(write(tmp_path, infeasible)), "--method", "highs"]) == 1
    assert cli([str(write(tmp_path, "garbage\n", "bad.mps"))]) == 2
    assert cli([str(tmp_path / "missing.mps")]) == 2
    assert "error:" in capsys.readouterr().err
