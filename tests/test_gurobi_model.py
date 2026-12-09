import pytest

pytest.importorskip("gurobipy")

from optimization.gurobi_model import optimize  # noqa: E402


def test_linear():
    r = optimize(
        "maximize 5*v1 + 4*v2 + 3*v3",
        {"a": "2*v1 + 3*v2 + v3 <= 5", "b": "4*v1 + v2 + 2*v3 <= 11",
         "c": "3*v1 + 4*v2 + 2*v3 >= 2"},
    )
    assert r["status"] == "optimal"
    assert r["objective"] == pytest.approx(15.0)


def test_range_integer_and_bounds():
    r = optimize("minimize x + y", ["3 <= x + 2*y <= 7.5"], integer=["y"], bounds={"x": (0, 1)})
    assert r["objective"] == pytest.approx(2.0)
    assert r["solution"]["y"] == pytest.approx(1.0)


def test_quadratic():
    r = optimize("minimize (x - 2)**2 + (y - 1)**2", ["x + y <= 2"])
    assert r["objective"] == pytest.approx(0.5, abs=1e-5)


def test_infeasible():
    r = optimize("maximize x", {"a": "x <= 1", "b": "x >= 2"})
    assert r["status"] == "infeasible"
    assert set(r["conflicting_constraints"]) == {"a", "b"}


def test_rejects_code():
    with pytest.raises(ValueError):
        optimize("maximize __import__('os')", ["x <= 1"])
