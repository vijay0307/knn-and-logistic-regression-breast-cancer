"""Generic Gurobi model: maximize (or minimize) metric x subject to constraints a, b, c.

Each decision variable v_i contributes x_coef[i] to the metric and consumes
a_coef[i], b_coef[i], c_coef[i] of resources A, B, C:

    max   x = sum_i x_coef[i] * v_i
    s.t.  a:  sum_i a_coef[i] * v_i <= a_limit
          b:  sum_i b_coef[i] * v_i <= b_limit
          c:  sum_i c_coef[i] * v_i >= c_min
          lb_i <= v_i <= ub_i

Replace the values in DEFAULT_CONFIG with your own data.
"""

from __future__ import annotations

import gurobipy as gp
from gurobipy import GRB

DEFAULT_CONFIG = {
    "items": ["v1", "v2", "v3"],
    "x_coef": {"v1": 5.0, "v2": 4.0, "v3": 3.0},  # metric x contribution
    "a_coef": {"v1": 2.0, "v2": 3.0, "v3": 1.0},
    "a_limit": 5.0,
    "b_coef": {"v1": 4.0, "v2": 1.0, "v3": 2.0},
    "b_limit": 11.0,
    "c_coef": {"v1": 3.0, "v2": 4.0, "v3": 2.0},
    "c_min": 2.0,
    "lb": 0.0,
    "ub": GRB.INFINITY,
    "vtype": GRB.CONTINUOUS,  # GRB.INTEGER or GRB.BINARY for discrete decisions
    "sense": GRB.MAXIMIZE,  # GRB.MINIMIZE to minimize x
}


def build_model(cfg: dict = DEFAULT_CONFIG) -> tuple[gp.Model, gp.tupledict]:
    items = cfg["items"]
    m = gp.Model("metric_x")

    v = m.addVars(items, lb=cfg["lb"], ub=cfg["ub"], vtype=cfg["vtype"], name="v")

    m.setObjective(gp.quicksum(cfg["x_coef"][i] * v[i] for i in items), cfg["sense"])

    m.addConstr(gp.quicksum(cfg["a_coef"][i] * v[i] for i in items) <= cfg["a_limit"], name="a")
    m.addConstr(gp.quicksum(cfg["b_coef"][i] * v[i] for i in items) <= cfg["b_limit"], name="b")
    m.addConstr(gp.quicksum(cfg["c_coef"][i] * v[i] for i in items) >= cfg["c_min"], name="c")

    return m, v


def solve(cfg: dict = DEFAULT_CONFIG, verbose: bool = False) -> dict:
    m, v = build_model(cfg)
    m.Params.OutputFlag = int(verbose)
    m.optimize()

    if m.Status != GRB.OPTIMAL:
        if m.Status == GRB.INFEASIBLE:
            m.computeIIS()
            conflicting = [c.ConstrName for c in m.getConstrs() if c.IISConstr]
            return {"status": "infeasible", "conflicting_constraints": conflicting}
        return {"status": m.Status}

    result = {
        "status": "optimal",
        "x": m.ObjVal,
        "solution": {i: v[i].X for i in cfg["items"]},
    }
    if m.IsMIP == 0:  # duals/slacks only meaningful for LPs
        result["shadow_prices"] = {c.ConstrName: c.Pi for c in m.getConstrs()}
        result["slack"] = {c.ConstrName: c.Slack for c in m.getConstrs()}
    return result


if __name__ == "__main__":
    for k, val in solve().items():
        print(f"{k}: {val}")
