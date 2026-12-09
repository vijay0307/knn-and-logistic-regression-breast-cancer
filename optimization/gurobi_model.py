"""Single-script Gurobi optimizer.

Edit the "YOUR PROBLEM" section below, then run:
    python optimization/gurobi_model.py

Rules:
- OBJECTIVE starts with "maximize" or "minimize".
- CONSTRAINTS use <=, >= or ==; ranges like "1 <= v1 + v2 <= 8" also work.
- Variables are created from the names you use: continuous and >= 0 unless
  listed in INTEGER / BINARY or given BOUNDS.
- Linear and quadratic expressions (e.g. "v1*v2", "v1**2") are supported.
"""

from __future__ import annotations

# ============================ YOUR PROBLEM ============================
OBJECTIVE = "maximize 5*v1 + 4*v2 + 3*v3"

CONSTRAINTS = {
    "a": "2*v1 + 3*v2 + v3 <= 5",
    "b": "4*v1 + v2 + 2*v3 <= 11",
    "c": "3*v1 + 4*v2 + 2*v3 >= 2",
}

INTEGER = []   # e.g. ["v1"]
BINARY = []    # e.g. ["v3"]
BOUNDS = {}    # e.g. {"v2": (0, 10)}; use None for no limit
VERBOSE = False
# ======================================================================


import ast
import re

import gurobipy as gp
from gurobipy import GRB

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
)
_COMPARATORS = re.compile(r"(<=|>=|==)")


def _parse_expr(text: str, model: gp.Model, variables: dict):
    tree = ast.parse(text.strip(), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"Unsupported syntax in '{text}': {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in variables:
            variables[node.id] = model.addVar(lb=0.0, name=node.id)
    return eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, variables)


def _add_constraint(model, variables, name, text):
    parts = [p.strip() for p in _COMPARATORS.split(text)]
    if len(parts) < 3 or len(parts) % 2 == 0:
        raise ValueError(f"Constraint '{name}' needs <=, >= or ==: '{text}'")
    sides = [_parse_expr(p, model, variables) for p in parts[0::2]]
    ops = parts[1::2]
    for k, (op, lhs, rhs) in enumerate(zip(ops, sides, sides[1:])):
        cname = name if len(ops) == 1 else f"{name}_{k}"
        expr = {"<=": lhs <= rhs, ">=": lhs >= rhs, "==": lhs == rhs}[op]
        if isinstance(lhs * 1.0 - rhs, gp.QuadExpr):
            model.addQConstr(expr, name=cname)
        else:
            model.addConstr(expr, name=cname)


def optimize(
    objective: str,
    constraints: dict[str, str] | list[str],
    integer: list[str] = (),
    binary: list[str] = (),
    bounds: dict[str, tuple[float | None, float | None]] | None = None,
    verbose: bool = False,
) -> dict:
    """Build and solve the model. Returns status, objective value and solution."""
    m = gp.Model("optimization")
    m.Params.OutputFlag = int(verbose)
    variables: dict[str, gp.Var] = {}

    sense_word, _, expr_text = objective.strip().partition(" ")
    senses = {"maximize": GRB.MAXIMIZE, "max": GRB.MAXIMIZE,
              "minimize": GRB.MINIMIZE, "min": GRB.MINIMIZE}
    if sense_word.lower() not in senses:
        raise ValueError("Objective must start with 'maximize' or 'minimize'")
    obj_expr = _parse_expr(expr_text, m, variables)

    if isinstance(constraints, list):
        constraints = {f"c{i}": c for i, c in enumerate(constraints)}
    for name, text in constraints.items():
        _add_constraint(m, variables, name, text)

    for name in integer:
        variables[name].VType = GRB.INTEGER
    for name in binary:
        variables[name].VType = GRB.BINARY
    for name, (lo, hi) in (bounds or {}).items():
        variables[name].LB = -GRB.INFINITY if lo is None else lo
        variables[name].UB = GRB.INFINITY if hi is None else hi

    m.setObjective(obj_expr, senses[sense_word.lower()])
    m.optimize()
    if m.Status == GRB.INF_OR_UNBD:  # re-solve so Gurobi can tell which it is
        m.Params.DualReductions = 0
        m.optimize()

    if m.Status == GRB.INFEASIBLE:
        m.computeIIS()
        conflicting = [c.ConstrName for c in m.getConstrs() if c.IISConstr]
        conflicting += [c.QCName for c in m.getQConstrs() if c.IISQConstr]
        return {"status": "infeasible", "conflicting_constraints": conflicting}
    if m.Status == GRB.UNBOUNDED:
        return {"status": "unbounded"}
    if m.SolCount == 0:
        return {"status": f"no solution (gurobi status {m.Status})"}

    result = {
        "status": "optimal" if m.Status == GRB.OPTIMAL else f"gurobi status {m.Status}",
        "objective": m.ObjVal,
        "solution": {n: v.X for n, v in variables.items()},
    }
    if not m.IsMIP and not m.IsQP and not m.IsQCP:
        result["shadow_prices"] = {c.ConstrName: c.Pi for c in m.getConstrs()}
        result["slack"] = {c.ConstrName: c.Slack for c in m.getConstrs()}
    return result


if __name__ == "__main__":
    result = optimize(OBJECTIVE, CONSTRAINTS, INTEGER, BINARY, BOUNDS, VERBOSE)
    for key, value in result.items():
        print(f"{key}: {value}")
