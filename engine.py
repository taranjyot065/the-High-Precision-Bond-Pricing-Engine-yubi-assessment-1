"""End-to-end driver: JSON market snapshot -> priced, risk-annotated results."""
from __future__ import annotations

import json
from datetime import date
from typing import Any, Dict

from .bond import Bond
from .curve import YieldCurve, price_from_curve, solve_z_spread
from .demand import fit_constant_elasticity, fit_logistic, yield_elasticity
from .pricing import price_from_yield, yield_from_clean_price


def run_snapshot(snap: Dict[str, Any]) -> Dict[str, Any]:
    settle = date.fromisoformat(snap["settlement"])
    curve = YieldCurve.from_points(snap["curve"])
    bonds = {b["isin"]: Bond.from_dict(b) for b in snap["bonds"]}
    rows = []
    for q in snap["quotes"]:
        b = bonds[q["isin"]]
        if "yield" in q:
            y = float(q["yield"])
        else:
            y = yield_from_clean_price(b, settle, float(q["clean_price"]))
        r = price_from_yield(b, settle, y)
        zs = solve_z_spread(b, settle, curve, r.clean)
        cd, cc = price_from_curve(b, settle, curve, 0.0)
        rows.append({"isin": b.isin, "yield": y, "clean": r.clean, "dirty": r.dirty,
                     "accrued": r.accrued, "mod_dur": r.modified, "convexity": r.convexity,
                     "dv01": r.dv01, "z_spread_bp": zs * 1e4, "curve_clean": cc})
    out: Dict[str, Any] = {"settlement": snap["settlement"], "results": rows}
    obs = snap.get("demand_observations")
    if obs:
        p, qv = zip(*obs["points"])
        ce = fit_constant_elasticity(p, qv)
        lg = fit_logistic(p, qv)
        row = next(r for r in rows if r["isin"] == obs["isin"])
        out["demand"] = {
            "isin": obs["isin"], "constant_elasticity_fit": ce,
            "logistic": {"qmax": lg.qmax, "a": lg.a, "p0": lg.p0,
                         "elasticity_at_market": lg.elasticity(row["clean"]),
                         "revenue_max_price": lg.revenue_max_price()},
            "elasticity_wrt_yield": yield_elasticity(lg.elasticity(row["clean"]), row["mod_dur"]),
        }
    return out


def format_report(res: Dict[str, Any]) -> str:
    h = f"{'ISIN':<16}{'Yield%':>8}{'Clean':>10}{'Dirty':>10}{'Accr':>8}{'ModDur':>8}{'Cvx':>8}{'DV01':>8}{'Zsprd bp':>10}"
    lines = [f"Settlement {res['settlement']}", h, "-" * len(h)]
    for r in res["results"]:
        lines.append(f"{r['isin']:<16}{r['yield']*100:>8.4f}{r['clean']:>10.4f}{r['dirty']:>10.4f}"
                     f"{r['accrued']:>8.4f}{r['mod_dur']:>8.3f}{r['convexity']:>8.2f}"
                     f"{r['dv01']:>8.4f}{r['z_spread_bp']:>10.1f}")
    d = res.get("demand")
    if d:
        lines += ["", f"Demand model for {d['isin']}:",
                  f"  constant-elasticity fit : eps = {d['constant_elasticity_fit']['elasticity']:.3f} "
                  f"(se {d['constant_elasticity_fit']['std_err']:.3f}, R2 {d['constant_elasticity_fit']['r2']:.4f})",
                  f"  logistic elasticity @mkt: {d['logistic']['elasticity_at_market']:.3f}",
                  f"  revenue-maximising price: {d['logistic']['revenue_max_price']:.3f}",
                  f"  elasticity wrt yield    : {d['elasticity_wrt_yield']:.2f} per unit yield"]
    return "\n".join(lines)


def load(path: str) -> Dict[str, Any]:
    with open(path) as fh:
        return json.load(fh)
