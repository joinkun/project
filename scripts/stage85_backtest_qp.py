#!/usr/bin/env python
"""ステージ85 タスク 2: 回復群・滞留群の out-of-fold の生成(cvxpy のプロセス)。

規則は ``results/stage85/criteria_stage85.md`` §1。ステージ83 の ``stage83_backtest_qp.py`` と
同じ QP(t123、F1)を、3 モデルと滞留群に広げたもの。λ = λ̃ × s。

- λ̃: fold の群では自分以外の 4 fold の λ̃* の中央値、c2rec・滞留群では 5 fold の中央値。
- s: cfg の class 1 の計画から、D1 と同じ定義で計算する。

出力: ``data/interim/stage85/bt_gen_{群}_{モデル}.parquet``
(企業ごとの x0・y、始点の総資産比の水準)。

    uv run python scripts/stage85_backtest_qp.py --group f0 --model KDE0p
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from qp_stage60 import SIGMA_FLOOR
from qp_stage66 import sources
from stage72_qp import liability_cap
from stage82_common import COSTS
from stage82_qp import tier_config
from stage83_common import DATA as D83
from stage83_common import compositions as comps
from stage85_common import DATA, GROUPS, MODELS, cfg_of, lam_tilde, plan_c1
from tilde_stage51 import load_tilde

from fsgen.accounting.constraints import load_canonical_spec, state_vector_names
from fsgen.accounting.plausibility import (
    INACTIVE_ACCOUNTS,
    build_linear_constraints,
    inactive_accounts,
    subtotal_members,
)
from fsgen.accounting.projection_qp import load_direction_constraints
from fsgen.accounting.recourse_qp import RecourseQP, RecourseWeights
from fsgen.errors import InfeasibleProjectionError
from fsgen.models.unit_costs import inactive_mask, individual_theta

_CANONICAL = Path("conf/accounts/core.yaml")
_PAID = ("jppfs_cor_CapitalStock", "jppfs_cor_CapitalSurplus")
_RE = "jppfs_cor_RetainedEarnings"
FROZEN = ("valuation_difference_securities",)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", choices=GROUPS, required=True)
    ap.add_argument("--model", choices=tuple(MODELS), required=True)
    args = ap.parse_args()
    cfg_name = cfg_of(args.group)
    sp = COSTS[MODELS[args.model].cost]
    spec = load_canonical_spec(_CANONICAL)
    names = state_vector_names(spec, include_subtotals=False)
    members = subtotal_members(spec, names)
    cfg = tier_config("t123")
    dcs = load_direction_constraints(_CANONICAL)
    na_coef = members["jppfs_cor_NetAssets"]
    tj = json.loads((D83 / "theta.json").read_text(encoding="utf-8"))
    sigma = np.maximum(np.array(tj["sigma"], dtype=float), SIGMA_FLOOR)
    w = 1.0 / sigma ** 2 / np.array([10.0 if n in _PAID else 1.0 for n in names]) ** 2
    th = np.array(tj["configs"][cfg_name][sp.mode]["theta"], dtype=float)
    re_idx = names.index(_RE)

    def theta_i(x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = individual_theta(th, x0, sigma, indiv_scale=sp.indiv,
                             inactive=inactive_mask(x0, names) if sp.penalty else None)
        t[:, re_idx] = 0.0
        return t[0], t[1]
    lt = lam_tilde(args.model, args.group)
    # s(D1 と同じ: cfg の class 1 の始点と計画)
    x, lab, docs, _keep = load_tilde(names)
    docs_a = np.array(docs)
    xt = x[lab == 0]
    z = np.load(plan_c1(args.model, cfg_name), allow_pickle=True)
    m1 = sources("c1", x, lab, docs_a)
    if [str(v) for v in z["source_docs"]] != [str(d) for d in docs_a[m1]]:
        raise ValueError("始点の並びが一致しない")
    x1s, idx1, pt1 = x[m1], np.asarray(z["idx"]), np.asarray(z["pt"])
    ratios = []
    for i in range(len(x1s)):
        cp_i, cm_i = theta_i(x1s[i])
        d = xt[idx1[i]] - x1s[i]
        num = float((pt1[i] * 0.5 * (w * d ** 2).sum(axis=1)).sum())
        den = float((pt1[i] * (np.where(d > 0, cp_i, cm_i) * np.abs(d)).sum(axis=1)).sum())
        if den > 0:
            ratios.append(num / den)
    s = float(np.median(ratios))
    bt = np.load(DATA / f"bt_plan_{args.group}_{args.model}.npz", allow_pickle=True)
    codes = [str(c) for c in bt["codes"]]
    x0s, _x1, _ta, ok = comps(codes, names)
    if ok != codes:
        raise ValueError("企業の並びが一致しない")
    idx, pt = np.asarray(bt["idx"]), np.asarray(bt["pt"])
    rows = []
    n_inf = 0
    for i, code in enumerate(codes):
        x0 = x0s[i]
        inactive = inactive_accounts(x0, names, INACTIVE_ACCOUNTS)
        frozen_i = FROZEN + tuple(a for a in inactive if a not in FROZEN)
        extra = build_linear_constraints(spec, names, x0, cfg, relax_residual_start=True)
        extra = extra + liability_cap(members, x0)
        cp_i, cm_i = theta_i(x0)
        status = "ok"
        try:
            qp = RecourseQP(spec, x0, RecourseWeights(w, na_coef, 0.0, cp_i, cm_i, 0.0),
                            lt * s, extra_constraints=extra, direction_constraints=dcs,
                            frozen_accounts=frozen_i)
            k = pt[i] > 0
            ys = [qp.solve(xt[j]).y for j in idx[i][k]]
            y = (pt[i][k][:, None] * np.array(ys)).sum(axis=0)
        except InfeasibleProjectionError:
            y, status = x0.copy(), "infeasible"
            n_inf += 1
        row: dict[str, object] = {"group": args.group, "model": args.model, "lam_tilde": lt,
                                  "s": s, "code": code, "status": status}
        for j_, n in enumerate(names):
            row[f"x0_{n}"] = float(x0[j_])
            row[f"y_{n}"] = float(y[j_])
        rows.append(row)
    pd.DataFrame(rows).to_parquet(DATA / f"bt_gen_{args.group}_{args.model}.parquet",
                                  index=False)
    print(f"[{args.group} {args.model}] λ̃ = {lt:g}、s = {s:.4g}、不可能 {n_inf}", flush=True)


if __name__ == "__main__":
    main()
