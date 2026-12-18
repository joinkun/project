#!/usr/bin/env python
"""ステージ85 タスク 2: 回復群・滞留群を始点にした out-of-fold の輸送計画(POT・numpy のプロセス)。

規則は ``results/stage85/criteria_stage85.md`` §1。ステージ83 の ``stage83_backtest_ot.py`` を、
3 モデル(KDE0p・A1 はスパース OT、R1 はエントロピー OT + 累積 0.9 の候補)と滞留群に広げたもの。
**同一企業の組(自社の書類)は除く。**

出力: ``data/interim/stage85/bt_plan_{群}_{モデル}.npz``(``codes``・``idx``・``pt``)。

    uv run python scripts/stage85_backtest_ot.py --group f0
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("POT_BACKEND_DISABLE_PYTORCH", "1")
sys.modules.setdefault("sklearn", None)  # type: ignore[arg-type]
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from stage71_ot import candidates  # noqa: E402
from stage82_common import EPS, GAMMA, TAU1  # noqa: E402
from stage82_ot import theta_rows  # noqa: E402
from stage83_common import DATA as D83  # noqa: E402
from stage83_common import compositions as comps  # noqa: E402
from stage85_common import DATA, GROUPS, MODELS, cfg_of, groups  # noqa: E402
from tilde_stage51 import load_tilde  # noqa: E402

from fsgen.accounting.constraints import load_canonical_spec, state_vector_names  # noqa: E402
from fsgen.models.sparse_transport import solve_sparse_semi_unbalanced  # noqa: E402
from fsgen.models.transport import solve_semi_unbalanced_normalized  # noqa: E402
from fsgen.models.unit_costs import pairwise_cost  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", choices=GROUPS, required=True)
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    names = state_vector_names(load_canonical_spec(Path("conf/accounts/core.yaml")),
                               include_subtotals=False)
    tj = json.loads((D83 / "theta.json").read_text(encoding="utf-8"))
    x, lab, docs, _ = load_tilde(names)
    agg = pd.read_csv("data/interim/values/aggregated_core.csv", dtype={"docID": str})
    code_of = agg.drop_duplicates("docID").set_index("docID")["edinetCode"].astype(str)
    xt = x[lab == 0]
    tgt_codes = np.array([code_of.get(str(d), "") for d in np.array(docs)[lab == 0]])
    codes = groups()[args.group]
    x0, _x1, _ta, ok = comps(codes, names)
    cfg = cfg_of(args.group)
    mask = np.array(ok)[:, None] == tgt_codes[None, :]
    n0, n1 = len(x0), len(xt)
    kappa = n1 / n0
    tau_q = TAU1 * np.log(kappa) / (kappa * (kappa - 1.0))
    for key, m in MODELS.items():
        c = pairwise_cost(x0, xt, theta_rows(m.cost, cfg, x0, names, tj))
        ct = c / np.median(c[~mask])
        ct[mask] = 10.0 * ct.max()
        if m.ot == "sinkhorn":
            r = solve_semi_unbalanced_normalized(ct, np.full(n0, 1 / n0), np.full(n1, 1 / n1),
                                                 EPS, TAU1, max_iter=2_000_000)
            p = r.plan / r.plan.sum(axis=1, keepdims=True)
            idx, pt, _k = candidates(p)
        else:
            res = solve_sparse_semi_unbalanced(ct, GAMMA, tau_q, allowed=~mask)
            p = res.p
            kmax = int((p > 0).sum(axis=1).max())
            idx = np.argsort(-p, axis=1)[:, :kmax]
            pt = np.take_along_axis(p, idx, axis=1)
        if not np.allclose(pt.sum(axis=1), 1.0):
            raise ValueError("候補の重みの和が 1 でない")
        if (pt[np.take_along_axis(mask, idx, axis=1)] > 1e-12).any():
            raise ValueError("同一企業の組に質量がある")
        np.savez(DATA / f"bt_plan_{args.group}_{key}.npz", codes=np.array(ok), idx=idx, pt=pt)
        print(f"[{args.group} {key}] {n0} 社(除外 {len(codes) - n0})、|S| 中央値 "
              f"{np.median((pt > 0).sum(axis=1)):.1f}", flush=True)


if __name__ == "__main__":
    main()
