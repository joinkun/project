"""ステージ85 の共通の定義(json・numpy・pandas だけ。どのプロセスからも使える)。

規則は ``results/stage85/criteria_stage85.md``。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stage83_common import D82, FOLDS, recovery_groups
from stage83_common import DATA as D83
from stage83_common import NAMES as NAMES83

DATA = Path("data/interim/stage85")
OUT = Path("results/stage85")
GROUPS = (*FOLDS, "c2rec", "stag")


@dataclass(frozen=True)
class Model:
    key: str
    label: str
    cost: str  # stage82_common.COSTS のキー
    ot: str  # prop(スパース OT)・sinkhorn(エントロピー OT + 累積 0.9 の候補)


MODELS = {
    "KDE0p": Model("KDE0p", "主モデル(KDE0p)", "KDE0p", "prop"),
    "A1": Model("A1", "A1・SP-F1", "A1", "prop"),
    "R1": Model("R1", "R1・F1", "R1", "sinkhorn"),
}


def groups() -> dict[str, list[str]]:
    """回復群(fold f の D_f・c2rec)と滞留群(ステージ82 の pools["stag"])。"""
    out = recovery_groups()
    tj = json.loads((D83 / "theta.json").read_text(encoding="utf-8"))
    out["stag"] = [str(c) for c in tj["pools"]["stag"]]
    return out


def cfg_of(grp: str) -> str:
    return grp if grp in FOLDS else "full"


def stars(model: str) -> dict[str, float]:
    """D1 の λ̃*_f。"""
    if model == "KDE0p":
        sm = json.loads(Path("results/stage83/partA/summary.json").read_text(encoding="utf-8"))
        st = sm["res"][NAMES83["KDE0p"]]["star"]
    else:
        exp, key = ("exp1", "A1") if model == "A1" else ("exp3", "sinkhorn")
        sm = json.loads(Path(f"results/stage82/{exp}/summary.json").read_text(encoding="utf-8"))
        st = sm["res"][key]["star"]
    if any(st[f] is None for f in FOLDS):
        raise ValueError(f"{model}: 較正できない fold がある")
    return {f: float(st[f]) for f in FOLDS}


def lam_tilde(model: str, grp: str) -> float:
    """fold の群は自分以外の 4 fold の中央値、c2rec・滞留群は 5 fold の中央値。"""
    st = stars(model)
    return float(np.median([st[f] for f in FOLDS if f != grp]))


def plan_c1(model: str, cfg: str) -> Path:
    """s の計算に使う、cfg の class 1 の計画(D1 と同じ)。"""
    m = MODELS[model]
    base = D83 if model == "KDE0p" else D82
    return base / f"plan_c1_{cfg}_{m.cost}_{m.ot}.npz"
