#!/usr/bin/env python
"""ステージ85: 外部の実務の基準による妥当性・実際の事後の行動との照合・MDS の図のずれの分解
(sklearn・scipy・matplotlib のプロセス)。

規則は ``results/stage85/criteria_stage85.md``。生成は読むだけ
(単一の生成はステージ67・75・80・83、バックテストは ``stage85_backtest_qp.py``)。

出力: ``results/stage85/report.md``(要約は手で書き足す欄を残す)、``c2_all55_actions.csv``・``.md``、
``mds_discrepancy_audit.png``、集計の CSV。

    uv run python scripts/stage85_validity_and_mds_audit.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import evaluate_stage51 as e51
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402
from stage76_feasibility_map import N_LAND, make_clf, mds_embed, mds_fit  # noqa: E402
from stage82_final import f3, pct, ratios  # noqa: E402
from stage83_common import DATA as D83  # noqa: E402
from stage83_common import FOLDS  # noqa: E402
from stage83_common import compositions as comps  # noqa: E402
from stage85_common import DATA, MODELS, OUT  # noqa: E402
from tables_stage69 import INTERIM, setup_excl  # noqa: E402
from tilde_stage51 import load_tilde  # noqa: E402

from fsgen.accounting.constraints import load_canonical_spec, state_vector_names  # noqa: E402
from fsgen.accounting.plausibility import (  # noqa: E402
    evaluate_checks,
    evaluate_extra_checks,
    subtotal_members,
)
from fsgen.evaluation.classifiers import strict_sklearn_convergence  # noqa: E402
from fsgen.models.industry import load_industry_config  # noqa: E402

TAU, TAU_SENS = 0.01, (0.005, 0.02)
RATIO_NAMES = ("自己資本比率", "流動比率", "固定長期適合率", "ネット有利子負債/総"
                                        "資産", "運転資本/総資産")
DEBT = ("short_term_loans", "long_term_loans", "bonds_current", "bonds_noncurrent")
CASH, RE = "jppfs_cor_CashAndDeposits", "jppfs_cor_RetainedEarnings"
PAID = ("jppfs_cor_CapitalStock", "jppfs_cor_CapitalSurplus")
ALLOW = ("allowance_doubtful_current", "allowance_doubtful_noncurrent")
ACTIONS = ("有利子負債の圧縮", "現預金の増強", "減資(欠損填補)", "増資", "営業資"
                                        "産・不良債権の圧縮整理")
DIR_ACCOUNTS = ("short_term_loans", "long_term_loans", CASH, RE, "jppfs_cor_CapitalStock",
                "inventories", "receivables_trade")
SINGLE = {"ステージ69": (INTERIM / "stage67/all", "s1__l1"),
          "R1・F1": (INTERIM / "stage75/gen_full", "R1_f1__l0.1"),
          "A1・SP-F1": (INTERIM / "stage80/gen_full", "A1_sp__l0.1"),
          "主モデル(KDE0p)": (D83 / "full" / "gen_full", "KDE0p_prop_base_t123__l0.1")}
MAIN = "主モデル(KDE0p)"
B_BOOT = 2000


def sign3(v: np.ndarray, tau: float = TAU) -> np.ndarray:
    out: np.ndarray = np.where(v >= tau, 1, np.where(v <= -tau, -1, 0))
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    out: np.ndarray = (a * b).sum(axis=-1) / np.where(na * nb > 0, na * nb, np.nan)
    return out


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.degrees(np.arccos(np.clip(cosine(a, b), -1.0, 1.0)))
    return out


def stress1(d: np.ndarray, delta: np.ndarray) -> tuple[float, float]:
    """Kruskal の Stress-1(最小二乗の尺度 b)と Shepard の R²。"""
    b = float((d * delta).sum() / (delta ** 2).sum())
    s = float(np.sqrt(((d - b * delta) ** 2).sum() / (d ** 2).sum()))
    return s, float(np.corrcoef(delta, d)[0, 1] ** 2)


def main() -> None:  # noqa: PLR0915
    OUT.mkdir(parents=True, exist_ok=True)
    spec = load_canonical_spec(Path("conf/accounts/core.yaml"))
    names = state_vector_names(spec, include_subtotals=False)
    idx = {n: i for i, n in enumerate(names)}
    members = subtotal_members(spec, names)
    a_coef, na_coef = members["jppfs_cor_Assets"], members["jppfs_cor_NetAssets"]
    ja: dict[str, str] = yaml.safe_load(
        Path("conf/accounts/labels_ja.yaml").read_text(encoding="utf-8"))["accounts"]
    setup_excl(names)
    x, lab, docs, _ = load_tilde(names)
    xh = x[lab == 0]
    agg = pd.read_csv("data/interim/values/aggregated_core.csv", dtype={"docID": str})
    code_of = agg.drop_duplicates("docID").set_index("docID")["edinetCode"].astype(str)
    filer = pd.read_csv("data/interim/labels/labels.csv", dtype={"docID": str}).drop_duplicates(
        "docID").set_index("docID")["filerName"]
    ind = load_industry_config(Path("conf/accounts/industry.yaml"))
    tj = json.loads((D83 / "theta.json").read_text(encoding="utf-8"))
    sigma = np.array(tj["sigma"], dtype=float)
    th: dict[str, np.ndarray] = {}
    for k in ("KDE0", "A1"):
        t = np.array(tj["configs"]["full"][k]["theta"], dtype=float)
        t[:, idx[RE]] = 0.0
        th[k] = t
    wk, wa = 0.5 * (th["KDE0"][0] + th["KDE0"][1]), 0.5 * (th["A1"][0] + th["A1"][1])

    def psi_asym(d: np.ndarray, t: np.ndarray) -> np.ndarray:
        out: np.ndarray = (np.maximum(d, 0) * t[0] + np.maximum(-d, 0) * t[1]).sum(axis=-1)
        return out

    def dists(d: np.ndarray) -> dict[str, np.ndarray]:
        return {"Ψ_KDE0(非対称)": psi_asym(d, th["KDE0"]),
                "Ψ_KDE0(対称化)": (np.abs(d) * wk).sum(axis=-1),
                "Ψ_A1(非対称)": psi_asym(d, th["A1"]),
                "Ψ_A1(対称化)": (np.abs(d) * wa).sum(axis=-1),
                "標準化 L2": np.linalg.norm(d / sigma, axis=-1)}

    def comp(y: np.ndarray) -> np.ndarray:
        out: np.ndarray = y / (y @ a_coef)[:, None]
        return out

    def act_q(d: np.ndarray) -> dict[str, np.ndarray]:
        """5 類型の量(水準の変化、始点の総資産比)。"""
        return {"debt": sum(d[:, idx[n]] for n in DEBT), "cash": d[:, idx[CASH]],
                "paid": sum(d[:, idx[n]] for n in PAID), "re": d[:, idx[RE]],
                "op": d[:, idx["receivables_trade"]] + d[:, idx["inventories"]]}

    def actions(x0: np.ndarray, y: np.ndarray, tau: float = TAU) -> np.ndarray:
        d = y - x0
        q = act_q(d)
        allow = (np.abs(y[:, [idx[n] for n in ALLOW]]).sum(axis=1)
                 - np.abs(x0[:, [idx[n] for n in ALLOW]]).sum(axis=1))
        out: np.ndarray = np.column_stack([
            q["debt"] <= -tau, q["cash"] >= tau, (q["paid"] <= -tau) & (q["re"] >= tau),
            q["paid"] >= tau, (q["op"] <= -tau) | (allow <= -tau)])
        return out

    def act_sign(x0: np.ndarray, y: np.ndarray) -> np.ndarray:
        q = act_q(y - x0)
        out: np.ndarray = np.column_stack([sign3(q[k]) for k in
                                           ("debt", "cash", "paid", "paid", "op")])
        return out
    rep: list[str] = [
        "# ステージ85 報告: 外部の実務の基準による妥当性、実際の事後の行動との照"
        "合、MDS の図のずれの分解",
        "", "規則は `criteria_stage85.md`(コミット 18a3e31、計算の前に記録)。"
        "数値は小数第 3 位、割合は % で小数第 1 位。",
        "ユーザーの仕様の「ステージ83」をステージ85 として新設した(2026-12-18 のユーザーの決定)。"
        "`results/stage75`〜`stage84` は変更していない。", "", "<!-- 要約(手で書く) -->", ""]
    # ===================== タスク 1 =====================
    hr, _ = ratios(xh, members, idx)
    hq = {k: np.nanquantile(v, (0.1, 0.25, 0.75, 0.9)) for k, v in hr.items()}
    t1_rows, act_rows = [], []
    single: dict[str, dict[str, tuple[list[str], np.ndarray, np.ndarray]]] = {}
    for cls in ("c2", "c1"):
        e51._GEN = SINGLE[MAIN][0]
        gm = e51.load_gen(cls, SINGLE[MAIN][1])
        gm = gm[gm["seed"] == 0]
        order = [str(d) for d in gm["docID"]]
        x0 = gm[[f"x0_{n}" for n in names]].to_numpy(float)
        single[cls] = {}
        for key, (gdir, setting) in SINGLE.items():
            e51._GEN = gdir
            g = e51.load_gen(cls, setting)
            g = g[g["seed"] == 0].set_index("docID")
            if not set(order) <= set(g.index):
                raise ValueError(f"{key} {cls}: 企業がそろわない")
            g = g.loc[order]
            if not np.allclose(g[[f"x0_{n}" for n in names]].to_numpy(float), x0, atol=1e-9):
                raise ValueError(f"{key} {cls}: 始点が一致しない")
            single[cls][key] = (order, x0, g[[f"x1_{n}" for n in names]].to_numpy(float))
        r0, _ = ratios(x0, members, idx)
        na0 = x0 @ na_coef
        nd0 = (sum(x0[:, idx[n]] for n in DEBT) - x0[:, idx[CASH]])
        for who in ("始点", *SINGLE):
            v = x0 if who == "始点" else single[cls][who][2]
            r, _ = ratios(v, members, idx)
            a_ = v @ a_coef
            na = v @ na_coef
            den = na + v @ members["jppfs_cor_NoncurrentLiabilities"]
            nca = v @ members["jppfs_cor_NoncurrentAssets"]
            cur = r["流動比率"][~np.isnan(r["流動比率"])]
            nd = sum(v[:, idx[n]] for n in DEBT) - v[:, idx[CASH]]
            row: dict[str, Any] = {
                "cls": cls, "who": who, "n": len(v), "na_pos": float((na > 0).mean()),
                "resolved": (float((na[na0 <= 0] > 0).mean()) if who != "始点" and (na0 <= 0).any()
                             else np.nan),
                "n_insolvent0": int((na0 <= 0).sum()),
                "eq10": float((r["自己資本比率"] >= 0.1).mean()),
                "eq20": float((r["自己資本比率"] >= 0.2).mean()),
                "eq30": float((r["自己資本比率"] >= 0.3).mean()),
                "cur100": float((cur >= 1.0).mean()), "cur120": float((cur >= 1.2).mean()),
                "cur_excl": int(np.isnan(r["流動比率"]).sum()),
                "fix_ok": float(((den > 1e-3 * a_) & (nca <= den)).mean()),
                "nd_improve_med": (float(np.median(r0["ネット有利子負債/総資産"]
                                                   - r["ネット有利子負債/総資産"]))
                                   if who != "始点" else np.nan),
                "nd_ratio_down": (float((r["ネット有利子負債/総資産"]
                                         < r0["ネット有利子負債/総資産"] - 1e-9).mean())
                                  if who != "始点" else np.nan),
                "nd_level_down": float((nd < nd0 - 1e-9).mean()) if who != "始点" else np.nan}
            inside = []
            for k in RATIO_NAMES:
                vv = r[k]
                ok = ~np.isnan(vv)
                q10, q25, q75, q90 = hq[k]
                row[f"{k}|med"] = float(np.nanmedian(vv))
                row[f"{k}|q1"] = float(np.nanquantile(vv, 0.25))
                row[f"{k}|q3"] = float(np.nanquantile(vv, 0.75))
                row[f"{k}|in_p1090"] = float(((vv[ok] >= q10) & (vv[ok] <= q90)).mean())
                row[f"{k}|in_iqr"] = float(((vv[ok] >= q25) & (vv[ok] <= q75)).mean())
                inside.append(np.where(ok, (vv >= q10) & (vv <= q90), np.nan))
            ins = np.column_stack(inside)
            allok = ~np.isnan(ins).any(axis=1)
            row["all5_p1090"] = float((ins[allok] == 1).all(axis=1).mean())
            row["all5_n"] = int(allok.sum())
            t1_rows.append(row)
            if who != "始点":
                for tau in (TAU, *TAU_SENS):
                    ac = actions(x0, v, tau)
                    act_rows.append({"cls": cls, "who": who, "tau": tau, "n": len(v),
                                     **{a: float(ac[:, j].mean()) for j, a in enumerate(ACTIONS)},
                                     "none": float((~ac.any(axis=1)).mean())})
    t1 = pd.DataFrame(t1_rows)
    t1.to_csv(OUT / "task1_ratios.csv", index=False, float_format="%.3f")
    ta = pd.DataFrame(act_rows)
    ta.to_csv(OUT / "task1_actions.csv", index=False, float_format="%.3f")
    rep += ["## タスク 1: 外部の実務の基準(対象の全社、単一の生成)", "",
            "### 1.1 基準のクリア率", "",
            "| class | 系列 | 純資産 > 0 | 債務超過の解消 | 自己資本比率 ≥10% / ≥20% / ≥30% "
            "| 流動比率 ≥100% / ≥120% | 固定長期適合率 ≤100% | ネット有利子負債/"
            "総資産の改善幅(中央値) "
            "| 比率が低下 | 水準が減少 |", "|---|---|---:|---:|---|---|---:|---:|---:|---:|"]
    for _, r_ in t1.iterrows():
        res_ = "—" if np.isnan(r_["resolved"]) else (
            f"{pct(r_['resolved'])}({int(r_['n_insolvent0'])} 社中)")
        rep.append(f"| {r_['cls']} | {r_['who']} | {pct(r_['na_pos'])} | {res_} "
                   f"| {pct(r_['eq10'])} / {pct(r_['eq20'])} / {pct(r_['eq30'])} "
                   f"| {pct(r_['cur100'])} / {pct(r_['cur120'])} | {pct(r_['fix_ok'])} "
                   f"| {f3(r_['nd_improve_med'])} | {pct(r_['nd_ratio_down'])} "
                   f"| {pct(r_['nd_level_down'])} |")
    rep += ["", "流動比率は、流動負債が総資産の 0.1% 未満の企業を分母から外す。"
            "固定長期適合率は、分母(純資産 + 固定負債)≤ 総資産の 0.1% を「満たさ"
            "ない」として数える。", "",
            "### 1.2 比率の分布と、健全企業の範囲に入る割合", "",
            "健全企業(3,768 件)の P10〜P90: "
            + "、".join(f"{k} [{f3(hq[k][0])}, {f3(hq[k][3])}]" for k in RATIO_NAMES) + "。", "",
            "| class | 系列 | 比率 | 中央値 [Q1, Q3] | 健全の P10〜P90 に入る | "
            "健全の Q1〜Q3 に入る |",
            "|---|---|---|---|---:|---:|"]
    for _, r_ in t1.iterrows():
        for k in RATIO_NAMES:
            rep.append(f"| {r_['cls']} | {r_['who']} | {k} | {f3(r_[f'{k}|med'])} "
                       f"[{f3(r_[f'{k}|q1'])}, {f3(r_[f'{k}|q3'])}] | {pct(r_[f'{k}|in_p1090'])} "
                       f"| {pct(r_[f'{k}|in_iqr'])} |")
    rep += ["", "5 つの比率すべてが健全企業の P10〜P90 に入る割合(5 つとも定義で"
                "きる企業のうち):", "",
            "| class | 系列 | 割合 | 対象の社数 |", "|---|---|---:|---:|"]
    for _, r_ in t1.iterrows():
        rep.append(f"| {r_['cls']} | {r_['who']} | {pct(r_['all5_p1090'])} | {int(r_['all5_n'])} |")
    hin = np.column_stack([np.where(np.isnan(hr[k]), np.nan,
                                    (hr[k] >= hq[k][0]) & (hr[k] <= hq[k][3]))
                           for k in RATIO_NAMES])
    hok = ~np.isnan(hin).any(axis=1)
    h_all5 = float((hin[hok] == 1).all(axis=1).mean())
    rep.append(f"| 参考 | 健全企業自身(事後に追加) | {pct(h_all5)} | {int(hok.sum())} |")
    rep += ["", f"### 1.3 再生のアクションの類型(処方、τ = {TAU})", "",
            "水準(始点の総資産比)の変化で判定する。1 社に複数の類型が付く。", "",
            "| class | 系列 | " + " | ".join(ACTIONS) + " | どれもなし |",
            "|---|---|" + "---:|" * (len(ACTIONS) + 1)]
    for _, r_ in ta[ta["tau"] == TAU].iterrows():
        rep.append(f"| {r_['cls']} | {r_['who']} | "
                   + " | ".join(f"{pct(r_[a])}({round(r_[a] * r_['n'])})" for a in ACTIONS)
                   + f" | {pct(r_['none'])} |")
    rep += ["", "閾値の感度(主モデル):", "", "| class | τ | " + " | ".join(ACTIONS) + " |",
            "|---|---:|" + "---:|" * len(ACTIONS)]
    for _, r_ in ta[ta["who"] == MAIN].iterrows():
        rep.append(f"| {r_['cls']} | {r_['tau']:g} | " + " | ".join(pct(r_[a]) for a in ACTIONS)
                   + " |")
    # class 2 の 55 社の表
    order, x0, _ = single["c2"][MAIN]
    acts = {k: actions(x0, single["c2"][k][2]) for k in (MAIN, "A1・SP-F1", "R1・F1")}
    r0, _ = ratios(x0, members, idx)
    rm, _ = ratios(single["c2"][MAIN][2], members, idx)
    c55 = []
    for i, doc in enumerate(order):
        code = code_of.get(doc, "")
        c55.append({"docID": doc, "企業名": filer.get(doc, ""), "企業コード": code,
                    "業種": ind.labels([code])[0],
                    "始点 自己資本比率": r0["自己資本比率"][i], "始点 流動比率": r0["流動比率"][i],
                    "主 自己資本比率": rm["自己資本比率"][i], "主 流動比率": rm["流動比率"][i],
                    "主 純資産(始点の総資産比)": float(single["c2"][MAIN][2][i] @ na_coef),
                    **{f"{k} の処方": "・".join(str(j + 1) for j in range(5) if acts[k][i, j])
                       or "なし" for k in acts}})
    c55d = pd.DataFrame(c55)
    c55d.to_csv(OUT / "c2_all55_actions.csv", index=False, float_format="%.3f")
    md = ["# class 2 の 55 社: 財務の指標と処方のアクション(ステージ85 タスク 1)", "",
          "処方の番号: " + "、".join(f"{j + 1} = {a}" for j, a in enumerate(ACTIONS))
          + f"。判定は水準(始点の総資産比)の変化、τ = {TAU}。", "",
          "| 企業名 | コード | 業種 | 始点 自己資本比率 | 始点 流動比率 | 主 自己"
          "資本比率 | 主 流動比率 "
          "| 主 純資産 | 主モデル | A1・SP-F1 | R1・F1 |",
          "|---|---|---|---:|---:|---:|---:|---:|---|---|---|"]
    for _, r_ in c55d.iterrows():
        md.append(f"| {r_['企業名']} | {r_['企業コード']} | {r_['業種']} "
                  f"| {f3(r_['始点 自己資本比率'])} | {f3(r_['始点 流動比率'])} "
                  f"| {f3(r_['主 自己資本比率'])} | {f3(r_['主 流動比率'])} "
                  f"| {pct(r_['主 純資産(始点の総資産比)'])} | {r_[f'{MAIN} の処方']} "
                  f"| {r_['A1・SP-F1 の処方']} | {r_['R1・F1 の処方']} |")
    (OUT / "c2_all55_actions.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    rep += ["", "class 2 の 55 社の個別の表: `c2_all55_actions.md`。", ""]
    # ===================== タスク 2 =====================
    r38 = pd.read_parquet("data/interim/stage38/real_deltas.parquet").astype({"edinetCode": str})
    l22 = r38[r38["t"] == 2023].set_index("edinetCode")["label_prev"]
    bt: dict[str, pd.DataFrame] = {}
    for mk in MODELS:
        bt[mk] = pd.concat([pd.read_parquet(DATA / f"bt_gen_{g}_{mk}.parquet")
                            for g in (*FOLDS, "c2rec", "stag")], ignore_index=True)
    base = bt["KDE0p"]
    codes = [str(c) for c in base["code"]]
    bx0, bx1, bta, ok_codes = comps(codes, names)
    if ok_codes != codes:
        raise ValueError("企業の並びが一致しない")
    bx1_lv = bx1 * (bta[:, 1] / bta[:, 0])[:, None]
    gl = np.array(["回復(class 2)" if g == "c2rec" else "滞留" if g == "stag" else "回復(class 1)"
                   for g in base["group"]])
    for c_, g_ in zip(codes, gl, strict=True):
        if g_ == "滞留" and c_ not in l22.index:
            raise ValueError(f"滞留群 {c_} の 2022 年度のラベルがない")
    stag_cls = np.array([f"c{int(l22[c])}" if g == "滞留" else "" for c, g in
                         zip(codes, gl, strict=True)])
    gens: dict[str, np.ndarray] = {}
    for mk, g in bt.items():
        if [str(c) for c in g["code"]] != codes:
            raise ValueError(f"{mk}: 企業の並びが一致しない")
        if not np.allclose(g[[f"x0_{n}" for n in names]].to_numpy(float), bx0, atol=1e-9):
            raise ValueError(f"{mk}: 始点が一致しない")
        gens[MODELS[mk].label] = g[[f"y_{n}" for n in names]].to_numpy(float)
    gens["健全企業の中央値"] = np.repeat(np.median(xh, axis=0)[None, :], len(codes), axis=0)
    viol_rows = []
    for gk, y in gens.items():
        if gk == "健全企業の中央値":
            continue
        fl = np.column_stack([evaluate_checks(bx0, y, spec, names),
                              evaluate_extra_checks(y, bx0, spec, names)]).any(axis=1)
        viol_rows.append(f"{gk} {int(fl.sum())} 社")
    dr = bx1 - bx0
    dr_lv = bx1_lv - bx0
    sel_groups = {"回復群 72 社": np.isin(gl, ["回復(class 2)", "回復(class 1)"]),
                  "回復(class 2)15 社": gl == "回復(class 2)",
                  "回復(class 1)57 社": gl == "回復(class 1)",
                  f"滞留群 {int((gl == '滞留').sum())} 社": gl == "滞留",
                  "滞留(2022 class 2)": stag_cls == "c2", "滞留(2022 class 1)": stag_cls == "c1"}
    t2_rows, t2_act, t2_dir = [], [], []
    firm_cos: dict[str, np.ndarray] = {}
    real_act, real_sign = actions(bx0, bx1_lv), act_sign(bx0, bx1_lv)
    real_dir = sign3(dr_lv[:, [idx[a] for a in DIR_ACCOUNTS]])
    for gk, y in gens.items():
        dg = comp(y) - bx0
        cs = cosine(dg / sigma, dr / sigma)
        cw = cosine(dg * wk, dr * wk)
        firm_cos[gk] = cs
        ga, gs = actions(bx0, y), act_sign(bx0, y)
        gsign = sign3((y - bx0)[:, [idx[a] for a in DIR_ACCOUNTS]])
        for sk, m in sel_groups.items():
            t2_rows.append({"group": sk, "model": gk, "n": int(m.sum()),
                            "cos_std_med": float(np.nanmedian(cs[m])),
                            "cos_std_pos": float((cs[m] > 0).mean()),
                            "cos_w_med": float(np.nanmedian(cw[m])),
                            "cos_w_pos": float((cw[m] > 0).mean())})
            for j, a in enumerate(ACTIONS):
                g_, r_ = ga[m, j], real_act[m, j]
                t2_act.append({"group": sk, "model": gk, "action": a,
                               "n_gen": int(g_.sum()), "n_real": int(r_.sum()),
                               "precision": float(r_[g_].mean()) if g_.any() else np.nan,
                               "recall": float(g_[r_].mean()) if r_.any() else np.nan,
                               "sign_agree": float((gs[m, j] == real_sign[m, j]).mean())})
            for j, a in enumerate(DIR_ACCOUNTS):
                mv = real_dir[m, j] != 0
                t2_dir.append({"group": sk, "model": gk, "account": ja.get(a, a),
                               "agree": float((gsign[m, j] == real_dir[m, j]).mean()),
                               "agree_moved": (float((gsign[m, j][mv] == real_dir[m, j][mv]).mean())
                                               if mv.any() else np.nan),
                               "n_moved": int(mv.sum())})
    t2 = pd.DataFrame(t2_rows)
    t2.to_csv(OUT / "task2_cosine.csv", index=False, float_format="%.3f")
    t2a = pd.DataFrame(t2_act)
    t2a.to_csv(OUT / "task2_actions.csv", index=False, float_format="%.3f")
    t2d = pd.DataFrame(t2_dir)
    t2d.to_csv(OUT / "task2_directions.csv", index=False, float_format="%.3f")
    # 回復群と滞留群の比較(主モデル、標準化空間のコサイン)
    mlab = MODELS["KDE0p"].label
    rec_m, stg_m = sel_groups["回復群 72 社"], gl == "滞留"
    a_, b_ = firm_cos[mlab][rec_m], firm_cos[mlab][stg_m]
    u = mannwhitneyu(a_, b_, alternative="two-sided")
    rng = np.random.default_rng(0)
    bs = [np.median(rng.choice(a_, len(a_))) - np.median(rng.choice(b_, len(b_)))
          for _ in range(B_BOOT)]
    ci = np.quantile(bs, (0.025, 0.975))

    def mean_cos(d1: np.ndarray, d2: np.ndarray) -> float:
        return float(cosine(d1.mean(axis=0) / sigma, d2.mean(axis=0) / sigma))
    dg_m = comp(gens[mlab]) - bx0
    rep += ["## タスク 2: 生成の方向と、実際の事後の行動の照合(out-of-fold のバックテスト)", "",
            "始点は 2022 年度の構成。実績は 2024 年度。2025 年度のデータは手元にないので、"
            "2024 → 2025 の照合はしていない。",
            "回復群の class 1 の 57 社は、その企業を含まない fold の θ で生成した。"
            "class 2 の 15 社と滞留群は、57 社のプールに入っていない(full の θ)。",
            "バックテストの生成の 15 項目のチェックの違反: " + "、".join(viol_rows) + "。"
            "生成は 3 モデルとも不可能な QP 0。", "",
            "### 2.1 32 次元のコサイン類似度(構成の変化)", "",
            "| 群 | 系列 | 社数 | 標準化空間 中央値 | 正の割合 | 移動コストの重み"
            "空間 中央値 | 正の割合 |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for _, r_ in t2.iterrows():
        rep.append(f"| {r_['group']} | {r_['model']} | {r_['n']} | {f3(r_['cos_std_med'])} "
                   f"| {pct(r_['cos_std_pos'])} | {f3(r_['cos_w_med'])} | {pct(r_['cos_w_pos'])} |")
    rep += ["", f"主モデルの標準化空間のコサイン、回復群(中央値 {f3(np.median(a_))})と滞留群"
            f"({f3(np.median(b_))})の差 {f3(np.median(a_) - np.median(b_))}"
            f"(ブートストラップ 95% CI [{f3(ci[0])}, {f3(ci[1])}])、Mann–Whitney"
            f" p = {u.pvalue:.3g}。", "",
            "平均の変化ベクトルどうしのコサイン(標準化空間):",
            f"回復群の実績 × 滞留群の実績 {f3(mean_cos(dr[stg_m], dr[rec_m]))}、"
            f"主モデルの生成(回復群)× 回復群の実績 {f3(mean_cos(dg_m[rec_m], dr[rec_m]))}、"
            f"主モデルの生成(滞留群)× 滞留群の実績 {f3(mean_cos(dg_m[stg_m], dr[stg_m]))}、"
            f"主モデルの生成(回復群)× 主モデルの生成(滞留群)"
            f"{f3(mean_cos(dg_m[rec_m], dg_m[stg_m]))}。", "",
            f"### 2.2 アクションの一致(τ = {TAU}、水準の変化)", "",
            "適合率 = P(実績あり | 生成あり)、再現率 = P(生成あり | 実績あり)、"
            "符号の一致 = 量の 3 値の符号の一致(減資と増資は同じ量 Δ払込資本)。", "",
            "| 群 | 系列 | アクション | 生成の社数 | 実績の社数 | 適合率 | 再現率 | 符号の一致 |",
            "|---|---|---|---:|---:|---:|---:|---:|"]
    for _, r_ in t2a[t2a["group"].isin(["回復群 72 社", f"滞留群 {int(stg_m.sum())}"
                                        f" 社"])].iterrows():
        rep.append(f"| {r_['group']} | {r_['model']} | {r_['action']} | {r_['n_gen']} "
                   f"| {r_['n_real']} | {pct(r_['precision'])} | {pct(r_['recall'])} "
                   f"| {pct(r_['sign_agree'])} |")
    rep += ["", "### 2.3 科目ごとの増減の方向の一致(3 値、不感帯 τ = 0.01、水準の変化)", "",
            "| 群 | 系列 | " + " | ".join(ja.get(a, a) for a in DIR_ACCOUNTS) + " |",
            "|---|---|" + "---:|" * len(DIR_ACCOUNTS)]
    for (gk_, mk_), sub in t2d.groupby(["group", "model"], sort=False):
        if gk_ not in ("回復群 72 社", f"滞留群 {int(stg_m.sum())} 社"):
            continue
        rep.append(f"| {gk_} | {mk_} | " + " | ".join(
            f"{pct(v)}({pct(w_)})" for v, w_ in zip(sub["agree"], sub["agree_moved"], strict=True))
                   + " |")
    rep += ["", "括弧内は、実績が動いた企業(|Δ| ≥ τ)に限った一致率。", ""]
    # ===================== タスク 3 =====================
    clf = make_clf("logreg")
    with strict_sklearn_convergence():
        clf.fit(x, (lab >= 1).astype(int))
    land = xh[np.random.default_rng(0).choice(len(xh), size=N_LAND, replace=False)]
    maps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for mname, w in (("M_A1", wa), ("M_K", wk)):
        proj, mean_d2, share = mds_fit(land, w)
        maps[mname] = (w, proj, mean_d2, share)

    def emb(mname: str, p: np.ndarray) -> np.ndarray:
        w, proj, mean_d2, _s = maps[mname]
        return mds_embed(p, land, w, proj, mean_d2)
    la_all = clf.decision_function(x)
    beta_k = np.polyfit(la_all, emb("M_K", x)[:, 0], 1)

    def plane(p: np.ndarray) -> np.ndarray:
        lx = clf.decision_function(p)
        return np.column_stack([lx, emb("M_K", p)[:, 0] - np.polyval(beta_k, lx)])
    rec_c = {"c2": gl == "回復(class 2)", "c1": gl == "回復(class 1)"}
    ym_c = comp(gens[mlab])
    ya1_c = comp(gens[MODELS["A1"].label])
    # 矢印の集合(構成)
    test: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for cls in ("c2", "c1"):
        _o, tx0, _ = single[cls][MAIN]
        test[cls] = {"main_c": (tx0, comp(single[cls][MAIN][2])),
                     "a1_lv": (tx0, single[cls]["A1・SP-F1"][2]),
                     "a1_c": (tx0, comp(single[cls]["A1・SP-F1"][2]))}
    arrows = {"実績(回復群)": (bx0[rec_m], bx1[rec_m]),
              "生成・同じ始点(主モデル)": (bx0[rec_m], ym_c[rec_m]),
              "生成・対象の全社(主モデル)": (np.vstack([test[c]["main_c"][0] for c in (""
                                        "c2", "c1")]),
                                    np.vstack([test[c]["main_c"][1] for c in ("c2", "c1")]))}
    st_rows = []
    pool_d: dict[str, list[np.ndarray]] = {}
    pool_2d: dict[str, list[np.ndarray]] = {"M_A1": [], "M_K": []}
    for p0, p1 in arrows.values():
        for k, v in dists(p1 - p0).items():
            pool_d.setdefault(k, []).append(v)
        for mname in maps:
            pool_2d[mname].append(np.linalg.norm(emb(mname, p1) - emb(mname, p0), axis=1))
    rng = np.random.default_rng(0)
    i1 = rng.integers(0, len(x), 10_000)
    i2 = (i1 + rng.integers(1, len(x), 10_000)) % len(x)
    rd = dists(x[i2] - x[i1])
    for mname in maps:
        e_all = emb(mname, x)
        d2r = np.linalg.norm(e_all[i2] - e_all[i1], axis=1)
        d2a = np.concatenate(pool_2d[mname])
        for k in rd:
            s_a, r2_a = stress1(d2a, np.concatenate(pool_d[k]))
            s_r, r2_r = stress1(d2r, rd[k])
            st_rows.append({"map": mname, "share2d": maps[mname][3], "dist": k,
                            "stress_arrows": s_a, "r2_arrows": r2_a, "stress_random": s_r,
                            "r2_random": r2_r})
    sdf = pd.DataFrame(st_rows)
    sdf.to_csv(OUT / "task3_stress.csv", index=False, float_format="%.3f")
    rep += ["## タスク 3: MDS の図のずれの分解", "",
            "地図 M_A1 = 対称化 Ψ_A1(ステージ80 の地図の再現)、M_K = 対称化 Ψ_KD"
            "E0(ステージ83 の地図)。"
            "2 次元の長さは MDS の上位 2 成分の座標でのユークリッド距離。", "",
            "### 3.1 要因 A・B: 射影の歪みと対称化(Kruskal の Stress-1・Shepard の R²)", "",
            f"矢印 = 回復群 72 社の実績 + 同じ始点の主モデルの生成 72 + 対象の全"
            f"社 183 社の主モデルの生成"
            f"(計 {len(np.concatenate(pool_2d['M_K']))} 本)。無作為 = 全企業からの 10,000 組。", "",
            "| 地図(上位 2 成分の寄与) | 32 次元の距離 | Stress-1(矢印) | R²(矢印"
            ") | Stress-1(無作為) "
            "| R²(無作為) |", "|---|---|---:|---:|---:|---:|"]
    for _, r_ in sdf.iterrows():
        rep.append(f"| {r_['map']}({pct(r_['share2d'])}) | {r_['dist']} "
                   f"| {f3(r_['stress_arrows'])} | {f3(r_['r2_arrows'])} "
                   f"| {f3(r_['stress_random'])} | {f3(r_['r2_random'])} |")
    # 長さの比の表
    lr_rows = []

    def ratio_row(name: str, cls: str, g0: np.ndarray, g1: np.ndarray, r0_: np.ndarray,
                  r1_: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {"row": name, "cls": cls, "n_gen": len(g0), "n_real": len(r0_)}
        for mname in maps:
            lg = np.linalg.norm(emb(mname, g1) - emb(mname, g0), axis=1)
            lr_ = np.linalg.norm(emb(mname, r1_) - emb(mname, r0_), axis=1)
            out[f"{mname}_gen"], out[f"{mname}_real"] = float(np.median(lg)), float(np.median(lr_))
            out[f"{mname}_ratio"] = float(np.median(lg) / np.median(lr_))
        dg_, dr_ = dists(g1 - g0), dists(r1_ - r0_)
        for k in dg_:
            out[f"{k}_ratio"] = float(np.median(dg_[k]) / np.median(dr_[k]))
        out["cos_mean_comp"] = float(cosine((g1 - g0).mean(axis=0), (r1_ - r0_).mean(axis=0)))
        out["cos_mean_std"] = float(cosine((g1 - g0).mean(axis=0) / sigma,
                                           (r1_ - r0_).mean(axis=0) / sigma))
        return out
    for cls in ("c2", "c1"):
        m = rec_c[cls]
        rr0, rr1 = bx0[m], bx1[m]
        lr_rows += [
            ratio_row("1. ステージ80 の再現(A1・SP-F1、生成は水準)", cls, *test[cls]["a1_lv"], rr0,
                      rr1),
            ratio_row("2. 単位をそろえた(A1・SP-F1、生成は構成)", cls, *test[cls][""
                                        "a1_c"], rr0, rr1),
            ratio_row("3. 主モデル(構成、始点 2024 年度)", cls, *test[cls]["main_c"], rr0, rr1),
            ratio_row("4. 同じ始点(主モデルのバックテスト)", cls, rr0, ym_c[m], rr0, rr1),
            ratio_row("5. 同じ始点(A1・SP-F1 のバックテスト)", cls, rr0, ya1_c[m], rr0, rr1)]
    ldf = pd.DataFrame(lr_rows)
    ldf.to_csv(OUT / "task3_length_ratios.csv", index=False, float_format="%.3f")
    dkeys = list(dists(np.zeros((1, len(names)))))
    rep += ["", "### 3.2 長さの比(生成 / 実績、中央値の比)と方向", "",
            "| 行 | class | M_A1 の 2 次元(生成 / 実績) | 比 | M_K の比 | "
            + " | ".join(dkeys) + " | 平均ベクトルのコサイン(構成 / 標準化) |",
            "|---|---|---|---:|---:|" + "---:|" * len(dkeys) + "---|"]
    for _, r_ in ldf.iterrows():
        rep.append(f"| {r_['row']} | {r_['cls']} | {f3(r_['M_A1_gen'])} / {f3(r_['M_A1_real'])} "
                   f"| {f3(r_['M_A1_ratio'])} | {f3(r_['M_K_ratio'])} | "
                   + " | ".join(f3(r_[f"{k}_ratio"]) for k in dkeys)
                   + f" | {f3(r_['cos_mean_comp'])} / {f3(r_['cos_mean_std'])} |")
    rep += ["", "行 1 と行 2 の違いが要因 E(単位の不一致)、行 3 と行 4 の違いが要因 C(始点の違い)の"
            "大きさを表す。32 次元の比が 2 次元の比と違う分が、要因 A(射影)による。", ""]
    # 要因 C
    pr0, pr1, prg = plane(bx0), plane(bx1), plane(ym_c)
    ek0, ek1, ekg = emb("M_K", bx0), emb("M_K", bx1), emb("M_K", ym_c)
    c_rows = []
    for cls in ("c2", "c1"):
        m = rec_c[cls]
        lg_ = np.linalg.norm(ekg[m] - ek0[m], axis=1)
        lr_ = np.linalg.norm(ek1[m] - ek0[m], axis=1)
        pg_, pr_ = (dists(ym_c[m] - bx0[m])["Ψ_KDE0(非対称)"],
                    dists(bx1[m] - bx0[m])["Ψ_KDE0(非対称)"])
        c_rows.append({"cls": cls, "n": int(m.sum()),
                       "logit_gen": float(np.median(prg[m, 0] - pr0[m, 0])),
                       "logit_real": float(np.median(pr1[m, 0] - pr0[m, 0])),
                       "psi_gen": float(np.median(pg_)), "psi_real": float(np.median(pr_)),
                       "mds_gen": float(np.median(lg_)), "mds_real": float(np.median(lr_)),
                       "angle_mds": float(np.nanmedian(angle_deg(ekg[m] - ek0[m],
                                                                 ek1[m] - ek0[m]))),
                       "angle_plane": float(np.nanmedian(angle_deg(prg[m] - pr0[m],
                                                                   pr1[m] - pr0[m])))})
    cdf = pd.DataFrame(c_rows)
    cdf.to_csv(OUT / "task3_same_start.csv", index=False, float_format="%.3f")
    rep += ["### 3.3 要因 C: 同じ始点のペアの比較(回復群、主モデル)", "",
            "| class | 社数 | ロジットの変化 生成 / 実績 | 32 次元 Ψ_KDE0(非対称)生成 / 実績(比) "
            "| M_K の 2 次元の長さ 生成 / 実績(比) | 角度差(M_K の 2 次元) | 角度"
            "差(ロジット × 残差) |",
            "|---|---:|---|---|---|---:|---:|"]
    for _, r_ in cdf.iterrows():
        rep.append(f"| {r_['cls']} | {r_['n']} | {f3(r_['logit_gen'])} / {f3(r_['logit_real'])} "
                   f"| {f3(r_['psi_gen'])} / {f3(r_['psi_real'])}"
                   f"({f3(r_['psi_gen'] / r_['psi_real'])}) "
                   f"| {f3(r_['mds_gen'])} / {f3(r_['mds_real'])}"
                   f"({f3(r_['mds_gen'] / r_['mds_real'])}) "
                   f"| {r_['angle_mds']:.1f}° | {r_['angle_plane']:.1f}° |")
    rep += ["", "角度差は企業ごとの値の中央値(0° = 同じ向き、90° = 直交)。ロジッ"
                "ト × 残差の平面は軸の単位が"
            "違うので、角度は参考。", "", "対象の全社の主モデルの生成を、始点のロ"
                               "ジットの帯域で分けたもの:", "",
            "| class | 帯域(回復群の始点のロジットの P10〜P90) | 社数 | 生成の Ψ"
            "_KDE0(非対称)中央値 "
            "| 回復群の実績との比 | 生成の M_K の長さ 中央値 | 実績との比 |", "|"
                                        "---|---|---:|---:|---:|---:|---:|"]
    band_rows = []
    for cls in ("c2", "c1"):
        m = rec_c[cls]
        lo, hi = np.quantile(pr0[m, 0], (0.1, 0.9))
        tx0, tyc = test[cls]["main_c"]
        lt0 = clf.decision_function(tx0)
        psi_t = dists(tyc - tx0)["Ψ_KDE0(非対称)"]
        mds_t = np.linalg.norm(emb("M_K", tyc) - emb("M_K", tx0), axis=1)
        psi_r = float(np.median(dists(bx1[m] - bx0[m])["Ψ_KDE0(非対称)"]))
        mds_r = float(np.median(np.linalg.norm(ek1[m] - ek0[m], axis=1)))
        for bname, bm in ((f"軽い(< {f3(lo)})", lt0 < lo),
                          (f"同じ帯域 [{f3(lo)}, {f3(hi)}]", (lt0 >= lo) & (lt0 <= hi)),
                          (f"極めて重篤(> {f3(hi)})", lt0 > hi)):
            if not bm.any():
                rep.append(f"| {cls} | {bname} | 0 | — | — | — | — |")
                continue
            pm, mm = float(np.median(psi_t[bm])), float(np.median(mds_t[bm]))
            band_rows.append({"cls": cls, "band": bname, "n": int(bm.sum()), "psi": pm,
                              "psi_ratio": pm / psi_r, "mds": mm, "mds_ratio": mm / mds_r})
            rep.append(f"| {cls} | {bname} | {int(bm.sum())} | {f3(pm)} | {f3(pm / psi_r)} "
                       f"| {f3(mm)} | {f3(mm / mds_r)} |")
    pd.DataFrame(band_rows).to_csv(OUT / "task3_severity.csv", index=False, float_format="%.3f")
    # 要因 D
    fl_real = np.column_stack([evaluate_checks(bx0, bx1_lv, spec, names),
                               evaluate_extra_checks(bx1_lv, bx0, spec, names)])
    rough = fl_real.any(axis=1)
    d_rows = []
    psi_real_all = dists(bx1 - bx0)
    psi_gen_all = dists(ym_c - bx0)
    l_real = np.linalg.norm(ek1 - ek0, axis=1)
    l_gen = np.linalg.norm(ekg - ek0, axis=1)
    for sk, m in (("回復群 72 社", rec_m), ("回復(class 2)", rec_c["c2"]),
                  ("回復(class 1)", rec_c["c1"])):
        for gname, gm_ in (("安全な回復", m & ~rough), ("荒療治の回復", m & rough)):
            if not gm_.any():
                continue
            row_: dict[str, Any] = {"group": sk, "sub": gname, "n": int(gm_.sum())}
            for k in ("Ψ_KDE0(非対称)", "Ψ_A1(非対称)"):
                rv_, gv_ = float(np.median(psi_real_all[k][gm_])), float(np.median(
                    psi_gen_all[k][gm_]))
                row_ |= {f"{k}_real": rv_, f"{k}_gen": gv_, f"{k}_ratio": gv_ / rv_}
            rv_, gv_ = float(np.median(l_real[gm_])), float(np.median(l_gen[gm_]))
            row_ |= {"mds_real": rv_, "mds_gen": gv_, "mds_ratio": gv_ / rv_}
            d_rows.append(row_)
    ddf = pd.DataFrame(d_rows)
    ddf.to_csv(OUT / "task3_guardrail.csv", index=False, float_format="%.3f")
    gen_all_psi = float(np.median(psi_gen_all["Ψ_KDE0(非対称)"][rec_m]))
    n_c2r = int((rough & rec_c["c2"]).sum())
    n_c1r = int((rough & rec_c["c1"]).sum())
    item_counts = fl_real[rec_m].sum(axis=0)
    rep += ["", "### 3.4 要因 D: 15 項目のガードレール", "",
            f"実際の推移の違反: class 2 {n_c2r} / {int(rec_c['c2'].sum())} 社、class 1 {n_c1r} / "
            f"{int(rec_c['c1'].sum())} 社(ステージ68: 5 / 15・16 / 57)。項目ごとの違反の社数"
            "(1〜15): " + "・".join(str(int(v)) for v in item_counts) + "。", "",
            "| 群 | 区分 | 社数 | Ψ_KDE0 実績 / 生成(比 = 生成 / 実績) | Ψ_A1 実績 / 生成(比) "
            "| M_K の長さ 実績 / 生成(比) |", "|---|---|---:|---|---|---|"]
    for _, r_ in ddf.iterrows():
        rep.append(f"| {r_['group']} | {r_['sub']} | {r_['n']} "
                   f"| {f3(r_['Ψ_KDE0(非対称)_real'])} / {f3(r_['Ψ_KDE0(非対称)_gen'])}"
                   f"({f3(r_['Ψ_KDE0(非対称)_ratio'])}) "
                   f"| {f3(r_['Ψ_A1(非対称)_real'])} / {f3(r_['Ψ_A1(非対称)_gen'])}"
                   f"({f3(r_['Ψ_A1(非対称)_ratio'])}) "
                   f"| {f3(r_['mds_real'])} / {f3(r_['mds_gen'])}({f3(r_['mds_ratio'])}) |")
    rep += ["", "生成は、同じ企業の始点からの主モデルのバックテスト(違反の有無は"
                "実績の推移で分けた)。"
            f"回復群 72 社の生成の Ψ_KDE0(非対称)の中央値は {f3(gen_all_psi)}。",
            "", "参考(事後に追加、判定には使わない): 回復群 72 社の生成全体の中央"
                "値と、各区分の実績の"
            "中央値の比。"
            + "、".join(
                f"{gname} Ψ_KDE0 "
                f"{f3(gen_all_psi / float(np.median(psi_real_all['Ψ_KDE0(非対称)'][gm_])))}"
                f"・M_K {f3(float(np.median(l_gen[rec_m])) / float(np.median(l_real[gm_])))}"
                for gname, gm_ in (("安全な回復", rec_m & ~rough), ("荒療治の回復", rec_m & rough)))
            + "。", ""]
    # 図
    draw(plane, emb, bx0, bx1, ym_c, rec_m, rough, psi_real_all, psi_gen_all, l_real, l_gen,
         dists(arrows["生成・対象の全社(主モデル)"][1] - arrows["生成・対象の全社(主モデル)"][0]),
         xh)
    rep += ["### 3.5 診断の図", "", "![](mds_discrepancy_audit.png)", "",
            "<!-- 結論(手で書く) -->", ""]
    (OUT / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


def draw(plane: Any, emb: Any, bx0: np.ndarray, bx1: np.ndarray, ym: np.ndarray,  # noqa: PLR0913
         rec: np.ndarray, rough: np.ndarray, pr: dict[str, np.ndarray],
         pg: dict[str, np.ndarray], l_real: np.ndarray, l_gen: np.ndarray,
         pt: dict[str, np.ndarray], xh: np.ndarray) -> None:
    """診断の図(criteria §4)。軸は全点の 1〜99% 点に固定し、範囲外の点の数を注記する。"""
    key = "Ψ_KDE0(非対称)"
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.8))
    p0, p1, pg_ = plane(bx0[rec]), plane(bx1[rec]), plane(ym[rec])
    ph = plane(xh[np.random.default_rng(0).choice(len(xh), 1500, replace=False)])
    allp = np.vstack([p0, p1, pg_])
    lo, hi = np.quantile(allp, 0.01, axis=0), np.quantile(allp, 0.99, axis=0)
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ax = axes[0]
    ax.scatter(ph[:, 0], ph[:, 1], s=3, c="#cccccc", label="Healthy firms (sample)", zorder=1)
    for a_, b_, col, lab_ in ((p0, p1, "#1b9e77", "Real recovery 2022→2024"),
                              (p0, pg_, "#7b3294", "Generated (main model, same start)")):
        ax.quiver(a_[:, 0], a_[:, 1], b_[:, 0] - a_[:, 0], b_[:, 1] - a_[:, 1],
                  angles="xy", scale_units="xy", scale=1, color=col, width=0.0025,
                  alpha=0.75, label=lab_, zorder=3)
    ax.scatter(p0[:, 0], p0[:, 1], s=10, c="k", zorder=4, label="Start (2022)")
    out_n = int((~((allp >= lo) & (allp <= hi)).all(axis=1)).sum())
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("Distress logit (LogReg)")
    ax.set_ylabel(r"MDS 1 residual ($\Psi_{\mathrm{KDE0}}$, symmetrised)")
    ax.set_title("(a) Same start: real (green) vs generated (purple), 72 recovered firms",
                 fontsize=10, loc="left")
    ax.text(0.99, 0.01, f"{out_n} of {len(allp)} points outside the 1-99% range",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#444444")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    sets = ((pr[key][rec], l_real[rec], "#1b9e77", "Real recovery"),
            (pg[key][rec], l_gen[rec], "#7b3294", "Generated (same start)"))
    allx = np.concatenate([s[0] for s in sets])
    ally = np.concatenate([s[1] for s in sets])
    xl, yl = np.quantile(allx, (0.0, 0.99)), np.quantile(ally, (0.0, 0.99))
    for xs, ys, col, lab_ in sets:
        ax.scatter(xs, ys, s=14, c=col, alpha=0.8, label=lab_)
    b = float((allx * ally).sum() / (allx ** 2).sum())
    gx = np.linspace(0, xl[1] * 1.05, 10)
    ax.plot(gx, b * gx, color="#555555", lw=1, ls="--", label="Least-squares scale")
    ax.set_xlim(0, xl[1] * 1.05)
    ax.set_ylim(0, yl[1] * 1.05)
    out_n = int(((allx > xl[1] * 1.05) | (ally > yl[1] * 1.05)).sum())
    ax.set_xlabel(r"32-D asymmetric cost $\Psi_{\mathrm{KDE0}}(\Delta)$")
    ax.set_ylabel("2-D MDS arrow length")
    ax.set_title("(b) Shepard plot (arrows of the 72 recovered firms)", fontsize=10, loc="left")
    ax.text(0.99, 0.01, f"{out_n} points outside the range", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="#444444")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[2]
    data = [pr[key][rec & ~rough], pr[key][rec & rough], pg[key][rec], pt[key]]
    labels = [f"Real, no violation\n(n={int((rec & ~rough).sum())})",
              f"Real, with violation\n(n={int((rec & rough).sum())})",
              f"Generated, same start\n(n={int(rec.sum())})",
              f"Generated, all test firms\n(n={len(pt[key])})"]
    yl2 = float(np.quantile(np.concatenate(data), 0.99))
    ax.boxplot(data, showfliers=True, flierprops={"markersize": 3})
    ax.set_xticks(range(1, 5), labels, fontsize=8)
    ax.set_ylim(0, yl2 * 1.05)
    out_n = int((np.concatenate(data) > yl2 * 1.05).sum())
    ax.set_ylabel(r"32-D asymmetric cost $\Psi_{\mathrm{KDE0}}(\Delta)$")
    ax.set_title("(c) Movement size by group", fontsize=10, loc="left")
    ax.text(0.99, 0.99, f"{out_n} points above the range", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="#444444")
    fig.suptitle("MDS discrepancy audit: same-start comparison, projection fidelity and the "
                 "15-item guardrail (stage 85)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "mds_discrepancy_audit.png", dpi=150)
    plt.close(fig)
    _ = emb


if __name__ == "__main__":
    main()
