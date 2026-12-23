#!/usr/bin/env python
"""ステージ88: 変化ベクトルの原点保持 SVD のバイプロット・財務比率の 2 軸の地図・PLS(参考)
(sklearn・scipy・matplotlib のプロセス)。

規則は ``results/stage88/criteria_stage88.md``。新しい生成はしない
(バックテストはステージ85、2024 年度の対象はステージ83 の生成を読むだけ)。

出力: ``results/stage88/report.md``(要約・図の読み方は手で書き足す欄を残す)、
``svd_change_biplot.png``、``financial_ratio_trajectory_map.png``、集計の CSV。

    uv run python scripts/stage88_svd_biplot_audit.py

注意: 再実行すると、report.md の手で書いた要約・図の読み方・考察が消える。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import evaluate_stage51 as e51
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from scipy.linalg import subspace_angles  # noqa: E402
from scipy.stats import gaussian_kde, wilcoxon  # noqa: E402
from sklearn.cross_decomposition import PLSRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from stage82_final import f3, pct, ratios  # noqa: E402
from stage83_common import DATA as D83  # noqa: E402
from stage83_common import FOLDS  # noqa: E402
from stage83_common import compositions as comps  # noqa: E402
from stage85_common import DATA as D85  # noqa: E402
from tables_stage69 import setup_excl  # noqa: E402
from tilde_stage51 import load_tilde  # noqa: E402

from fsgen.accounting.constraints import load_canonical_spec, state_vector_names  # noqa: E402
from fsgen.accounting.plausibility import (  # noqa: E402
    evaluate_checks,
    evaluate_extra_checks,
    subtotal_members,
)
from fsgen.evaluation.classifiers import strict_sklearn_convergence  # noqa: E402

OUT = Path("results/stage88")
TEST_GEN = (D83 / "full" / "gen_full", "KDE0p_prop_base_t123__l0.1")
EXCLUDE = "S100TSUR"  # 極楽湯 HD(ステージ87 でラベルの誤りと確定)
DEEP = -0.20
TAU = 0.01
B_BOOT, B_SUB = 2000, 500
EQ_LIM, ND_LIM = (-0.6, 1.0), (-0.8, 1.2)
DEBT = ("short_term_loans", "long_term_loans", "bonds_current", "bonds_noncurrent")
CASH, RE = "jppfs_cor_CashAndDeposits", "jppfs_cor_RetainedEarnings"
PAID = ("jppfs_cor_CapitalStock", "jppfs_cor_CapitalSurplus")
ACC_GROUPS = {"有利子負債(4 科目)": DEBT, "利益剰余金": (RE,), "払込資本": PAID,
              "現金及び預金": (CASH,)}
# 色: dataviz の参照パレットの検証済みの枠 + 中立の灰。層は紫の明度の段階(浅い → 深い)。
C_GEN, C_SAFE, C_ROUGH, C_STAG = "#6a4ce2", "#00a888", "#f47230", "#4d4d4d"
C_LOAD = "#1f2a5c"
STRATA = ("非債務超過", "浅い債務超過", "深い債務超過")
C_STRATA = {"非債務超過": "#b3a5f3", "浅い債務超過": "#7a5ee6", "深い債務超過": "#2e1a87"}
M_STRATA = {"非債務超過": "o", "浅い債務超過": "s", "深い債務超過": "D"}
EN_STRATA = {"非債務超過": "Not insolvent (NA ≥ 0)",
             "浅い債務超過": "Shallow insolvency (−20% ≤ NA < 0)",
             "深い債務超過": "Deep insolvency (NA < −20%)"}
EN = {"__OTHER__jppfs_cor_Assets": "Other assets", "inventories": "Inventories",
      "receivables_trade": "Trade receivables", CASH: "Cash & deposits",
      "jppfs_cor_OtherCA": "Other current assets",
      "allowance_doubtful_current": "Allowance (current)",
      "__OTHER__jppfs_cor_CurrentAssets": "Other CA (residual)",
      "jppfs_cor_PropertyPlantAndEquipment": "PP&E",
      "jppfs_cor_IntangibleAssets": "Intangibles",
      "jppfs_cor_InvestmentsAndOtherAssets": "Investments & other",
      "allowance_doubtful_noncurrent": "Allowance (noncurrent)",
      "__OTHER__jppfs_cor_NoncurrentAssets": "Other NCA (residual)",
      "short_term_loans": "Short-term loans",
      "jppfs_cor_IncomeTaxesPayable": "Income taxes payable",
      "jppfs_cor_OtherCL": "Other current liabilities", "payables_trade": "Trade payables",
      "accounts_payable_other": "Accounts payable-other", "bonds_current": "Bonds (current)",
      "__OTHER__jppfs_cor_CurrentLiabilities": "Other CL (residual)",
      "__OTHER__jppfs_cor_Liabilities": "Other liabilities",
      "long_term_loans": "Long-term loans", "bonds_noncurrent": "Bonds",
      "__OTHER__jppfs_cor_NoncurrentLiabilities": "Other NCL (residual)",
      "non_controlling_interests": "Non-controlling interests",
      "__OTHER__jppfs_cor_NetAssets": "Other net assets", RE: "Retained earnings",
      "jppfs_cor_CapitalStock": "Capital stock", "jppfs_cor_CapitalSurplus": "Capital surplus",
      "jppfs_cor_TreasuryStock": "Treasury stock",
      "__OTHER__jppfs_cor_ShareholdersEquity": "Other SH equity",
      "valuation_difference_securities": "Valuation diff. securities",
      "__OTHER__jppfs_cor_ValuationAndTranslationAdjustments": "Other valuation adj."}


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    out: np.ndarray = (a * b).sum(axis=-1) / np.where(na * nb > 0, na * nb, np.nan)
    return out


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.degrees(np.arccos(np.clip(cosine(a, b), -1.0, 1.0)))
    return out


def svd_oriented(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """中心化しない SVD。各軸は Σᵢ Mᵢ v_k ≥ 0 の向き(criteria §3.1)。特異値と V(列 = 軸)。"""
    _u, s, vt = np.linalg.svd(m, full_matrices=False)
    v = vt.T.copy()
    sgn = np.sign((m @ v).sum(axis=0))
    sgn[sgn == 0] = 1.0
    out_v: np.ndarray = v * sgn
    return s, out_v


def boot_ci(vals: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    bs = [np.median(rng.choice(vals, len(vals))) for _ in range(B_BOOT)]
    lo, hi = np.quantile(bs, (0.025, 0.975))
    return float(lo), float(hi)


@dataclass
class Data:
    names: tuple[str, ...]
    idx: dict[str, int]
    members: dict[str, np.ndarray]
    ja: dict[str, str]
    sigma: np.ndarray
    bx0: np.ndarray  # バックテストの始点(構成)
    bx1: np.ndarray  # 実績(構成)
    by: np.ndarray  # 生成(始点の総資産比の水準)
    rec: np.ndarray
    stag: np.ndarray
    safe: np.ndarray
    rough: np.ndarray
    tx0: np.ndarray  # 2024 年度の対象の始点(構成)
    ty: np.ndarray  # 生成(水準)
    tstrat: np.ndarray
    tpaid_up: np.ndarray  # ④(Δ払込資本 ≥ 0.01、水準)
    xh: np.ndarray  # 健全企業(class 0)
    notes: list[str]
    codes: list[str]  # バックテストの企業コード(行の並び)


def load() -> Data:  # noqa: PLR0915
    spec = load_canonical_spec(Path("conf/accounts/core.yaml"))
    names = state_vector_names(spec, include_subtotals=False)
    idx = {n: i for i, n in enumerate(names)}
    members = subtotal_members(spec, names)
    a_coef, na_coef = members["jppfs_cor_Assets"], members["jppfs_cor_NetAssets"]
    ja: dict[str, str] = yaml.safe_load(
        Path("conf/accounts/labels_ja.yaml").read_text(encoding="utf-8"))["accounts"]
    setup_excl(names)
    x, lab, _docs, _ = load_tilde(names)
    xh = x[lab == 0]
    tj = json.loads((D83 / "theta.json").read_text(encoding="utf-8"))
    sigma = np.array(tj["sigma"], dtype=float)
    sd = pd.read_csv("results/stage59/pooled_sd.csv").set_index("account").reindex(names)
    if not np.allclose(sigma, np.maximum(sd["sigma_1"].to_numpy(float), 1e-3)):
        raise ValueError("theta.json の sigma が max(sigma_1, 1e-3) と一致しない")
    notes: list[str] = []
    # バックテスト
    base = pd.concat([pd.read_parquet(D85 / f"bt_gen_{g}_KDE0p.parquet")
                      for g in (*FOLDS, "c2rec", "stag")], ignore_index=True)
    codes = [str(c) for c in base["code"]]
    bx0, bx1, bta, ok = comps(codes, names)
    if ok != codes:
        raise ValueError("企業の並びが一致しない")
    if not np.allclose(base[[f"x0_{n}" for n in names]].to_numpy(float), bx0, atol=1e-9):
        raise ValueError("始点が一致しない")
    by = base[[f"y_{n}" for n in names]].to_numpy(float)
    notes.append("バックテストの QP の状態: " + "、".join(
        f"{k} {v}" for k, v in base["status"].value_counts().items()))
    stag = (base["group"] == "stag").to_numpy()
    rec = ~stag
    bx1_lv = bx1 * (bta[:, 1] / bta[:, 0])[:, None]
    fl = np.column_stack([evaluate_checks(bx0, bx1_lv, spec, names),
                          evaluate_extra_checks(bx1_lv, bx0, spec, names)]).any(axis=1)
    safe, rough = rec & ~fl, rec & fl
    if (rec.sum(), stag.sum(), safe.sum(), rough.sum()) != (72, 103, 51, 21):
        raise ValueError(f"群の社数が仕様と違う: {rec.sum()} {stag.sum()} "
                         f"{safe.sum()} {rough.sum()}")
    vg = np.column_stack([evaluate_checks(bx0, by, spec, names),
                          evaluate_extra_checks(by, bx0, spec, names)]).any(axis=1)
    # 2024 年度の対象
    e51._GEN = TEST_GEN[0]
    g = e51.load_gen("c2", TEST_GEN[1])
    g = g[g["seed"] == 0]
    if EXCLUDE not in set(g["docID"].astype(str)):
        raise ValueError("極楽湯 HD が生成にない")
    g = g[g["docID"].astype(str) != EXCLUDE]
    if len(g) != 54:
        raise ValueError(f"2024 年度の対象が 54 社でない: {len(g)}")
    tx0 = g[[f"x0_{n}" for n in names]].to_numpy(float)
    ty = g[[f"x1_{n}" for n in names]].to_numpy(float)
    if not np.allclose(tx0 @ a_coef, 1.0, atol=1e-6):
        raise ValueError("2024 年度の始点が構成でない")
    vt_ = np.column_stack([evaluate_checks(tx0, ty, spec, names),
                           evaluate_extra_checks(ty, tx0, spec, names)]).any(axis=1)
    notes.append(f"15 項目のチェックの違反: バックテストの生成 {int(vg.sum())} / {len(vg)} 社、"
                 f"2024 年度の対象の生成 {int(vt_.sum())} / {len(vt_)} 社。")
    na0 = tx0 @ na_coef
    tstrat = np.where(na0 < DEEP, STRATA[2], np.where(na0 < 0, STRATA[1], STRATA[0]))
    tpaid_up = sum((ty - tx0)[:, idx[n]] for n in PAID) >= TAU
    return Data(names, idx, members, ja, sigma, bx0, bx1, by, rec, stag, safe, rough, tx0, ty,
                tstrat, np.asarray(tpaid_up), xh, notes, codes)


def comp(y: np.ndarray, a_coef: np.ndarray) -> np.ndarray:
    out: np.ndarray = y / (y @ a_coef)[:, None]
    return out


def main() -> None:  # noqa: PLR0915
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    a_coef = d.members["jppfs_cor_Assets"]
    lna_coef = d.members["jppfs_cor_Liabilities"] + d.members["jppfs_cor_NetAssets"]
    dr = d.bx1 - d.bx0
    dg = comp(d.by, a_coef) - d.bx0
    dt = comp(d.ty, a_coef) - d.tx0
    zr, zg, zt = dr / d.sigma, dg / d.sigma, dt / d.sigma
    rec, stag, safe, rough = d.rec, d.stag, d.safe, d.rough
    m_main = np.vstack([zr[rec], zg[rec]])
    m_real = zr[rec]
    m_raw = np.vstack([dr[rec], dg[rec]])
    rep: list[str] = [
        "# ステージ88 報告: 変化ベクトルの原点保持 SVD のバイプロットと、財務比率の 2 軸の地図",
        "", "規則は `criteria_stage88.md`(コミット b704ad0、計算の前に記録)。"
        "数値は小数第 3 位、割合は % で小数第 1 位、角度は度で小数第 1 位。",
        "新しい生成はしていない(バックテストはステージ85、2024 年度の対象はステージ83 の生成)。"
        "`results/stage75`〜`stage87` は変更していない。", "",
        "<!-- 要約(手で書く) -->", "", "## 0. データ", "",
        f"- バックテスト: 回復群 {int(rec.sum())} 社(安全な回復 {int(safe.sum())}・"
        f"荒療治の回復 {int(rough.sum())})、滞留群 {int(stag.sum())} 社。",
        f"- 2024 年度の対象: class 2 の {len(d.tx0)} 社(極楽湯 HD を除外)。層: "
        + "、".join(f"{s} {int((d.tstrat == s).sum())} 社(④ {int(d.tpaid_up[d.tstrat == s].sum())})"
                   for s in STRATA) + "。",
        *[f"- {n}" for n in d.notes], ""]
    # ===================== タスク 1 =====================
    s_main, v_main = svd_oriented(m_main)
    s_real, v_real = svd_oriented(m_real)
    s_raw, v_raw = svd_oriented(m_raw)
    sv_rows = []
    for key, m, s in (("M(標準化、実績 72 + 生成 72)", m_main, s_main),
                      ("M_real(標準化、実績 72)", m_real, s_real),
                      ("M_raw(標準化なし、実績 72 + 生成 72)", m_raw, s_raw)):
        for r_, sv in enumerate(s):
            sv_rows.append({"matrix": key, "r": r_ + 1, "s": sv,
                            "cum": float((s[:r_ + 1] ** 2).sum() / (s ** 2).sum())})
        _ = m
    svdf = pd.DataFrame(sv_rows)
    svdf.to_csv(OUT / "svd_singular_values.csv", index=False, float_format="%.6g")
    ident = {k: (float(np.abs(v @ a_coef).max()), float(np.abs(v @ lna_coef).max()))
             for k, v in (("実績", dr), ("生成(バックテスト)", dg), ("生成(2024)", dt))}
    zero_cols = [d.ja.get(n, n) for j, n in enumerate(d.names) if np.abs(m_main[:, j]).max() == 0]
    # 恒等式の方向(標準化空間では σ ⊙ c)が M の零空間にあるか
    null_res = {k: float(np.linalg.norm(m_main @ (d.sigma * c)) / np.linalg.norm(d.sigma * c)
                         / np.linalg.norm(m_main))
                for k, c in (("資産", a_coef), ("負債 + 純資産", lna_coef))}
    rng = np.random.default_rng(0)
    nrec = int(rec.sum())
    zr_rec, zg_rec = zr[rec], zg[rec]
    angs = []
    for _ in range(B_SUB):
        ii = rng.integers(0, nrec, nrec)
        _s, vb = svd_oriented(np.vstack([zr_rec[ii], zg_rec[ii]]))
        angs.append(float(np.degrees(subspace_angles(v_main[:, :2], vb[:, :2]).max())))
    ang_main_real = np.degrees(subspace_angles(v_main[:, :2], v_real[:, :2]))
    rep += ["## タスク 1: 原点保持 SVD(中心化しない)", "", "### 1.1 ランクと寄与率", "",
            "| 行列 | 形 | 数値ランク | 最小の特異値 | 上位 5 つの特異値 | 累積寄与率 k = 1〜5 |",
            "|---|---|---:|---:|---|---|"]
    for key, m, s in (("M(標準化、実績 72 + 生成 72)", m_main, s_main),
                      ("M_real(標準化、実績 72)", m_real, s_real),
                      ("M_raw(標準化なし、実績 72 + 生成 72)", m_raw, s_raw)):
        cum = np.cumsum(s ** 2) / (s ** 2).sum()
        rep.append(f"| {key} | {m.shape[0]}×{m.shape[1]} | {np.linalg.matrix_rank(m)} "
                   f"| {s[-1]:.3g} | " + " / ".join(f"{v:.3f}" for v in s[:5])
                   + " | " + " / ".join(pct(v) for v in cum[:5]) + " |")
    rep += ["", "数値ランクは `numpy.linalg.matrix_rank` の既定の許容誤差"
            "(s_max · max(n, p) · ε)。32 個の特異値は `svd_singular_values.csv`。", "",
            "**ランク落ちの原因**(構成の 2 つの恒等式):",
            "、".join(f"{k} max|c_Aᵀ Δ| = {a:.2e}・max|c_(L+NA)ᵀ Δ| = {b:.2e}"
                     for k, (a, b) in ident.items()) + "。",
            "標準化空間での恒等式の方向 σ ⊙ c への M の射影の相対ノルム "
            "‖M(σ⊙c)‖ / (‖σ⊙c‖ ‖M‖_F): "
            + "、".join(f"{k} {v:.2e}" for k, v in null_res.items()) + "。",
            f"全行で 0 の列: {len(zero_cols)}"
            + (f"({'、'.join(zero_cols)})" if zero_cols else "") + "。", "",
            f"**安定性**: (s₂ − s₃) / s₂ = {f3((s_main[1] - s_main[2]) / s_main[1])}。"
            f"企業のブートストラップ({B_SUB} 回)の上位 2 軸の部分空間と元の部分空間の"
            f"最大主角度: 中央値 {np.median(angs):.1f}°、95% 点 {np.quantile(angs, 0.95):.1f}°。"
            f"M と M_real の上位 2 軸の主角度: "
            + " / ".join(f"{a:.1f}°" for a in ang_main_real) + "。", ""]
    # ローディング
    tables = []
    for key, v in (("M", v_main), ("M_real", v_real), ("M_raw", v_raw)):
        ln = np.linalg.norm(v[:, :2], axis=1)
        for j in np.argsort(-ln):
            tables.append({"basis": key, "account": d.ja.get(d.names[j], d.names[j]),
                           "name": d.names[j], "v1": v[j, 0], "v2": v[j, 1],
                           "c1": v[j, 0] ** 2, "c2": v[j, 1] ** 2, "norm2": ln[j]})
    ldf = pd.DataFrame(tables)
    ldf.to_csv(OUT / "svd_loadings.csv", index=False, float_format="%.4f")
    for key, title in (("M", "主の基底 M"), ("M_real", "比較の基底 M_real"),
                       ("M_raw", "標準化しない M_raw(参考)")):
        sub = ldf[ldf["basis"] == key].head(10 if key == "M" else 6)
        rep += [f"### 1.2 科目のローディング({title}、‖V_(a,1:2)‖ の上位 {len(sub)})", "",
                "| 科目 | V_a1 | V_a2 | SVD1 への寄与 | SVD2 への寄与 | 2 次元の長さ |",
                "|---|---:|---:|---:|---:|---:|"]
        for _, r_ in sub.iterrows():
            rep.append(f"| {r_['account']} | {f3(r_['v1'])} | {f3(r_['v2'])} | {pct(r_['c1'])} "
                       f"| {pct(r_['c2'])} | {f3(r_['norm2'])} |")
        rep.append("")
    # 群の平均の変化ベクトル
    groups: dict[str, np.ndarray] = {
        "生成 72(回復群の始点)": zg[rec], "安全な回復 51(実績)": zr[safe],
        "荒療治の回復 21(実績)": zr[rough], "滞留群 103(実績)": zr[stag],
        "参考: 生成(安全の始点 51)": zg[safe], "参考: 生成(荒療治の始点 21)": zg[rough],
        "参考: 生成(滞留群の始点 103)": zg[stag],
        "2024: 全 54(生成)": zt, **{f"2024: {s}(生成)": zt[d.tstrat == s] for s in STRATA}}
    gm_rows = []
    for basis, v in (("M", v_main), ("M_real", v_real)):
        for gk, z in groups.items():
            if basis == "M_real" and gk.startswith(("参考", "2024")):
                continue
            p = z @ v[:, :2]
            mu, mu32 = p.mean(axis=0), z.mean(axis=0)
            gm_rows.append({"basis": basis, "group": gk, "n": len(z),
                            "x": mu[0], "y": mu[1], "len2": float(np.linalg.norm(mu)),
                            "angle": float(np.degrees(np.arctan2(mu[1], mu[0]))),
                            "len32": float(np.linalg.norm(mu32)),
                            "share_mean": float(np.linalg.norm(mu) / np.linalg.norm(mu32)),
                            "energy_med": float(np.median((p ** 2).sum(axis=1)
                                                          / (z ** 2).sum(axis=1)))})
    gmdf = pd.DataFrame(gm_rows)
    gmdf.to_csv(OUT / "svd_group_means.csv", index=False, float_format="%.4f")
    rep += ["### 1.3 群の平均の変化ベクトル(2 次元)", "",
            "角度は SVD1 の正の向きから反時計回り(−180〜180°)。"
            "射影 / 32 次元 = 平均ベクトルの 2 次元の長さ / 32 次元の長さ。"
            "エネルギー = 企業ごとの ‖射影‖² / ‖Δ̃‖² の中央値(2 次元で表せる割合)。", "",
            "| 基底 | 群 | 社数 | SVD1 | SVD2 | 長さ | 角度 | 32 次元の長さ | 射影 / 32 次元 "
            "| エネルギー |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r_ in gmdf.iterrows():
        rep.append(f"| {r_['basis']} | {r_['group']} | {r_['n']} | {f3(r_['x'])} | {f3(r_['y'])} "
                   f"| {f3(r_['len2'])} | {r_['angle']:.1f}° | {f3(r_['len32'])} "
                   f"| {pct(r_['share_mean'])} | {pct(r_['energy_med'])} |")
    # 同じ始点のペア
    pg, pr = zg @ v_main[:, :2], zr @ v_main[:, :2]
    c2d, a2d, c32 = cosine(pg, pr), angle_deg(pg, pr), cosine(zg, zr)
    pair_rows = []
    for gk, m in (("回復群 72", rec), ("安全な回復 51", safe), ("荒療治の回復 21", rough)):
        pair_rows.append({"group": gk, "n": int(m.sum()), "cos2d_med": float(np.nanmedian(c2d[m])),
                          "angle2d_med": float(np.nanmedian(a2d[m])),
                          "cos2d_pos": float((c2d[m] > 0).mean()),
                          "cos32_med": float(np.nanmedian(c32[m]))})
    pdf_ = pd.DataFrame(pair_rows)
    pdf_.to_csv(OUT / "svd_pairs.csv", index=False, float_format="%.4f")
    rng = np.random.default_rng(0)
    cs_, cr_ = c2d[safe], c2d[rough]
    bs = [np.median(rng.choice(cs_, len(cs_))) - np.median(rng.choice(cr_, len(cr_)))
          for _ in range(B_BOOT)]
    ci = np.quantile(bs, (0.025, 0.975))
    rep += ["", "### 1.4 同じ始点のペア(生成 × 実績、主の基底の 2 次元)", "",
            "| 群 | 社数 | 2 次元のコサイン 中央値 | 正の割合 | 角度差 中央値 "
            "| 参考: 32 次元の標準化空間のコサイン 中央値 |", "|---|---:|---:|---:|---:|---:|"]
    for _, r_ in pdf_.iterrows():
        rep.append(f"| {r_['group']} | {r_['n']} | {f3(r_['cos2d_med'])} | {pct(r_['cos2d_pos'])} "
                   f"| {r_['angle2d_med']:.1f}° | {f3(r_['cos32_med'])} |")
    rep += ["", f"安全 − 荒療治の 2 次元のコサインの中央値の差 "
            f"{f3(np.median(cs_) - np.median(cr_))}(ブートストラップ 95% CI "
            f"[{f3(ci[0])}, {f3(ci[1])}])。", ""]
    # 仕様の見込み: 科目のグループ
    rep += ["### 1.5 科目のグループごとの平均の変化(32 次元で直接見る)", "",
            "Δ = 構成の差(総資産比のポイント)、Δ̃ = 標準化した変化のメンバーの和。"
            "2 次元の向き = メンバーの V_(a,1:2) の和"
            "(バイプロット上で、その科目のグループが増える向き)。",
            "", "| 科目のグループ | 2 次元の向き(SVD1, SVD2) | 生成 72 Δ / Δ̃ | 安全 51 Δ / Δ̃ "
            "| 荒療治 21 Δ / Δ̃ | 滞留 103 Δ / Δ̃ |", "|---|---|---|---|---|---|"]
    for gk, mem in ACC_GROUPS.items():
        jj = [d.idx[n] for n in mem]
        vv = v_main[jj, :2].sum(axis=0)
        cells = []
        for raw, z in ((dg[rec], zg[rec]), (dr[safe], zr[safe]), (dr[rough], zr[rough]),
                       (dr[stag], zr[stag])):
            cells.append(f"{f3(raw[:, jj].sum(axis=1).mean())} / {f3(z[:, jj].sum(axis=1).mean())}")
        rep.append(f"| {gk} | ({f3(vv[0])}, {f3(vv[1])}) | " + " | ".join(cells) + " |")
    rep.append("")
    draw_biplot(d, v_main, zg, zr, zt, "svd_change_biplot.png", "standardized Δ composition")
    rep += ["### 1.6 図 1", "", "![](svd_change_biplot.png)", "",
            "<!-- 図 1 の読み方(手で書く) -->",
            ""]
    rep += posthoc(d, dr, dg, dt, zr, zg, m_main, s_main, v_main, v_raw)
    # ===================== タスク 2 =====================
    rep += task2(d)
    # ===================== タスク 3 =====================
    rep += task3(d, zr, zg, zt)
    rep += ["## 考察", "", "<!-- 考察(手で書く) -->", ""]
    (OUT / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


def posthoc(d: Data, dr: np.ndarray, dg: np.ndarray, dt: np.ndarray,  # noqa: PLR0913, PLR0915
            zr: np.ndarray, zg: np.ndarray, m_main: np.ndarray, s_main: np.ndarray,
            v_main: np.ndarray, v_raw: np.ndarray) -> list[str]:
    """事後の検証(criteria に書いていない)。外れ値の寄与・標準化しない基底・重複する 3 社。"""
    rec, stag, safe, rough = d.rec, d.stag, d.safe, d.rough
    codes = np.array(d.codes)
    rec_codes = codes[rec]
    lines = ["### 1.7 事後の検証(計算の後に追加。criteria には書いていない)", "",
             "#### (1) 標準化した基底の軸を支配する企業", "",
             "M の行 i の軸 k への寄与 = (Mᵢ v_k)² / s_k²(144 行の和 = 100%)。", "",
             "| 軸 | 最大の行(企業・系列) | その行の寄与 | 上位 3 行の寄与 "
             "| その行で最大の科目(Δ / Δ̃) |",
             "|---|---|---:|---:|---|"]
    for k in (0, 1):
        share = (m_main @ v_main[:, k]) ** 2 / s_main[k] ** 2
        top = np.argsort(-share)[:3]
        i = int(top[0])
        who = "実績" if i < len(rec_codes) else "生成"
        code = rec_codes[i % len(rec_codes)]
        raw = (dr[rec] if who == "実績" else dg[rec])[i % len(rec_codes)]
        jmax = int(np.argmax(np.abs(m_main[i])))
        lines.append(f"| SVD{k + 1} | {code}・{who} | {pct(share[i])} | {pct(share[top].sum())} "
                     f"| {d.ja.get(d.names[jmax], d.names[jmax])}({f3(raw[jmax])} / "
                     f"{f3(m_main[i, jmax])}) |")
    zb = d.idx["bonds_current"]
    big = np.abs(zr[:, zb]) > 3
    lines += ["", f"1 年内償還予定社債の σ = {d.sigma[zb]:.4f}。実績の |Δ̃| > 3 は回復群 "
              f"{int((big & rec).sum())} 社・滞留群 {int((big & stag).sum())} 社"
              f"(全行の最大 |Δ̃| = {np.abs(zr[:, zb]).max():.1f})。", ""]
    # (2) 標準化しない基底
    rng = np.random.default_rng(0)
    nrec = int(rec.sum())
    dr_rec, dg_rec = dr[rec], dg[rec]
    angs = []
    for _ in range(B_SUB):
        ii = rng.integers(0, nrec, nrec)
        _s, vb = svd_oriented(np.vstack([dr_rec[ii], dg_rec[ii]]))
        angs.append(float(np.degrees(subspace_angles(v_raw[:, :2], vb[:, :2]).max())))
    s_raw, _v = svd_oriented(np.vstack([dr_rec, dg_rec]))
    lines += ["#### (2) 標準化しない基底 M_raw での同じ指標", "",
              "criteria では、M_raw は寄与率と主要な軸だけの参考だった。"
              "下の指標と図は事後に追加した。",
              f"(s₂ − s₃) / s₂ = {f3((s_raw[1] - s_raw[2]) / s_raw[1])}。"
              f"企業のブートストラップ({B_SUB} 回、rng 0)の最大主角度: "
              f"中央値 {np.median(angs):.1f}°、95% 点 {np.quantile(angs, 0.95):.1f}°。", "",
              "| 群 | 社数 | SVD1 | SVD2 | 長さ | 角度 | 射影 / 32 次元 | エネルギー |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    groups = {"生成 72(回復群の始点)": dg[rec], "安全な回復 51(実績)": dr[safe],
              "荒療治の回復 21(実績)": dr[rough], "滞留群 103(実績)": dr[stag],
              "参考: 生成(滞留群の始点 103)": dg[stag], "2024: 全 54(生成)": dt,
              **{f"2024: {s}(生成)": dt[d.tstrat == s] for s in STRATA}}
    rows = []
    for gk, z in groups.items():
        p = z @ v_raw[:, :2]
        mu = p.mean(axis=0)
        r_ = {"basis": "M_raw", "group": gk, "n": len(z), "x": mu[0], "y": mu[1],
              "len2": float(np.linalg.norm(mu)),
              "angle": float(np.degrees(np.arctan2(mu[1], mu[0]))),
              "share_mean": float(np.linalg.norm(mu) / np.linalg.norm(z.mean(axis=0))),
              "energy_med": float(np.median((p ** 2).sum(axis=1) / (z ** 2).sum(axis=1)))}
        rows.append(r_)
        lines.append(f"| {gk} | {len(z)} | {f3(mu[0])} | {f3(mu[1])} | {f3(r_['len2'])} "
                     f"| {r_['angle']:.1f}° | {pct(r_['share_mean'])} | {pct(r_['energy_med'])} |")
    pd.DataFrame(rows).to_csv(OUT / "posthoc_raw_group_means.csv", index=False,
                              float_format="%.4f")
    pg, pr = dg @ v_raw[:, :2], dr @ v_raw[:, :2]
    c2d, a2d, c32 = cosine(pg, pr), angle_deg(pg, pr), cosine(dg, dr)
    lines += ["", "| 群 | 社数 | 2 次元のコサイン 中央値 | 角度差 中央値 "
              "| 32 次元のコサイン(標準化なし)中央値 |",
              "|---|---:|---:|---:|---:|"]
    for gk, m in (("回復群 72", rec), ("安全な回復 51", safe), ("荒療治の回復 21", rough)):
        lines.append(f"| {gk} | {int(m.sum())} | {f3(np.nanmedian(c2d[m]))} "
                     f"| {np.nanmedian(a2d[m]):.1f}° | {f3(np.nanmedian(c32[m]))} |")
    lines += ["", "科目のグループの 2 次元の向き(M_raw、メンバーの V_(a,1:2) の和): "
              + "、".join(f"{gk} ({f3(v_raw[[d.idx[n] for n in mem], 0].sum())}, "
                         f"{f3(v_raw[[d.idx[n] for n in mem], 1].sum())})"
                         for gk, mem in ACC_GROUPS.items()) + "。", "",
              "2024 年度の対象の層ごとの、科目のグループの平均の変化 Δ(構成の差、32 次元):", "",
              "| 科目のグループ | " + " | ".join(STRATA) + " |", "|---|---:|---:|---:|"]
    for gk, mem in ACC_GROUPS.items():
        jj = [d.idx[n] for n in mem]
        lines.append(f"| {gk} | " + " | ".join(
            f3(dt[d.tstrat == s_][:, jj].sum(axis=1).mean()) for s_ in STRATA) + " |")
    lines += ["", "![](svd_change_biplot_raw.png)", ""]
    draw_biplot(d, v_raw, dg, dr, dt, "svd_change_biplot_raw.png",
                "unstandardized Δ composition (post hoc)")
    # (3) 回復群と滞留群の両方に入る 3 社
    dup = stag & np.isin(codes, rec_codes)
    stag2 = stag & ~dup
    lines += ["#### (3) 回復群と滞留群の両方に入る企業", "",
              f"滞留群 103 社のうち {int(dup.sum())} 社({'・'.join(codes[dup])})は、"
              "class 2 → 回復の 15 社"
              "(ステージ55 の定義は class 2 → class 1 を含む)にも入っている"
              "(ステージ82 の滞留群は 2022・2024 とも class 1・2)。"
              "ステージ82・83・85 の滞留群も同じ定義。"
              "PLS では、同じ Δ̃ が 1 と 0 の両方のラベルで入っている。", ""]
    mu_s, mu_s2 = zr[stag] @ v_main[:, :2], zr[stag2] @ v_main[:, :2]
    a_s, a_s2 = mu_s.mean(axis=0), mu_s2.mean(axis=0)
    lines.append(f"滞留群の平均ベクトル(主の基底): 103 社 ({f3(a_s[0])}, {f3(a_s[1])})、"
                 f"3 社を除く {int(stag2.sum())} 社 ({f3(a_s2[0])}, {f3(a_s2[1])})。")
    keep = rec | stag2
    y = rec[keep].astype(float)
    pls = _pls(zr[keep], y)
    oof = np.zeros(len(y))
    zk = zr[keep]
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(zk, y):
        oof[te] = np.asarray(_pls(zk[tr], y[tr]).predict(zk[te])).ravel()
    def share_rec(z: np.ndarray) -> float:
        return float((np.asarray(pls.predict(z)).ravel() >= 0.5).mean())
    lines += [f"3 社を滞留群から除いた PLS: 5 fold の AUC {f3(roc_auc_score(y, oof))}、"
              f"正解率 {pct(((oof >= 0.5) == (y == 1)).mean())}(基準率 {pct(1 - y.mean())})、"
              f"生成 72 の回復の側(予測値 ≥ 0.5){pct(share_rec(zg[rec]))}、"
              f"対照の生成(滞留群の始点 {int(stag2.sum())}){pct(share_rec(zg[stag2]))}。",
              ""]
    return lines


def _arrow(ax: Axes, start: np.ndarray, end: np.ndarray, color: str, lw: float, ls: str,
           label: str | None = None, alpha: float = 1.0, head: float = 16.0) -> None:
    """線種つきの矢印(線は plot、頭は実線の annotate)。"""
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=lw, ls=ls, alpha=alpha,
            label=label, solid_capstyle="round", zorder=5)
    vec = end - start
    if np.linalg.norm(vec) == 0:
        return
    ax.annotate("", xy=(float(end[0]), float(end[1])),
                xytext=(float(end[0] - 0.02 * vec[0]), float(end[1] - 0.02 * vec[1])),
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "alpha": alpha,
                            "mutation_scale": head, "shrinkA": 0, "shrinkB": 0}, zorder=6)


def _range(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    lo = np.minimum(np.quantile(p, 0.01, axis=0), 0.0)
    hi = np.maximum(np.quantile(p, 0.99, axis=0), 0.0)
    pad = 0.06 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    out_n = int((~((p >= lo) & (p <= hi)).all(axis=1)).sum())
    return lo, hi, out_n


def _mean_scale(means: list[np.ndarray], half: float) -> float:
    longest = max(float(np.linalg.norm(m)) for m in means)
    return 1.0 if longest >= 0.3 * half else 0.6 * half / longest


def draw_biplot(d: Data, v: np.ndarray, zg: np.ndarray, zr: np.ndarray,  # noqa: PLR0913
                zt: np.ndarray, fname: str, space: str) -> None:
    """図 1(criteria §3.4)。事後の標準化しない版も同じ関数で描く。"""
    v2 = v[:, :2]
    rec, safe, rough, stag = d.rec, d.safe, d.rough, d.stag
    sets = (("Generated, main model (n=72)", zg[rec] @ v2, C_GEN, "-"),
            ("Real safe recovery, no violation (n=51)", zr[safe] @ v2, C_SAFE, "-"),
            ("Real rough recovery, with violation (n=21)", zr[rough] @ v2, C_ROUGH, "--"),
            ("Real stagnation (n=103)", zr[stag] @ v2, C_STAG, ":"))
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.6))
    ax = axes[0]
    allp = np.vstack([s[1] for s in sets])
    lo, hi, out_n = _range(allp)
    half = 0.5 * float(min(hi - lo))
    k = _mean_scale([s[1].mean(axis=0) for s in sets], half)
    for _lab, p, col, _ls in sets:
        ax.scatter(p[:, 0], p[:, 1], s=11, color=col, alpha=0.15, lw=0, zorder=2)
    ln = np.linalg.norm(v2, axis=1)
    top = np.argsort(-ln)[:8]
    c_load = 0.9 * half / float(ln[top].max())
    placed: list[tuple[float, float, str]] = []
    gap = 0.055 * float(hi[1] - lo[1])
    for j in top[np.argsort(-(v2[top, 1] * c_load))]:
        tip = v2[j] * c_load
        ax.annotate("", xy=(float(tip[0]), float(tip[1])), xytext=(0, 0),
                    arrowprops={"arrowstyle": "-|>", "color": C_LOAD, "lw": 0.9,
                                "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0}, zorder=3)
        u = tip / np.linalg.norm(tip)
        tx, ty = float(tip[0] + 0.03 * half * u[0]), float(tip[1] + 0.03 * half * u[1])
        ha = "left" if u[0] >= 0 else "right"
        # 同じ側の既存のラベルと縦に重なるときは下にずらす(上から順に置く)
        for px, py, pha in placed:
            if pha == ha and abs(py - ty) < gap and abs(px - tx) < 0.5 * half:
                ty = py - gap
        placed.append((tx, ty, ha))
        ax.text(tx, ty, EN[d.names[j]], fontsize=8, color=C_LOAD, zorder=7, ha=ha,
                va="center", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7,
                                   "pad": 0.5})
    for lab_, p, col, ls in sets:
        _arrow(ax, np.zeros(2), k * p.mean(axis=0), col, 3.0, ls, label=lab_)
    ax.plot([], [], color=C_LOAD, lw=0.9, label=f"Account loading V (×{c_load:.1f})")
    ax.axhline(0, color="#999999", lw=0.6, zorder=1)
    ax.axvline(0, color="#999999", lw=0.6, zorder=1)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"SVD 1 (uncentered, {space})")
    ax.set_ylabel("SVD 2")
    ax.set_title("(a) 2022→2024 backtest: group mean change vectors"
                 + (f" (means ×{k:.1f})" if k != 1 else ""), fontsize=10, loc="left")
    ax.text(0.99, 0.01, f"Dots: individual firms. {out_n} of {len(allp)} outside the "
            "1–99% range", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
            color="#444444")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    # (b)
    ax = axes[1]
    pt = zt @ v2
    lo, hi, out_n = _range(pt)
    half = 0.5 * float(min(hi - lo))
    means = [pt[d.tstrat == s].mean(axis=0) for s in STRATA]
    ref = (zg[rec] @ v2).mean(axis=0)
    k = _mean_scale([*means, ref], half)
    for s in STRATA:
        m = d.tstrat == s
        ax.scatter(pt[m, 0], pt[m, 1], s=22, color=C_STRATA[s], marker=M_STRATA[s], alpha=0.45,
                   lw=0, zorder=2)
    for s, mu in zip(STRATA, means, strict=True):
        _arrow(ax, np.zeros(2), k * mu, C_STRATA[s], 3.0, "-",
               label=f"{EN_STRATA[s]}, n={int((d.tstrat == s).sum())}")
    _arrow(ax, np.zeros(2), k * ref, "#9a9a9a", 1.4, "-",
           label="Reference: backtest generated mean (n=72)")
    ax.axhline(0, color="#999999", lw=0.6, zorder=1)
    ax.axvline(0, color="#999999", lw=0.6, zorder=1)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("SVD 1 (same basis as panel a)")
    ax.set_ylabel("SVD 2")
    ax.set_title("(b) 2024 class 2 test firms (n=54), generated by the main model"
                 + (f" (means ×{k:.1f})" if k != 1 else ""), fontsize=10, loc="left")
    ax.text(0.99, 0.01, f"{out_n} of {len(pt)} firms outside the 1–99% range",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#444444")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    fig.suptitle(f"Uncentered SVD biplot of balance-sheet change vectors, {space} (stage 88)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=300)
    plt.close(fig)


def task2(d: Data) -> list[str]:  # noqa: PLR0915
    """財務比率の 2 軸の地図(criteria §4)。"""
    m, idx = d.members, d.idx

    def er(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r, _ = ratios(v, m, idx)
        return r["自己資本比率"], r["ネット有利子負債/総資産"]
    e0b, n0b = er(d.bx0)
    e1r, n1r = er(d.bx1)
    e1g, n1g = er(d.by)
    e0t, n0t = er(d.tx0)
    e1t, n1t = er(d.ty)
    eh, nh = er(d.xh)
    safe, rough = d.safe, d.rough
    traj: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        "安全な回復 51(実績)": (e0b[safe], n0b[safe], e1r[safe], n1r[safe]),
        "安全の始点 51(生成)": (e0b[safe], n0b[safe], e1g[safe], n1g[safe]),
        "荒療治の回復 21(実績)": (e0b[rough], n0b[rough], e1r[rough], n1r[rough]),
        "荒療治の始点 21(生成)": (e0b[rough], n0b[rough], e1g[rough], n1g[rough]),
        "2024: 全 54(生成)": (e0t, n0t, e1t, n1t),
        **{f"2024: {s}(生成)": (e0t[d.tstrat == s], n0t[d.tstrat == s], e1t[d.tstrat == s],
                               n1t[d.tstrat == s]) for s in STRATA}}
    rows = []
    for gk, (a0, b0, a1, b1) in traj.items():
        rows.append({"group": gk, "n": len(a0),
                     "eq0_mean": a0.mean(), "eq0_med": np.median(a0),
                     "eq1_mean": a1.mean(), "eq1_med": np.median(a1),
                     "nd0_mean": b0.mean(), "nd0_med": np.median(b0),
                     "nd1_mean": b1.mean(), "nd1_med": np.median(b1),
                     "quad0": float(((a0 >= 0.3) & (b0 <= 0)).mean()),
                     "quad1": float(((a1 >= 0.3) & (b1 <= 0)).mean()),
                     "eq30_1": float((a1 >= 0.3).mean())})
    gdf = pd.DataFrame(rows)
    gdf.to_csv(OUT / "ratio_map_groups.csv", index=False, float_format="%.4f")
    lines = ["## タスク 2: 財務比率の 2 軸の地図(射影なし)", "",
             "横軸 = 自己資本比率、縦軸 = ネット有利子負債 / 総資産。"
             "健全の象限 = 自己資本比率 ≥ 0.30 "
             "かつネット有利子負債 ≤ 0。", "",
             "| 群 | 社数 | 自己資本比率 始点 平均 / 中央値 | 終点 平均 / 中央値 "
             "| ネット有利子負債 始点 平均 / 中央値 | 終点 平均 / 中央値 | 健全の象限 始点 → 終点 "
             "| 自己資本比率 ≥ 0.30(終点) |", "|---|---:|---|---|---|---|---|---:|"]
    for _, r_ in gdf.iterrows():
        lines.append(f"| {r_['group']} | {r_['n']} | {f3(r_['eq0_mean'])} / {f3(r_['eq0_med'])} "
                     f"| {f3(r_['eq1_mean'])} / {f3(r_['eq1_med'])} "
                     f"| {f3(r_['nd0_mean'])} / {f3(r_['nd0_med'])} "
                     f"| {f3(r_['nd1_mean'])} / {f3(r_['nd1_med'])} "
                     f"| {pct(r_['quad0'])} → {pct(r_['quad1'])} | {pct(r_['eq30_1'])} |")
    lines += [f"| 参考: 健全企業(class 0) | {len(eh)} | — / {f3(np.median(eh))} | — "
              f"| — / {f3(np.median(nh))} | — | {pct(((eh >= 0.3) & (nh <= 0)).mean())} "
              f"| {pct((eh >= 0.3).mean())} |", ""]
    rng = np.random.default_rng(0)
    lines += ["ペアの比較(終点の差 = 生成 − 実績、同じ始点):", "",
              "| 群 | 比率 | 差の中央値 | ブートストラップ 95% CI | Wilcoxon p(参考) |",
              "|---|---|---:|---|---:|"]
    pair_rows = []
    for gk, msk in (("安全な回復 51", safe), ("荒療治の回復 21", rough)):
        for rk, gv, rv in (("自己資本比率", e1g, e1r), ("ネット有利子負債 / 総資産", n1g, n1r)):
            diff = gv[msk] - rv[msk]
            lo, hi = boot_ci(diff, rng)
            p = float(wilcoxon(diff).pvalue)
            pair_rows.append({"group": gk, "ratio": rk, "med": float(np.median(diff)),
                              "lo": lo, "hi": hi, "p": p})
            lines.append(f"| {gk} | {rk} | {f3(np.median(diff))} | [{f3(lo)}, {f3(hi)}] "
                         f"| {p:.3g} |")
    pd.DataFrame(pair_rows).to_csv(OUT / "ratio_map_pairs.csv", index=False, float_format="%.4f")
    clip_notes = draw_ratio_map(d, traj, eh, nh)
    lines += ["", "![](financial_ratio_trajectory_map.png)", ""]
    if clip_notes:
        lines += ["重心が表示範囲の外: " + "、".join(clip_notes) + "。", ""]
    lines += ["<!-- 図 2 の読み方(手で書く) -->", ""]
    return lines


def _outside(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out: np.ndarray = (a < EQ_LIM[0]) | (a > EQ_LIM[1]) | (b < ND_LIM[0]) | (b > ND_LIM[1])
    return out


def _clip_seg(p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    lo, hi = np.array([EQ_LIM[0], ND_LIM[0]]), np.array([EQ_LIM[1], ND_LIM[1]])
    return np.clip(p0, lo, hi), np.clip(p1, lo, hi), bool(
        ((p0 < lo) | (p0 > hi) | (p1 < lo) | (p1 > hi)).any())


def draw_ratio_map(d: Data, traj: Mapping[str, tuple[np.ndarray, ...]], eh: np.ndarray,
                   nh: np.ndarray) -> list[str]:
    """図 2(criteria §4)。重心が範囲外になった群の名前を返す。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.8))
    ok = np.isfinite(eh) & np.isfinite(nh)
    kde = gaussian_kde(np.vstack([eh[ok], nh[ok]]))
    dens_pts = kde(np.vstack([eh[ok], nh[ok]]))
    lev = np.quantile(dens_pts, (0.10, 0.50))
    gx, gy = np.meshgrid(np.linspace(*EQ_LIM, 220), np.linspace(*ND_LIM, 260))
    gz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    clip: list[str] = []

    def background(ax: Axes) -> None:
        ax.scatter(eh, nh, s=2, color="#c8c8c8", alpha=0.35, lw=0, zorder=1)
        ax.contour(gx, gy, gz, levels=sorted(lev), colors=["#9a9a9a", "#6f6f6f"],
                   linewidths=[0.8, 1.0], zorder=2)
        ax.axvline(0.3, color="#888888", lw=0.8, ls="--", zorder=2)
        ax.axhline(0.0, color="#888888", lw=0.8, ls="--", zorder=2)
        ax.set_xlim(*EQ_LIM)
        ax.set_ylim(*ND_LIM)
        ax.set_xlabel("Equity ratio (net assets / total assets)")
        ax.set_ylabel("Net interest-bearing debt / total assets")
        ax.plot([], [], color="#6f6f6f", lw=1.0,
                label="Healthy firms (class 0, n=3,768): 50% / 90% HDR")

    def centroid(ax: Axes, key: str, col: str, lw: float, ls: str, label: str) -> None:
        a0, b0, a1, b1 = traj[key]
        p0, p1 = np.array([a0.mean(), b0.mean()]), np.array([a1.mean(), b1.mean()])
        q0, q1, was = _clip_seg(p0, p1)
        _arrow(ax, q0, q1, col, lw, ls, label=label, head=18)
        if was:
            clip.append(key)
            # 枠で切った始点は白抜きの印と注記で示す(枠の角から出発したように見せない)
            ax.scatter([q0[0]], [q0[1]], s=70, facecolor="white", edgecolor=col, lw=1.8,
                       marker="o", zorder=8)
            ax.annotate(f"start centroid ({p0[0]:.2f}, {p0[1]:.2f})\noutside the frame; "
                        "arrow clipped", xy=(float(q0[0]), float(q0[1])),
                        xytext=(float(q0[0]) + 0.05, float(q0[1]) - 0.12), fontsize=7.5,
                        color="#333333", zorder=9,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        else:
            ax.scatter([q0[0]], [q0[1]], s=40, color=col, edgecolor="white", lw=1.2, zorder=7)

    def thin(ax: Axes, key: str, col: str, ls: str, alpha: float) -> None:
        a0, b0, a1, b1 = traj[key]
        for i in range(len(a0)):
            ax.annotate("", xy=(float(a1[i]), float(b1[i])), xytext=(float(a0[i]), float(b0[i])),
                        arrowprops={"arrowstyle": "-|>", "color": col, "lw": 0.7, "ls": ls,
                                    "alpha": alpha, "mutation_scale": 7, "shrinkA": 0,
                                    "shrinkB": 0}, zorder=3)

    def outside_note(ax: Axes, keys: list[str]) -> None:
        txt = []
        for key in keys:
            a0, b0, a1, b1 = traj[key]
            n_out = int((_outside(a0, b0) | _outside(a1, b1)).sum())
            txt.append(f"{EN_KEY[key]}: {n_out} of {len(a0)}")
        ax.text(0.0, -0.085, "Firms with start or end outside the frame — " + "; ".join(txt),
                transform=ax.transAxes, ha="left", va="top", fontsize=7, color="#444444")
    ax = axes[0]
    background(ax)
    thin(ax, "安全な回復 51(実績)", C_SAFE, "-", 0.28)
    thin(ax, "安全の始点 51(生成)", C_GEN, "-", 0.28)
    centroid(ax, "安全な回復 51(実績)", C_SAFE, 3.2, "-", "Real safe recovery (n=51): centroid")
    centroid(ax, "安全の始点 51(生成)", C_GEN, 3.2, "-",
             "Generated from the same starts (n=51): centroid")
    ax.set_title("(a) Same start, 2022→2024: real safe recovery vs main model", fontsize=10,
                 loc="left")
    outside_note(ax, ["安全な回復 51(実績)", "安全の始点 51(生成)"])
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    ax = axes[1]
    background(ax)
    thin(ax, "荒療治の回復 21(実績)", C_ROUGH, "--", 0.4)
    centroid(ax, "荒療治の回復 21(実績)", C_ROUGH, 3.0, "--",
             "Real rough recovery (n=21): centroid")
    centroid(ax, "荒療治の始点 21(生成)", C_GEN, 1.4, "-",
             "Reference: generated from the rough starts (n=21)")
    for s in STRATA:
        key = f"2024: {s}(生成)"
        centroid(ax, key, C_STRATA[s], 3.2, "-",
                 f"2024 test, {EN_STRATA[s]}, n={len(traj[key][0])}: start → generated")
    ax.set_title("(b) Rough recovery (2022→2024) and 2024 class 2 test firms by stratum",
                 fontsize=10, loc="left")
    outside_note(ax, ["荒療治の回復 21(実績)", "荒療治の始点 21(生成)",
                      *[f"2024: {s}(生成)" for s in STRATA]])
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    fig.suptitle("Financial-safety map: equity ratio × net debt ratio (no projection; stage 88)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "financial_ratio_trajectory_map.png", dpi=300)
    plt.close(fig)
    _ = d
    return clip


EN_KEY = {"安全な回復 51(実績)": "real safe", "安全の始点 51(生成)": "generated",
          "荒療治の回復 21(実績)": "real rough", "荒療治の始点 21(生成)": "generated (rough)",
          "2024: 非債務超過(生成)": "not insolvent", "2024: 浅い債務超過(生成)": "shallow",
          "2024: 深い債務超過(生成)": "deep"}


def _pls(x: np.ndarray, y: np.ndarray) -> PLSRegression:
    pls = PLSRegression(n_components=2, scale=False)
    with strict_sklearn_convergence():
        pls.fit(x, y)
    return pls


def task3(d: Data, zr: np.ndarray, zg: np.ndarray, zt: np.ndarray) -> list[str]:
    """PLS(2 成分、criteria §5)。"""
    rec, stag, safe, rough = d.rec, d.stag, d.safe, d.rough
    y = rec.astype(float)
    pls = _pls(zr, y)

    def rule(z: np.ndarray, model: PLSRegression, xr: np.ndarray, yr: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray]:
        pred = np.asarray(model.predict(z)).ravel() >= 0.5
        sc, st = np.asarray(model.transform(xr)), np.asarray(model.transform(z))
        cr, cs = sc[yr == 1].mean(axis=0), sc[yr == 0].mean(axis=0)
        near = np.linalg.norm(st - cr, axis=1) < np.linalg.norm(st - cs, axis=1)
        return pred, near
    fit_pred, fit_near = rule(zr, pls, zr, y)
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(zr, y):
        oof[te] = np.asarray(_pls(zr[tr], y[tr]).predict(zr[te])).ravel()
    rows = [{"item": "実データ: 当てはめた標本の正解率(予測値 ≥ 0.5)",
             "value": float((fit_pred == (y == 1)).mean())},
            {"item": "実データ: 当てはめた標本の正解率(重心の規則)",
             "value": float((fit_near == (y == 1)).mean())},
            {"item": "実データ: 5 fold 交差検証の正解率(予測値 ≥ 0.5)",
             "value": float(((oof >= 0.5) == (y == 1)).mean())},
            {"item": "実データ: 5 fold 交差検証の AUC", "value": float(roc_auc_score(y, oof))},
            {"item": "多数派の基準率(滞留 103 / 175)", "value": float(stag.mean())},
            {"item": "実データ: 回復群 72 の回復の側(当てはめた標本)",
             "value": float(fit_pred[rec].mean())},
            {"item": "実データ: 滞留群 103 の回復の側(当てはめた標本)",
             "value": float(fit_pred[stag].mean())}]
    for gk, msk in (("生成 72(回復群の始点)", rec), ("生成(安全の始点 51)", safe),
                    ("生成(荒療治の始点 21)", rough), ("対照: 生成(滞留群の始点 103)", stag)):
        p_, n_ = rule(zg[msk], pls, zr, y)
        rows += [{"item": f"{gk}: 回復の側(予測値 ≥ 0.5)", "value": float(p_.mean())},
                 {"item": f"{gk}: 回復の側(重心の規則)", "value": float(n_.mean())}]
    p_t, n_t = rule(zt, pls, zr, y)
    rows += [{"item": "事後: 2024 年度の対象 54 の生成: 回復の側(予測値 ≥ 0.5)",
              "value": float(p_t.mean())},
             {"item": "事後: 2024 年度の対象 54 の生成: 回復の側(重心の規則)",
              "value": float(n_t.mean())}]
    rng = np.random.default_rng(0)
    ir, is_ = np.flatnonzero(rec), np.flatnonzero(stag)
    zg72 = zg[rec]
    bs = []
    for _ in range(B_BOOT):
        ii = np.concatenate([rng.choice(ir, len(ir)), rng.choice(is_, len(is_))])
        mb = _pls(zr[ii], y[ii])
        bs.append(float((np.asarray(mb.predict(zg72)).ravel() >= 0.5).mean()))
    lo, hi = np.quantile(bs, (0.025, 0.975))
    sdf = pd.DataFrame(rows)
    sdf.to_csv(OUT / "pls_summary.csv", index=False, float_format="%.4f")
    w = pls.x_weights_[:, 0]
    top = np.argsort(-np.abs(w))[:8]
    lines = ["## タスク 3: PLS(2 成分、参考)", "",
             "説明変数 = 実際の標準化した変化 Δ̃(回復群 72 = 1、滞留群 103 = 0)。"
             "PLS は内部で中心化する。", "", "| 項目 | 値 |", "|---|---:|"]
    for _, r_ in sdf.iterrows():
        v = r_["value"]
        lines.append(f"| {r_['item']} | {f3(v) if 'AUC' in r_['item'] else pct(v)} |")
    lines += ["", f"生成 72 の回復の側の割合(予測値 ≥ 0.5)の 95% CI(企業を群の中で復元抽出し、"
              f"PLS を当てはめ直す、{B_BOOT} 回): [{pct(lo)}, {pct(hi)}]。", "",
              "第 1 成分の重み(`x_weights_[:, 0]`)の絶対値の上位 8 科目(正 = 回復の側に寄る向き"
              "とは限らない。符号は下の予測の係数と合わせて読む):", "",
              "| 科目 | 重み |", "|---|---:|"]
    for j in top:
        lines.append(f"| {d.ja.get(d.names[j], d.names[j])} | {f3(w[j])} |")
    coef = np.asarray(pls.coef_).ravel()
    topc = np.argsort(-np.abs(coef))[:8]
    lines += ["", "予測の係数(`coef_`、Δ̃ が 1 増えたときの予測値の変化)の絶対値の上位 8 科目"
              "(事後に追加):", "", "| 科目 | 係数 |", "|---|---:|"]
    for j in topc:
        lines.append(f"| {d.ja.get(d.names[j], d.names[j])} | {f3(coef[j])} |")
    lines.append("")
    return lines


if __name__ == "__main__":
    main()
