#!/usr/bin/env python
"""ステージ84: 着地点 ŷ_i の近傍の実在健全企業のプロファイルと、図 2 の企業の調査
(lightgbm・sklearn のプロセス)。

規則は ``results/stage84/criteria_stage84.md``。モデルは再学習・再生成しない
(ステージ82・83 の保存済みの生成と輸送計画を読む)。距離は対称化した ψ_KDE0(主)と L1(参考)。
終点は ŷ / A(ŷ) の構成で比べる。

出力: ``results/stage84/report.md``(事例の所見は手で書き足す欄を残す)と CSV。

    uv run python scripts/stage84_landing_profile.py
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path
from typing import Any

import evaluate_stage51 as e51
import numpy as np
import pandas as pd
import yaml
from stage76_feasibility_map import N_LAND, make_clf, mds_embed, mds_fit
from stage82_final import f3, pct, ratios
from tables_stage69 import INTERIM, setup_excl
from tilde_stage51 import load_tilde

from fsgen.accounting.constraints import load_canonical_spec, state_vector_names
from fsgen.accounting.plausibility import subtotal_members
from fsgen.evaluation.classifiers import strict_sklearn_convergence
from fsgen.models.industry import load_industry_config

OUT = Path("results/stage84")
D83, D82 = INTERIM / "stage83", INTERIM / "stage82"
MAIN_TAG = "KDE0p_prop_base_t123"
FOLDS = ("f0", "f1", "f2", "f3", "f4")
ASSETS = ("jppfs_cor_PropertyPlantAndEquipment", "jppfs_cor_IntangibleAssets", "inventories",
          "receivables_trade", "jppfs_cor_InvestmentsAndOtherAssets")
DEBT = ("short_term_loans", "long_term_loans", "bonds_current", "bonds_noncurrent")
ANAP = "S100UUP0"
RATIO_NAMES = ("自己資本比率", "流動比率", "固定長期適合率", "ネット有利子負債/総資産",
               "運転資本/総資産")
FIG2_BOX = ((-1.5, -0.5), (-26.0, -18.0))


def main() -> None:  # noqa: PLR0915
    OUT.mkdir(parents=True, exist_ok=True)
    spec = load_canonical_spec(Path("conf/accounts/core.yaml"))
    names = state_vector_names(spec, include_subtotals=False)
    idx = {n: i for i, n in enumerate(names)}
    members = subtotal_members(spec, names)
    ja: dict[str, str] = yaml.safe_load(
        Path("conf/accounts/labels_ja.yaml").read_text(encoding="utf-8"))["accounts"]
    setup_excl(names)
    x, lab, docs, _ = load_tilde(names)
    docs_a = np.array(docs)
    healthy = lab == 0
    xh, hdocs = x[healthy], docs_a[healthy]
    agg = pd.read_csv("data/interim/values/aggregated_core.csv", dtype={"docID": str})
    code_of = agg.drop_duplicates("docID").set_index("docID")["edinetCode"].astype(str)
    filer = pd.read_csv("data/interim/labels/labels.csv", dtype={"docID": str}).drop_duplicates(
        "docID").set_index("docID")["filerName"]
    ind = load_industry_config(Path("conf/accounts/industry.yaml"))
    hcodes = np.array([code_of.get(d, "") for d in hdocs])
    h33 = np.array(ind.labels(list(hcodes)))
    hco = np.array(ind.labels(list(hcodes), "coarse"))
    tj = json.loads((D83 / "theta.json").read_text(encoding="utf-8"))
    th = np.array(tj["configs"]["full"]["KDE0"]["theta"], dtype=float)
    th[:, idx["jppfs_cor_RetainedEarnings"]] = 0.0
    wsym = 0.5 * (th[0] + th[1])

    def dist(p: np.ndarray, metric: str = "psi") -> np.ndarray:
        """p (n, D) から健全企業全体への距離 (n, M)。"""
        w = wsym if metric == "psi" else np.ones(len(names))
        out = np.empty((len(p), len(xh)))
        for s in range(0, len(p), 100):
            out[s:s + 100] = (np.abs(p[s:s + 100, None, :] - xh[None, :, :]) * w).sum(axis=2)
        return out

    def share(y: np.ndarray) -> np.ndarray:
        out: np.ndarray = y / (y @ members["jppfs_cor_Assets"])[:, None]
        return out

    def load(gen: Path, cls: str, tag: str) -> tuple[list[str], np.ndarray, np.ndarray]:
        e51._GEN = gen
        g = e51.load_gen(cls, tag)
        g = g[g["seed"] == 0]
        return ([str(d) for d in g["docID"]], g[[f"x0_{n}" for n in names]].to_numpy(float),
                share(g[[f"x1_{n}" for n in names]].to_numpy(float)))
    # 健全企業どうしの最近傍(自社を除く)
    dh = dist(xh)
    print(f"  健全企業 {len(xh)} 件", flush=True)
    dh[hcodes[:, None] == hcodes[None, :]] = np.inf
    nn_h = dh.min(axis=1)
    hq = {"median": float(np.median(nn_h)), "q1": float(np.quantile(nn_h, 0.25)),
          "q3": float(np.quantile(nn_h, 0.75)), "r90": float(np.quantile(nn_h, 0.9))}
    del dh
    # 健全企業の中央値の近傍(全社共通の比較の基準)
    med_top5 = np.argsort(dist(np.median(xh, axis=0)[None, :])[0])[:5]
    ind_count33 = pd.Series(h33).value_counts()
    ind_countco = pd.Series(hco).value_counts()
    m_h = len(xh)

    def top5_rand(n_g: int) -> float:
        return 1.0 - comb(m_h - n_g, 5) / comb(m_h, 5)

    def match_stats(ydocs: list[str], yy: np.ndarray, plan: np.lib.npyio.NpzFile | None
                    ) -> pd.DataFrame:
        """企業ごとの近傍・業種の一致・重複(主の距離)。"""
        codes = [code_of.get(d, "") for d in ydocs]
        d = dist(yy)
        d[np.array(codes)[:, None] == hcodes[None, :]] = np.inf
        top = np.argsort(d, axis=1)[:, :5]
        d1 = dist(yy, "l1")
        d1[np.array(codes)[:, None] == hcodes[None, :]] = np.inf
        rows = []
        prow: dict[str, int] = {}
        if plan is not None:
            prow = {str(v): i for i, v in enumerate(plan["source_docs"])}
        for i, doc in enumerate(ydocs):
            i33, ico = ind.labels([codes[i]])[0], ind.labels([codes[i]], "coarse")[0]
            r: dict[str, Any] = {"docID": doc, "code": codes[i], "ind33": i33, "indco": ico,
                                 "d1": float(d[i, top[i, 0]]), "d1_l1": float(d1[i].min()),
                                 "nn1": int(top[i, 0]), "nn2": int(top[i, 1]),
                                 "nn3": int(top[i, 2]),
                                 "top1_33": h33[top[i, 0]] == i33, "top1_co": hco[top[i, 0]] == ico,
                                 "top5_33": bool((h33[top[i]] == i33).any()),
                                 "top5_co": bool((hco[top[i]] == ico).any()),
                                 "rand1_33": ind_count33.get(i33, 0) / m_h,
                                 "rand1_co": ind_countco.get(ico, 0) / m_h,
                                 "rand5_33": top5_rand(int(ind_count33.get(i33, 0))),
                                 "rand5_co": top5_rand(int(ind_countco.get(ico, 0))),
                                 "med1_33": h33[med_top5[0]] == i33,
                                 "med5_33": bool((h33[med_top5] == i33).any()),
                                 "med1_co": hco[med_top5[0]] == ico,
                                 "med5_co": bool((hco[med_top5] == ico).any())}
            if plan is not None and doc in prow:
                k = prow[doc]
                pi, pp = np.asarray(plan["idx"][k]), np.asarray(plan["pt"][k])
                ok = pp > 0
                pi, pp = pi[ok], pp[ok]
                r["ot_33"] = float(pp[h33[pi] == i33].sum())
                r["ot_co"] = float(pp[hco[pi] == ico].sum())
                ot5 = pi[np.argsort(-pp)][:5]
                r["overlap5"] = len(set(ot5.tolist()) & set(top[i].tolist())) / 5
            rows.append(r)
        return pd.DataFrame(rows)
    firms: dict[str, pd.DataFrame] = {}
    gens: dict[str, tuple[list[str], np.ndarray, np.ndarray]] = {}
    for cls in ("c2", "c1"):
        gd, x0, yy = load(D83 / "full" / "gen_full", cls, f"{MAIN_TAG}__l0.1")
        gens[cls] = (gd, x0, yy)
        plan = np.load(D83 / f"plan_{cls}_full_KDE0p_prop.npz", allow_pickle=True)
        f = match_stats(gd, yy, plan)
        s = match_stats(gd, x0, None)  # 始点そのものの近傍
        f["start_top1_33"], f["start_top5_33"] = s["top1_33"], s["top5_33"]
        f["start_top1_co"], f["start_top5_co"] = s["top1_co"], s["top5_co"]
        f["cls"] = cls
        firms[cls] = f
        print(f"  {cls}: {len(f)} 社", flush=True)
    pf = pd.concat(firms.values(), ignore_index=True)
    pf.to_csv(OUT / "p1_firms.csv", index=False, float_format="%.3f")
    # fold ごとの生成(主モデル・KDE0 base)
    sa = json.loads(Path("results/stage83/partA/summary.json").read_text(encoding="utf-8"))
    e1 = json.loads(Path("results/stage82/exp1/summary.json").read_text(encoding="utf-8"))
    frows = []
    for model, star, gdir, tag, pdir, pkey in (
            ("主モデル(fold の平均)", sa["res"]["KDE0(False・stage1_penalty)"]["star"],
             D83 / "a", MAIN_TAG, D83, "KDE0p_prop"),
            ("KDE0 base(fold の平均)", e1["res"]["KDE0"]["star"], D82 / "e1",
             "KDE0_prop_base_t123", D82, "KDE0_prop")):
        for cls in ("c2", "c1"):
            for fo in FOLDS:
                gd, _x0, yy = load(gdir / f"gen_{fo}", cls, f"{tag}__l{star[fo]:g}")
                plan = np.load(pdir / f"plan_{cls}_{fo}_{pkey}.npz", allow_pickle=True)
                m = match_stats(gd, yy, plan)
                frows.append({"model": model, "cls": cls, "fold": fo,
                              **{k: float(m[k].mean()) for k in
                                 ("top1_33", "top5_33", "ot_33", "top1_co", "top5_co", "ot_co",
                                  "d1")}})
            print(f"  {model} {cls}", flush=True)
    fm = pd.DataFrame(frows).groupby(["model", "cls"]).mean(numeric_only=True).reset_index()
    fm.to_csv(OUT / "p1_fold_models.csv", index=False, float_format="%.3f")
    # 業種の一致の表
    irows = []
    for cls in ("c2", "c1"):
        f = firms[cls]
        for lvl, sfx in (("33 業種", "33"), ("大分類", "co")):
            base = {"cls": cls, "level": lvl}
            irows += [
                {**base, "model": "主モデル(単一の生成、ŷ の近傍)", "top1": f[f"top1_{sfx}"].mean(),
                 "top5": f[f"top5_{sfx}"].mean(), "ot": f[f"ot_{sfx}"].mean()},
                {**base, "model": "始点 x_i の近傍", "top1": f[f"start_top1_{sfx}"].mean(),
                 "top5": f[f"start_top5_{sfx}"].mean(), "ot": np.nan},
                {**base, "model": "ランダム(期待値)", "top1": f[f"rand1_{sfx}"].mean(),
                 "top5": f[f"rand5_{sfx}"].mean(), "ot": np.nan},
                {**base, "model": "健全企業の中央値の近傍", "top1": f[f"med1_{sfx}"].mean(),
                 "top5": f[f"med5_{sfx}"].mean(), "ot": np.nan}]
            for _, r in fm[fm["cls"] == cls].iterrows():
                irows.append({**base, "model": r["model"], "top1": r[f"top1_{sfx}"],
                              "top5": r[f"top5_{sfx}"], "ot": r[f"ot_{sfx}"]})
    it = pd.DataFrame(irows)
    it.to_csv(OUT / "p1_industry.csv", index=False, float_format="%.3f")
    # 事業構造の保持
    srows = []
    for cls in ("c2", "c1"):
        gd, x0, yy = gens[cls]
        f = firms[cls]
        yn = xh[f["nn1"].to_numpy()]
        for a in ASSETS:
            j = idx[a]
            srows.append({"cls": cls, "account": ja.get(a, a),
                          "corr_x_nn": float(np.corrcoef(x0[:, j], yn[:, j])[0, 1]),
                          "mae_x_nn": float(np.abs(x0[:, j] - yn[:, j]).mean()),
                          "corr_x_y": float(np.corrcoef(x0[:, j], yy[:, j])[0, 1]),
                          "mae_x_y": float(np.abs(x0[:, j] - yy[:, j]).mean()),
                          "mae_x_random": float(np.abs(x0[:, j][:, None] - xh[:, j][None, :])
                                                .mean())})
        eq = members["jppfs_cor_NetAssets"]
        srows.append({"cls": cls, "account": "自己資本比率(参考)",
                      "corr_x_nn": float(np.corrcoef(x0 @ eq, yn @ eq)[0, 1]),
                      "mae_x_nn": float(np.median(yn @ eq) - np.median(x0 @ eq)),
                      "corr_x_y": float(np.median(x0 @ eq)), "mae_x_y": float(np.median(yn @ eq)),
                      "mae_x_random": np.nan})
    st = pd.DataFrame(srows)
    st.to_csv(OUT / "p1_structure.csv", index=False, float_format="%.3f")
    # 事例
    def prof(v: np.ndarray) -> dict[str, float]:
        rv, _ = ratios(v[None, :], members, idx)
        out = {k: float(val[0]) for k, val in rv.items()}
        out |= {ja.get(n, n): float(v[idx[n]]) for n in (
            "jppfs_cor_CashAndDeposits", "receivables_trade", "inventories",
            "jppfs_cor_PropertyPlantAndEquipment", "jppfs_cor_IntangibleAssets")}
        out["流動負債"] = float(v @ members["jppfs_cor_CurrentLiabilities"])
        out["有利子負債"] = float(sum(v[idx[n]] for n in DEBT))
        out["資本金"] = float(v[idx["jppfs_cor_CapitalStock"]])
        out["利益剰余金"] = float(v[idx["jppfs_cor_RetainedEarnings"]])
        out["純資産合計"] = float(v @ members["jppfs_cor_NetAssets"])
        return {k_: round(val, 9) + 0.0 for k_, val in out.items()}  # -0.0 を表示しない
    picks: list[tuple[str, str, str]] = []
    f2 = firms["c2"]
    med2 = float(f2["d1"].median())
    picks.append(("c2", ANAP, "ANAP(既存の代表例)"))
    rest = f2[f2["docID"] != ANAP]
    for flag, lab_ in ((True, "Top-1 が同業種、距離が中央値付近"),
                       (False, "Top-1 が別業種、距離が中央値付近")):
        sub = rest[rest["top1_33"] == flag]
        picks.append(("c2", str(sub.loc[(sub["d1"] - med2).abs().idxmin(), "docID"]), lab_))
    f1 = firms["c1"]
    med1 = float(f1["d1"].median())
    for flag, lab_ in ((True, "製造業、距離が中央値付近"), (False, "製造業以外、距離が中央値付近")):
        sub = f1[(f1["indco"] == "製造") == flag]
        picks.append(("c1", str(sub.loc[(sub["d1"] - med1).abs().idxmin(), "docID"]), lab_))
    case_lines: list[str] = []
    crows = []
    for cls, doc, why in picks:
        gd, x0, yy = gens[cls]
        i = gd.index(doc)
        f = firms[cls].set_index("docID").loc[doc]
        cols = [("元の苦境企業 x_i", doc, x0[i], None), ("生成目標 ŷ_i", "", yy[i], 0.0)]
        dd = dist(yy[i][None, :])[0]
        for r_, key in enumerate(("nn1", "nn2", "nn3")):
            j = int(f[key])
            cols.append((f"最近傍 #{r_ + 1}", str(hdocs[j]), xh[j], float(dd[j])))
        header = ["項目", *[c[0] for c in cols]]
        tab = [header, ["---"] * len(header)]
        meta_rows = [
            ("企業名", [str(filer.get(c[1], "")) if c[1] else "—" for c in cols]),
            ("企業コード", [code_of.get(c[1], "") if c[1] else "—" for c in cols]),
            ("業種", [ind.labels([code_of.get(c[1], "")])[0] if c[1] else "—" for c in cols]),
            ("ŷ_i からの距離(ψ)", ["—" if c[3] is None else f3(c[3]) for c in cols])]
        for k_, vals in meta_rows:
            tab.append([k_, *vals])
        profs = [prof(c[2]) for c in cols]
        for k_ in profs[0]:
            fmt = f3 if k_ in RATIO_NAMES else pct
            tab.append([k_, *[fmt(p[k_]) for p in profs]])
        case_lines += [f"### {cls}: {filer.get(doc, '')}({doc}、{why})", "",
                       *["| " + " | ".join(r_) + " |" for r_ in tab], "",
                       f"<!-- 所見: {doc} -->", ""]
        for c, p in zip(cols, profs, strict=True):
            crows.append({"case": doc, "col": c[0], "doc": c[1], **p})
    pd.DataFrame(crows).to_csv(OUT / "p1_cases.csv", index=False, float_format="%.3f")
    # パート2: 図 2 の企業
    clf = make_clf("logreg")
    with strict_sklearn_convergence():
        clf.fit(x, (lab >= 1).astype(int))
    land = xh[np.random.default_rng(0).choice(len(xh), size=N_LAND, replace=False)]
    proj, mean_d2, _share = mds_fit(land, wsym)
    e_all = mds_embed(x, land, wsym, proj, mean_d2)
    la_all = clf.decision_function(x)
    beta = np.polyfit(la_all, e_all[:, 0], 1)

    def plane(p: np.ndarray) -> np.ndarray:
        lx = clf.decision_function(p)
        return np.column_stack([lx, mds_embed(p, land, wsym, proj, mean_d2)[:, 0]
                                - np.polyval(beta, lx)])
    bt = np.load(D83 / "backtest_arrays.npz", allow_pickle=True)
    sel = bt["cls"] == "c2"
    codes = [str(c) for c in bt["code"][sel]]
    bx0, bx1, by = bt["x0"][sel], bt["x1"][sel], bt["y"][sel]
    a0, a1, ay = plane(bx0), plane(bx1), plane(by)
    pan = pd.read_csv("data/interim/stage23/panel/panel.csv", dtype={"edinetCode": str},
                      usecols=["edinetCode", "filerName"]).drop_duplicates("edinetCode")
    fname = pan.set_index("edinetCode")["filerName"]
    bf = pd.read_csv("results/stage83/backtest_firms.csv", dtype={"code": str})
    bfm = bf[bf["model"] == "KDE0p|main"].set_index("code")
    p2 = pd.DataFrame({"code": codes, "name": [fname.get(c, "") for c in codes],
                       "industry": ind.labels(codes), "x0_logit": a0[:, 0], "x0_res": a0[:, 1],
                       "x1_logit": a1[:, 0], "x1_res": a1[:, 1], "yhat_logit": ay[:, 0],
                       "yhat_res": ay[:, 1],
                       **{m: [float(bfm.loc[c, m]) for c in codes]
                          for m in ("dsa_0.01", "cos", "rho", "err_l1", "err_psi")}})
    p2.to_csv(OUT / "p2_class2_recovered.csv", index=False, float_format="%.3f")
    (xl, xh_), (yl, yh) = FIG2_BOX
    hit = p2[p2["x0_logit"].between(xl, xh_) & p2["x0_res"].between(yl, yh)]
    if len(hit) != 1:
        raise ValueError(f"該当企業が {len(hit)} 社")
    k = int(hit.index[0])
    code = codes[k]
    r = bfm.loc[code]
    d_r, d_g = bx1[k] - bx0[k], by[k] - bx0[k]
    order = np.argsort(-np.maximum(np.abs(d_r), np.abs(d_g)))[:10]
    sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
    coef = lr.coef_[0] / sc.scale_
    cr, cg = coef * d_r, coef * d_g
    dk = dist(by[k][None, :])[0]
    dk[hcodes == code] = np.inf
    nk = np.argsort(dk)[:3]
    pl = np.load(D83 / "bt_plan_c2rec_KDE0p.npz", allow_pickle=True)
    pi_ = [str(c) for c in pl["codes"]].index(code)
    ot = sorted(((float(w), int(j)) for j, w in zip(pl["idx"][pi_], pl["pt"][pi_], strict=True)
                 if w > 0), reverse=True)[:8]
    lines = ["# ステージ84 報告: 着地点の近傍の実在健全企業と、図 2 の企業の調査", "",
             "規則は `criteria_stage84.md`(コミット a824e90、計算の前に記録)。"
             "モデルは再学習・再生成"
             "していない。距離は対称化した ψ_KDE0(主)。終点は ŷ / A(ŷ) の構成で比べる。"
             "数値は小数第 3 位、割合は % で小数第 1 位。", "", "<!-- 要約(手で書く) -->", "",
             "## パート1: 着地点 ŷ_i の近傍の実在健全企業", "", "### 1.1 距離と重複", "",
             f"健全企業どうしの最近傍の距離(自社を除く、3,768 社): 中央値 {f3(hq['median'])}、IQR "
             f"[{f3(hq['q1'])}, {f3(hq['q3'])}]、r90 = {f3(hq['r90'])}。", "",
             "| class | 社数 | ŷ と最近傍の距離 中央値 [IQR] | r90 以内の割合 | L1 距離 中央値 "
             "| 近傍 Top-5 と輸送の上位 5 社の重複率(平均) | 重複 0 社の割合 |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for cls in ("c2", "c1"):
        f = firms[cls]
        lines.append(f"| {cls} | {len(f)} | {f3(f['d1'].median())} [{f3(f['d1'].quantile(0.25))}, "
                     f"{f3(f['d1'].quantile(0.75))}] | {pct((f['d1'] <= hq['r90']).mean())} "
                     f"| {f3(f['d1_l1'].median())} | {pct(f['overlap5'].mean())} "
                     f"| {pct((f['overlap5'] == 0).mean())} |")
    lines += ["", "### 1.2 業種の一致", "",
              "| class | 水準 | 比較 | Top-1 一致率 | Top-5 に同業種 | 輸送の重みの同業種の割合 |",
              "|---|---|---|---:|---:|---:|"]
    for _, rr in it.iterrows():
        lines.append(f"| {rr['cls']} | {rr['level']} | {rr['model']} | {pct(rr['top1'])} "
                     f"| {pct(rr['top5'])} | {pct(rr['ot'])} |")
    lines += ["", "### 1.3 事業構造(資産側)の保持", "",
              "資産側の 5 科目(総資産比)。相関は企業をまたいだピアソン、MAE は平均絶対誤差。"
              "ランダム = 元の企業と全健全企業との平均の MAE。", "",
              "| class | 科目 | 相関 x と最近傍 | MAE x と最近傍 | 相関 x と ŷ | MAE x と ŷ "
              "| MAE x とランダム |", "|---|---|---:|---:|---:|---:|---:|"]
    for _, rr in st.iterrows():
        if rr["account"].startswith("自己資本比率"):
            continue
        lines.append(f"| {rr['cls']} | {rr['account']} | {f3(rr['corr_x_nn'])} "
                     f"| {f3(rr['mae_x_nn'])} | {f3(rr['corr_x_y'])} | {f3(rr['mae_x_y'])} "
                     f"| {f3(rr['mae_x_random'])} |")
    for _, rr in st[st["account"].str.startswith("自己資本比率")].iterrows():
        lines.append(f"\n{rr['cls']}: 自己資本比率の中央値 x {f3(rr['corr_x_y'])}"
                     " → 最近傍の健全企業 "
                     f"{f3(rr['mae_x_y'])}。")
    lines += ["", "### 1.4 代表事例(criteria §4 の規則で選んだ 5 社)", "", *case_lines]
    lines += ["## パート2: 図 2 の class 2 回復企業(E02978)の調査", "",
              "15 社の座標と指標(座標はステージ83 の図と同じ手順で作り直したもの):", "",
              "| 企業コード | 企業名 | 業種 | x0 ロジット | x0 残差 | x1 ロジット | x1 残差 "
              "| ŷ ロジット | ŷ 残差 | DSA | Cos | ERR^L1 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, rr in p2.iterrows():
        mark = "**" if rr["code"] == code else ""
        lines.append(f"| {mark}{rr['code']}{mark} | {rr['name']} | {rr['industry']} "
                     f"| {f3(rr['x0_logit'])} | {f3(rr['x0_res'])} | {f3(rr['x1_logit'])} "
                     f"| {f3(rr['x1_res'])} | {f3(rr['yhat_logit'])} | {f3(rr['yhat_res'])} "
                     f"| {f3(rr['dsa_0.01'])} | {f3(rr['cos'])} | {f3(rr['err_l1'])} |")
    lines += ["", f"**該当企業: {fname.get(code, '')}({code}、{ind.labels([code])[0]})**", "",
              f"- 指標: DSA {f3(r['dsa_0.01'])}、Cos {f3(r['cos'])}、ρ_k {f3(r['rho'])}、"
              f"ERR^L1 {f3(r['err_l1'])}、ERR^ψ {f3(r['err_psi'])}。",
              f"- LightGBM の苦境の確率(x0 / x1 / ŷ): {pct(r['p_x0'])} / {pct(r['p_x1'])} / "
              f"{pct(r['p_y'])}。LogReg のロジット: {f3(a0[k, 0])} / {f3(a1[k, 0])} / "
              f"{f3(ay[k, 0])}。",
              "", "| 指標 | 始点 x₀ | 実績 x₁ | 生成 ŷ |", "|---|---:|---:|---:|"]
    for v_lab in RATIO_NAMES:
        lines.append(f"| {v_lab} | {f3(r[f'x0|{v_lab}'])} | {f3(r[f'x1|{v_lab}'])} "
                     f"| {f3(r[f'y|{v_lab}'])} |")
    lines += ["", "| 科目 | 始点 x₀ | 実績 x₁ | 実績の変化 δ_real | 生成 ŷ | 生成の変化 δ̂ |",
              "|---|---:|---:|---:|---:|---:|"]
    for j in order:
        lines.append(f"| {ja.get(names[j], names[j])} | {pct(bx0[k, j])} | {pct(bx1[k, j])} "
                     f"| {pct(d_r[j])} | {pct(round(float(by[k, j]), 9) + 0.0)} | {pct(d_g[j])} |")
    o_r, o_g = np.argsort(-np.abs(cr))[:8], np.argsort(-np.abs(cg))[:8]
    lines += ["", f"ロジットの変化の寄与 β_a δ_ka(実績、合計 {f3(cr.sum())}): "
              + "、".join(f"{ja.get(names[j], names[j])} {cr[j]:+.2f}" for j in o_r) + "。",
              f"(生成、合計 {f3(cg.sum())}): "
              + "、".join(f"{ja.get(names[j], names[j])} {cg[j]:+.2f}" for j in o_g) + "。", "",
              "ψ の重み × |δ|(距離・MDS の移動に効く科目、参考)。実績: "
              + "、".join(f"{ja.get(names[j], names[j])} {wsym[j] * abs(d_r[j]):.2f}"
                         for j in np.argsort(-wsym * np.abs(d_r))[:6])
              + f"(合計 {f3(float(wsym @ np.abs(d_r)))})。生成: "
              + "、".join(f"{ja.get(names[j], names[j])} {wsym[j] * abs(d_g[j]):.2f}"
                         for j in np.argsort(-wsym * np.abs(d_g))[:6])
              + f"(合計 {f3(float(wsym @ np.abs(d_g)))})。", "",
              "ŷ_k の近傍の健全企業(主の距離、自社を除く):", "",
              "| 順位 | 企業名 | 業種 | 距離 |", "|---:|---|---|---:|"]
    for rk, j in enumerate(nk, 1):
        lines.append(f"| {rk} | {filer.get(hdocs[j], '')} | {h33[j]} | {f3(dk[j])} |")
    lines += ["", "輸送で選ばれた手本(重み p̃ の上位):", "",
              "| 重み | 企業名 | 業種 | 自己資本比率 | 有形固定資産 | 投資その他の資産 "
              "| 借入金(短+長) |",
              "|---:|---|---|---:|---:|---:|---:|"]
    for w, j in ot:
        t = xh[j]
        lines.append(f"| {f3(w)} | {filer.get(hdocs[j], '')} | {h33[j]} "
                     f"| {f3(float(t @ members['jppfs_cor_NetAssets']))} "
                     f"| {pct(t[idx['jppfs_cor_PropertyPlantAndEquipment']])} "
                     f"| {pct(t[idx['jppfs_cor_InvestmentsAndOtherAssets']])} "
                     f"| {pct(t[idx['short_term_loans']] + t[idx['long_term_loans']])} |")
    lines += ["", "<!-- パート2 の要因分析(手で書く) -->", ""]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
