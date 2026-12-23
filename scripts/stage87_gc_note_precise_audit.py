#!/usr/bin/env python
"""ステージ87: GC 注記の精読ラベルによる、生成 BS との再照合(pandas のプロセス)。

規則は ``results/stage87/criteria_stage87.md``。ラベルは ``results/stage87/gc_annotations_55.json``
(手作業。集計の前に記録)。生成は読むだけ(ステージ67・75・80・83)。

    uv run python scripts/stage87_gc_note_precise_audit.py

出力: ``results/stage87/`` の ``report.md``(所見は手で書き足す欄を残す)・
``gc_precise_all54_comparison.md``・``.csv``・集計の CSV。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import evaluate_stage51 as e51
import numpy as np
import pandas as pd
from stage82_final import f3, pct, ratios
from stage83_common import DATA as D83
from tables_stage69 import INTERIM, setup_excl

from fsgen.accounting.constraints import load_canonical_spec, state_vector_names
from fsgen.accounting.plausibility import subtotal_members
from fsgen.models.industry import load_industry_config

OUT = Path("results/stage87")
S86 = Path("results/stage86")
TAU = 0.01
N_BOOT = 2000
SINGLE = {"ステージ69": (INTERIM / "stage67/all", "s1__l1"),
          "R1・F1": (INTERIM / "stage75/gen_full", "R1_f1__l0.1"),
          "A1・SP-F1": (INTERIM / "stage80/gen_full", "A1_sp__l0.1"),
          "主モデル(KDE0p)": (D83 / "full" / "gen_full", "KDE0p_prop_base_t123__l0.1")}
MAIN = "主モデル(KDE0p)"
CONCERNS = {"A1_insolvency": "A1 債務超過", "A2_liquidity": "A2 資金繰り",
            "A3_debt_covenants": "A3 負債・コベナンツ", "A4_asset_impairment": "A4 資産の毀損",
            "A5_pl_cf": "A5 P/L・CF"}
MEASURES = {"B1a_debt_reduction": "B1a 負債の圧縮・免除",
            "B1b_debt_maintain_or_add": "B1b 借入の維持・追加",
            "B2_cash_liquidity": "B2 手元資金", "B3_equity_raise": "B3 増資",
            "B4_capital_reduction": "B4 減資", "B5_asset_disposal": "B5 資産売却・圧縮",
            "B6_pl_reform": "B6 P/L 改革"}
ACTIONS = ("① 有利子負債の圧縮", "② 現預金の増強", "③ 減資", "④ 増資", "⑤ 営業資産の圧縮")
# (処方の列, 注記の対応策の列(和), 表の名前)
PAIRS = ((0, ("B1a_debt_reduction",), "B1a(主)"),
         (0, ("B1b_debt_maintain_or_add",), "B1b(参考)"),
         (0, ("B1a_debt_reduction", "B1b_debt_maintain_or_add"),
          "B1a ∪ B1b(ステージ86 の B1 相当)"),
         (1, ("B2_cash_liquidity",), "B2"), (2, ("B4_capital_reduction",), "B4"),
         (3, ("B3_equity_raise",), "B3"), (4, ("B5_asset_disposal",), "B5"))
MAP87 = ("B1a_debt_reduction", "B2_cash_liquidity", "B4_capital_reduction", "B3_equity_raise",
         "B5_asset_disposal")  # ①〜⑤ に対応する注記の策(一致の判定の主)
DEBT = ("short_term_loans", "long_term_loans", "bonds_current", "bonds_noncurrent")
CASH, RE = "jppfs_cor_CashAndDeposits", "jppfs_cor_RetainedEarnings"
PAID = ("jppfs_cor_CapitalStock", "jppfs_cor_CapitalSurplus")
ALLOW = ("allowance_doubtful_current", "allowance_doubtful_noncurrent")
# ステージ86 の辞書のタグ → ステージ87 のキー(B1 は B1a ∪ B1b と比べる)
S86_MAP = {"A1": ("A1_insolvency",), "A2": ("A2_liquidity",), "A3": ("A3_debt_covenants",),
           "A4": ("A4_asset_impairment",), "A5": ("A5_pl_cf",),
           "B1": ("B1a_debt_reduction", "B1b_debt_maintain_or_add"), "B2": ("B2_cash_liquidity",),
           "B3": ("B3_equity_raise",), "B4": ("B4_capital_reduction",),
           "B5": ("B5_asset_disposal",), "B6": ("B6_pl_reform",)}


def load_annotations(order: list[str]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """ラベルを読み、引用が原文の部分文字列であることを検査して、真偽の表にする。"""
    ann = json.loads((OUT / "gc_annotations_55.json").read_text(encoding="utf-8"))
    raw = {r["docID"]: r["text"] for r in
           json.loads((S86 / "gc_notes_raw.json").read_text(encoding="utf-8"))}
    if [a["docID"] for a in ann] != order:
        raise ValueError("ラベルの並びが生成と一致しない")
    for a in ann:
        for grp in ("concerns", "actions"):
            for k, v in a[grp].items():
                if bool(v["value"]) != (v["quote"] is not None):
                    raise ValueError(f"{a['docID']} {k}: 真偽と引用の有無が合わない")
                if v["quote"] is not None and v["quote"] not in raw[a["docID"]]:
                    raise ValueError(f"{a['docID']} {k}: 引用が原文にない")
        for e in a["excluded"]:
            if e["quote"] not in raw[a["docID"]]:
                raise ValueError(f"{a['docID']} 除外 {e['item']}: 引用が原文にない")
    tab = pd.DataFrame([{"docID": a["docID"], "active": a["gc_status"] == "active",
                         "cy_profit": a["flags"]["current_year_profit"],
                         **{k: bool(a["concerns"][k]["value"]) for k in CONCERNS},
                         **{k: bool(a["actions"][k]["value"]) for k in MEASURES}}
                        for a in ann]).set_index("docID")
    return ann, tab


def boot_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """群ごとに復元抽出した平均の差(a − b)の 95% CI。どちらかが 2 社未満なら nan。"""
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    da = rng.choice(a, (N_BOOT, len(a))).mean(axis=1)
    db = rng.choice(b, (N_BOOT, len(b))).mean(axis=1)
    lo, hi = np.percentile(da - db, [2.5, 97.5])
    return float(lo), float(hi)


def rate(v: np.ndarray) -> float:
    return float(v.mean()) if len(v) else np.nan


def main() -> None:  # noqa: PLR0915
    OUT.mkdir(parents=True, exist_ok=True)
    spec = load_canonical_spec(Path("conf/accounts/core.yaml"))
    names = state_vector_names(spec, include_subtotals=False)
    idx = {n: i for i, n in enumerate(names)}
    members = subtotal_members(spec, names)
    setup_excl(names)
    ind = load_industry_config(Path("conf/accounts/industry.yaml"))
    e51._GEN = SINGLE[MAIN][0]
    gm = e51.load_gen("c2", SINGLE[MAIN][1])
    gm = gm[gm["seed"] == 0]
    order = [str(d) for d in gm["docID"]]
    x0_all = gm[[f"x0_{n}" for n in names]].to_numpy(float)
    ann, tab = load_annotations(order)
    act = tab["active"].to_numpy()
    if int(act.sum()) != 54:
        raise ValueError("有効な注記が 54 社でない")
    gens: dict[str, np.ndarray] = {}
    for key, (gdir, setting) in SINGLE.items():
        e51._GEN = gdir
        g = e51.load_gen("c2", setting)
        g = g[g["seed"] == 0].set_index("docID").loc[order]
        if not np.allclose(g[[f"x0_{n}" for n in names]].to_numpy(float), x0_all, atol=1e-9):
            raise ValueError(f"{key}: 始点が一致しない")
        gens[key] = g[[f"x1_{n}" for n in names]].to_numpy(float)[act]
    x0 = x0_all[act]
    docs = [d for d, a in zip(order, act, strict=True) if a]
    t = tab.loc[docs]
    na_c = members["jppfs_cor_NetAssets"]
    r0, _ = ratios(x0, members, idx)

    def debt(v: np.ndarray) -> np.ndarray:
        out: np.ndarray = sum(v[:, idx[n]] for n in DEBT)  # type: ignore[assignment]
        return out

    def actions(y: np.ndarray) -> np.ndarray:
        d = y - x0
        paid = sum(d[:, idx[n]] for n in PAID)
        op = d[:, idx["receivables_trade"]] + d[:, idx["inventories"]]
        allow = (np.abs(y[:, [idx[n] for n in ALLOW]]).sum(axis=1)
                 - np.abs(x0[:, [idx[n] for n in ALLOW]]).sum(axis=1))
        out: np.ndarray = np.column_stack([
            debt(d) <= -TAU, d[:, idx[CASH]] >= TAU, (paid <= -TAU) & (d[:, idx[RE]] >= TAU),
            paid >= TAU, (op <= -TAU) | (allow <= -TAU)])
        return out

    def resolved(y: np.ndarray) -> dict[str, np.ndarray]:
        d = y - x0
        ry, _ = ratios(y, members, idx)
        cr0 = np.nan_to_num(r0["流動比率"], nan=-np.inf)
        cry = np.nan_to_num(ry["流動比率"], nan=-np.inf)
        return {"A1_insolvency": y @ na_c > 0,
                "A2_liquidity": (d[:, idx[CASH]] >= TAU) | ((cry >= 1.0) & (cry > cr0)),
                "A3_debt_covenants": debt(d) <= -TAU,
                "A4_asset_impairment": actions(y)[:, 4],
                "A5_pl_cf": (d[:, idx[RE]] >= TAU) | (d @ na_c >= TAU)}

    acts = {k: actions(y) for k, y in gens.items()}
    # 検査: 主モデルの処方がステージ86 の対照表と一致する
    c86 = pd.read_csv(S86 / "gc_note_all55_comparison.csv", dtype={"docID": str}).set_index("docID")
    p87 = ["".join(ACTIONS[j][0] for j in range(5) if acts[MAIN][i, j]) or "なし"
           for i in range(len(docs))]
    if p87 != [str(c86.loc[d, "モデルの処方"]) for d in docs]:
        raise ValueError("主モデルの処方がステージ86 と一致しない")
    # 整合の検査: A1 と始点の純資産の符号
    na0 = x0 @ na_c
    a1 = t["A1_insolvency"].to_numpy()
    incons = [(d, bool(a1[i]), float(na0[i])) for i, d in enumerate(docs)
              if bool(a1[i]) != bool(na0[i] < 0)]
    filer = {a["docID"]: a["filerName"] for a in ann}
    code = {a["docID"]: a["edinetCode"] for a in ann}
    # 1. 懸念の解消
    res_rows = []
    for key, y in gens.items():
        rs = resolved(y)
        for k, lab in CONCERNS.items():
            m = t[k].to_numpy()
            res_rows.append({"model": key, "concern": lab, "n_tag": int(m.sum()),
                             "rate_tag": rate(rs[k][m]), "rate_untag": rate(rs[k][~m])})
    res = pd.DataFrame(res_rows)
    res.to_csv(OUT / "concern_resolution.csv", index=False, float_format="%.3f")
    # 2. 一致
    match_rows = []
    b1a = t["B1a_debt_reduction"].to_numpy()
    b1b_only = t["B1b_debt_maintain_or_add"].to_numpy() & ~b1a
    for key, ac in acts.items():
        for j, cols, lab in PAIRS:
            p_ = ac[:, j]
            n_ = np.logical_or.reduce([t[c].to_numpy() for c in cols])
            match_rows.append({"model": key, "action": ACTIONS[j], "measure": lab,
                               "n_model": int(p_.sum()), "n_note": int(n_.sum()),
                               "base": float(n_.mean()), "precision": rate(n_[p_]),
                               "recall": rate(p_[n_]), "agree": float((p_ == n_).mean())})
        match_rows.append({"model": key, "action": ACTIONS[0], "measure": "B1b だけ(B1a なし)",
                           "n_model": int(ac[:, 0].sum()), "n_note": int(b1b_only.sum()),
                           "base": float(b1b_only.mean()),
                           "precision": rate(b1b_only[ac[:, 0]]),
                           "recall": rate(ac[b1b_only, 0]),
                           "agree": float((ac[:, 0] == b1b_only).mean())})
    match = pd.DataFrame(match_rows)
    match.to_csv(OUT / "measure_match.csv", index=False, float_format="%.3f")
    # 3. 層別(A1 = 真 / 偽)
    rng = np.random.default_rng(0)
    b3 = t["B3_equity_raise"].to_numpy()
    strata_rows = []
    for key, ac in acts.items():
        metrics = {
            "④ の処方率": (ac[a1, 3], ac[~a1, 3]),
            "B3 の企業での ④ の再現率": (ac[a1 & b3, 3], ac[~a1 & b3, 3]),
            "① の処方率": (ac[a1, 0], ac[~a1, 0]),
            "B1a の企業での ① の再現率": (ac[a1 & b1a, 0], ac[~a1 & b1a, 0]),
            "B1b だけの企業での ① の割合": (ac[a1 & b1b_only, 0], ac[~a1 & b1b_only, 0])}
        for lab, (va, vb) in metrics.items():
            lo, hi = boot_diff(va.astype(float), vb.astype(float), rng)
            strata_rows.append({"model": key, "metric": lab, "n_true": len(va),
                                "rate_true": rate(va), "n_false": len(vb), "rate_false": rate(vb),
                                "diff": rate(va) - rate(vb) if len(va) and len(vb) else np.nan,
                                "ci_lo": lo, "ci_hi": hi})
    strata = pd.DataFrame(strata_rows)
    strata.to_csv(OUT / "strata_insolvency.csv", index=False, float_format="%.3f")
    # 4. ステージ86 との差分
    diff_rows = []
    for tag86, keys in S86_MAP.items():
        col = "GC注記の懸念要因" if tag86.startswith("A") else "GC注記の対応策"
        v86 = np.array([tag86 in str(c86.loc[d, col]).split("・") for d in docs])
        v87 = np.logical_or.reduce([t[k].to_numpy() for k in keys])
        only86 = [filer[d] for d, a, b in zip(docs, v86, v87, strict=True) if a and not b]
        only87 = [filer[d] for d, a, b in zip(docs, v86, v87, strict=True) if b and not a]
        diff_rows.append({"tag": tag86, "n86": int(v86.sum()), "n87": int(v87.sum()),
                          "agree": float((v86 == v87).mean()),
                          "only86": "、".join(only86), "only87": "、".join(only87)})
    dif = pd.DataFrame(diff_rows)
    dif.to_csv(OUT / "diff_vs_stage86.csv", index=False, float_format="%.3f")
    # 対照表(主モデル)
    ym = gens[MAIN]
    rm, _ = ratios(ym, members, idx)
    am = acts[MAIN]
    rs_m = resolved(ym)
    comp_rows = []
    for i, d in enumerate(docs):
        a = next(x for x in ann if x["docID"] == d)
        ck = [k for k in CONCERNS if t.loc[d, k]]
        mk = [k for k in MEASURES if t.loc[d, k]]
        dd = ym[i] - x0[i]
        change = (f"純資産 {pct(float(x0[i] @ na_c))}→{pct(float(ym[i] @ na_c))}、"
                  f"流動比率 {f3(r0['流動比率'][i])}→{f3(rm['流動比率'][i])}、"
                  f"有利子負債 {pct(float(debt(x0[i:i + 1])[0]))}→"
                  f"{pct(float(debt(ym[i:i + 1])[0]))}、"
                  f"払込資本 Δ{float(sum(dd[idx[n]] for n in PAID)):+.3f}、"
                  f"利益剰余金 Δ{float(dd[idx[RE]]):+.3f}")
        bs_c = [k for k in ck if k != "A5_pl_cf"]
        res_txt = ("懸念解消 " + "・".join(f"{CONCERNS[k].split()[0]}{'○' if rs_m[k][i] else '×'}"
                                         for k in bs_c)) if bs_c else "BS の懸念なし"
        nset = {j for j in range(5) if t.loc[d, MAP87[j]]}
        pset = {j for j in range(5) if am[i, j]}
        hit = [ACTIONS[j][0] for j in sorted(nset & pset)]
        miss = [MEASURES[MAP87[j]].split()[0] for j in sorted(nset - pset)]
        extra = [ACTIONS[j][0] for j in sorted(pset - nset)]
        judge = (f"{res_txt} / 策一致 {'・'.join(hit) or 'なし'} "
                 f"/ 未処方 {'・'.join(miss) or 'なし'}"
                 f" / 注記にない処方 {'・'.join(extra) or 'なし'}")
        if b1b_only[i] and am[i, 0]:
            judge += " / ① は B1b(借入の維持・追加)と逆向き"
        quotes = [f"[{k.split('_')[0]}] {a['concerns'][k]['quote']}" for k in ck] + [
            f"[{k.split('_')[0]}] {a['actions'][k]['quote']}" for k in mk if k != "B6_pl_reform"]
        comp_rows.append({
            "docID": d, "企業名": filer[d], "コード": code[d], "業種": ind.labels([code[d]])[0],
            "懸念": "・".join(CONCERNS[k].split()[0] for k in ck) or "なし",
            "対応策": "・".join(MEASURES[k].split()[0] for k in mk) or "なし",
            "根拠の引用": " ".join(quotes), "生成BSの主要変化": change,
            "モデルの処方": "".join(ACTIONS[j][0] for j in range(5) if am[i, j]) or "なし",
            "整合性判定": judge, "注": a["note"]})
    cdf = pd.DataFrame(comp_rows)
    ex = next(x for x in ann if x["gc_status"] != "active")
    cdf = pd.concat([cdf, pd.DataFrame([{
        "docID": ex["docID"], "企業名": ex["filerName"], "コード": ex["edinetCode"],
        "業種": ind.labels([ex["edinetCode"]])[0], "懸念": "(除外)", "対応策": "(除外)",
        "根拠の引用": "GC 注記は解消済み", "生成BSの主要変化": "—", "モデルの処方": "—",
        "整合性判定": "class 2 のラベルの誤りとして集計から除外", "注": ex["note"]}])],
        ignore_index=True)
    cdf.to_csv(OUT / "gc_precise_all54_comparison.csv", index=False)
    tcols = ["企業名", "コード", "業種", "懸念", "対応策", "根拠の引用", "生成BSの主要変化",
            "モデルの処方", "整合性判定", "注"]
    md = ["# class 2 の GC 注記(有効 54 社 + 除外 1 社)と生成 BS の精密対照表(ステージ87)", "",
          "懸念(当期末の現在進行形): A1 債務超過・A2 資金繰り・A3 負債・コベナンツ・A4 資産の毀損・"
          "A5 P/L・CF。",
          "対応策(当期〜今後): B1a 負債の圧縮・免除・B1b 借入の維持・追加・B2 手元資金・B3 増資・"
          "B4 減資・B5 資産売却・圧縮・B6 P/L 改革。",
          "ラベルは原文の精読による(`gc_annotations_55.json`、規則は `criteria_stage87.md`)。"
          "処方は主モデル(τ = 0.01)。一致の判定は ①↔B1a・②↔B2・③↔B4・④↔B3・⑤↔B5。"
          "根拠の引用は B6 を省いた。", "",
          "| " + " | ".join(tcols) + " |", "|" + "---|" * len(tcols)]
    for _, r_ in cdf.iterrows():
        md.append("| " + " | ".join(str(r_[c]).replace("|", "/") for c in tcols) + " |")
    (OUT / "gc_precise_all54_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    # レポート
    rep = ["# ステージ87 報告: GC 注記の精読ラベルによる、生成 BS との再照合", "",
           "規則は `criteria_stage87.md`、ラベルは `gc_annotations_55.json`"
           "(どちらもコミット 742bce0、集計の前に記録)。"
           "数値は小数第 3 位、割合は % で小数第 1 位。対象は有効 54 社(極楽湯 HD を除外)。", "",
           "<!-- 要約(手で書く) -->", "", "## 1. ラベルの件数(54 社)", "",
           "| タグ | 社数 | 割合 |", "|---|---:|---:|"]
    for k, lab in {**CONCERNS, **MEASURES}.items():
        rep.append(f"| {lab} | {int(t[k].sum())} | {pct(float(t[k].mean()))} |")
    rep += ["", f"- A5 のうち、当期は黒字で過年度の損失を根拠とする企業: "
            f"{int((t['A5_pl_cf'] & t['cy_profit']).sum())} 社。",
            "- B1a と B1b の両方: "
            f"{int((t['B1a_debt_reduction'] & t['B1b_debt_maintain_or_add']).sum())}"
            f" 社。B1b だけ: {int(b1b_only.sum())} 社。",
            "- 整合の検査(A1 と始点の純資産の符号): "
            + ("食い違いなし。" if not incons else "食い違い " + "、".join(
                f"{filer[d]}(A1 = {'真' if v else '偽'}、始点の純資産 {f3(na)})"
                for d, v, na in incons) + "。"), "",
            "## 2. ステージ86 の辞書との差分(54 社)", "",
            "| タグ | 辞書(86) | 精読(87) | 一致率 | 辞書だけ | 精読だけ |",
            "|---|---:|---:|---:|---|---|"]
    for _, r_ in dif.iterrows():
        rep.append(f"| {r_['tag']}{'(= B1a ∪ B1b)' if r_['tag'] == 'B1' else ''} | {r_['n86']} "
                   f"| {r_['n87']} | {pct(r_['agree'])} | {r_['only86'] or '—'} "
                   f"| {r_['only87'] or '—'} |")
    rep += ["", "## 3. 懸念の解消(タグあり群 / なし群)", "",
            "| 懸念 | 社数 | " + " | ".join(SINGLE) + " |", "|---|---:|" + "---|" * len(SINGLE)]
    for lab in CONCERNS.values():
        sub = res[res["concern"] == lab].set_index("model")
        rep.append(f"| {lab} | {int(sub['n_tag'].iloc[0])} | " + " | ".join(
            f"{pct(sub.loc[m, 'rate_tag'])} / {pct(sub.loc[m, 'rate_untag'])}" for m in SINGLE)
                   + " |")
    rep += ["", "判定はステージ86 と同じ(A3 = 有利子負債の水準が 0.01 以上減る、A4 = 処方 ⑤、"
            "A5 = Δ利益剰余金 ≥ 0.01 または Δ純資産 ≥ 0.01)。"
            "**A5 は P/L・CF の問題で、モデルの対象外**(BS 上の余力を見るだけ)。", "",
            "## 4. 対応策と処方の一致", "",
            "| 系列 | 処方 | 注記の策 | 処方の社数 | 注記の社数(基準率) "
            "| 適合率 | 再現率 | 一致率 |", "|---|---|---|---:|---|---:|---:|---:|"]
    for _, r_ in match.iterrows():
        rep.append(f"| {r_['model']} | {r_['action']} | {r_['measure']} | {r_['n_model']} "
                   f"| {r_['n_note']}({pct(r_['base'])}) | {pct(r_['precision'])} "
                   f"| {pct(r_['recall'])} | {pct(r_['agree'])} |")
    rep += ["", "「B1b だけ」の行の再現率は、借入の維持・追加だけを書いた企業に、"
            "モデルが有利子負債の圧縮(①)を出した割合(注記と逆向きの処方の割合)。", "",
            "## 5. 層別: 債務超過の群(A1 = 真)と非債務超過の群(A1 = 偽)", "",
            "| 系列 | 指標 | A1 = 真 | A1 = 偽 | 差(真 − 偽) [95% CI] |", "|---|---|---|---|---|"]
    for _, r_ in strata.iterrows():
        ci = (f"[{r_['ci_lo']:+.3f}, {r_['ci_hi']:+.3f}]" if np.isfinite(r_["ci_lo"])
              else "[—]")
        rep.append(f"| {r_['model']} | {r_['metric']} | {pct(r_['rate_true'])}(n = {r_['n_true']}) "
                   f"| {pct(r_['rate_false'])}(n = {r_['n_false']}) "
                   f"| {r_['diff']:+.3f} {ci} |")
    rep += ["", f"CI は企業単位のブートストラップ({N_BOOT} 回、rng 0、群の中で復元抽出)。"
            "n が小さく、CI は広い。", "",
            "全 54 社 + 除外 1 社の対照表: `gc_precise_all54_comparison.md`。", "",
            "<!-- 考察(手で書く) -->", ""]
    (OUT / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
