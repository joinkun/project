#!/usr/bin/env python
"""ステージ86: GC 注記の懸念要因・対応策の抽出と、生成 BS の変化との全社照合。

lxml・pandas のプロセスで動かす。

規則は ``results/stage86/criteria_stage86.md``。生成は読むだけ(ステージ67・75・80・83)。

    # 原文の抽出と、手作業の確認の 10 社の選択
    uv run python scripts/stage86_gc_note_audit.py --raw-only
    uv run python scripts/stage86_gc_note_audit.py              # 集計・対照表・レポート

出力: ``results/stage86/`` の ``gc_notes_raw.json``・``manual_sample.txt``(--raw-only)、
``report.md``(所見は手で書き足す欄を残す)・``gc_note_all55_comparison.md``・``.csv``・集計の CSV。
手作業の判定は ``results/stage86/manual_check.csv``(手で作る)から読む。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import evaluate_stage51 as e51
import numpy as np
import pandas as pd
from build_labels import (
    _GC_CONSOLIDATED_ELEMENT,
    _GC_NONCONSOLIDATED_ELEMENT,
    is_substantive,
    read_text,
    strip_html,
)
from lxml import etree
from stage82_final import f3, pct, ratios
from stage83_common import DATA as D83
from tables_stage69 import INTERIM, setup_excl

from fsgen.accounting.constraints import load_canonical_spec, state_vector_names
from fsgen.accounting.plausibility import subtotal_members
from fsgen.models.industry import load_industry_config
from fsgen.parsing.zip_reader import read_instance_xbrl

OUT = Path("results/stage86")
DOCS = Path("data/raw/documents")
TAU = 0.01
SINGLE = {"ステージ69": (INTERIM / "stage67/all", "s1__l1"),
          "R1・F1": (INTERIM / "stage75/gen_full", "R1_f1__l0.1"),
          "A1・SP-F1": (INTERIM / "stage80/gen_full", "A1_sp__l0.1"),
          "主モデル(KDE0p)": (D83 / "full" / "gen_full", "KDE0p_prop_base_t123__l0.1")}
MAIN = "主モデル(KDE0p)"
SPLIT = re.compile(r"解消(する|し|を図る|すべく)|改善(する|し|を図る|すべく)|対応策|対策|施策|"
                   r"取り組んで|取り組み|図ってまいります|努めてまいります")
CONCERNS = {
    "A1 債務超過": r"債務超過",
    "A2 資金繰り": r"資金繰り|手元資金|手元流動性|運転資金|資金不足|資金が不足|資金残高|"
                 r"支払(い)?(の|が|に)?(遅延|懸念|困難)|資金(の)?流出",
    "A3 有利子負債": r"借入金|有利子負債|返済|財務制限条項|コベナンツ|期限の利益|借換|借り換え|"
                  r"社債(の)?償還|リファイナンス",
    "A4 資産の毀損": r"減損|貸倒|評価損|滞留|不良債権|棚卸資産(の)?(評価|処分)",
    "A5 BS外(損益・CF)": r"営業損失|経常損失|当期純損失|純損失|営業赤字|赤字|"
                       r"営業キャッシュ・フロー|"
                       r"営業活動によるキャッシュ・フロー|売上(高)?(が|の)?(減少|低迷|落ち込)",
}
MEASURES = {
    "B1 有利子負債": r"返済|借入|リスケ|返済条件|返済猶予|元本(の)?(返済|据置)|期限(の)?延長|借換|"
                  r"借り換え|金融機関",
    "B2 手元資金": r"資金繰り|手元資金|手元流動性|資金(の|を)?確保|運転資金|"
                 r"キャッシュ(・フロー)?(の)?(改善|確保)",
    "B3 増資": r"第三者割当|増資|新株予約権|新株(式)?(の)?発行|募集株式|資本業務提携|出資|資本性|"
              r"エクイティ",
    "B4 減資": r"減資|資本金(の額)?の減少|資本準備金(の額)?の減少|欠損(の)?(填補|てん補|補填)|"
              r"デット・エクイティ・スワップ|DES|債務の株式化",
    "B5 資産売却": r"売却|処分|譲渡|撤退|在庫(の)?(削減|圧縮|適正)|"
                  r"棚卸資産(の)?(削減|圧縮)|債権(の)?回収",
    "B6 BS外(P/L改革)": r"売上(高)?(の)?(拡大|増加|向上|回復)|受注(の)?(拡大|獲得|増加)|"
                       r"コスト(の)?削減|"
                       r"経費(の)?削減|費用(の)?削減|販売費及び一般管理費|販管費|人件費|固定費|"
                       r"原価(の)?(低減|削減)|収益(構造|性|力)|不採算|閉店|新規事業|利益率|"
                       r"営業利益(の)?(確保|黒字)|黒字化",
}
# モデルの処方(ステージ85 の順)と注記の対応策
ACTIONS = ("① 有利子負債の圧縮", "② 現預金の増強", "③ 減資", "④ 増資", "⑤ 営業資産の圧縮")
ACT_TO_MEASURE = ("B1 有利子負債", "B2 手元資金", "B4 減資", "B3 増資", "B5 資産売却")
DEBT = ("short_term_loans", "long_term_loans", "bonds_current", "bonds_noncurrent")
CASH, RE = "jppfs_cor_CashAndDeposits", "jppfs_cor_RetainedEarnings"
PAID = ("jppfs_cor_CapitalStock", "jppfs_cor_CapitalSurplus")
ALLOW = ("allowance_doubtful_current", "allowance_doubtful_noncurrent")


def sentences(text: str) -> list[str]:
    return [s.strip() + "。" for s in text.split("。") if s.strip()]


def split_parts(text: str) -> tuple[str, str, bool]:
    """(懸念の部分, 対応策の部分, 分割できたか)。criteria §2。"""
    ss = sentences(text)
    for i, s in enumerate(ss):
        if SPLIT.search(s):
            return "".join(ss[:i]), "".join(ss[i:]), True
    return text, text, False


def first_hit(text: str, patterns: dict[str, str]) -> str:
    """最初にどれかの辞書に当たった文(120 字以内に切る)。"""
    for s in sentences(text):
        if any(re.search(p, s) for p in patterns.values()):
            return s if len(s) <= 120 else s[:119] + "…"
    return ""


def extract(docs: list[str]) -> list[dict[str, Any]]:
    out = []
    for d in docs:
        root = etree.fromstring(read_instance_xbrl(DOCS / f"{d}.zip"))
        tc = strip_html(read_text(root, _GC_CONSOLIDATED_ELEMENT))
        tn = strip_html(read_text(root, _GC_NONCONSOLIDATED_ELEMENT))
        if is_substantive(tc):
            out.append({"docID": d, "element": "連結", "text": tc})
        elif is_substantive(tn):
            out.append({"docID": d, "element": "個別", "text": tn})
        else:
            out.append({"docID": d, "element": "なし", "text": ""})
    return out


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = load_canonical_spec(Path("conf/accounts/core.yaml"))
    names = state_vector_names(spec, include_subtotals=False)
    idx = {n: i for i, n in enumerate(names)}
    members = subtotal_members(spec, names)
    setup_excl(names)
    agg = pd.read_csv("data/interim/values/aggregated_core.csv", dtype={"docID": str})
    code_of = agg.drop_duplicates("docID").set_index("docID")["edinetCode"].astype(str)
    filer = pd.read_csv("data/interim/labels/labels.csv", dtype={"docID": str}).drop_duplicates(
        "docID").set_index("docID")["filerName"]
    ind = load_industry_config(Path("conf/accounts/industry.yaml"))
    e51._GEN = SINGLE[MAIN][0]
    gm = e51.load_gen("c2", SINGLE[MAIN][1])
    gm = gm[gm["seed"] == 0]
    order = [str(d) for d in gm["docID"]]
    x0 = gm[[f"x0_{n}" for n in names]].to_numpy(float)
    if args.raw_only:
        raw = extract(order)
        for r in raw:
            r["filerName"] = str(filer.get(r["docID"], ""))
            r["edinetCode"] = code_of.get(r["docID"], "")
        (OUT / "gc_notes_raw.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
        pick = sorted(np.random.default_rng(0).choice(len(order), 10, replace=False).tolist())
        (OUT / "manual_sample.txt").write_text(
            "\n\n".join(f"### {order[i]} {filer.get(order[i], '')}\n{raw[i]['text']}"
                        for i in pick) + "\n", encoding="utf-8")
        print(f"抽出 {sum(r['element'] != 'なし' for r in raw)} / {len(raw)} 社、"
              f"連結 {sum(r['element'] == '連結' for r in raw)}、手作業の確認: "
              + ", ".join(order[i] for i in pick))
        return
    raw = json.loads((OUT / "gc_notes_raw.json").read_text(encoding="utf-8"))
    if [r["docID"] for r in raw] != order:
        raise ValueError("原文の並びが生成と一致しない")
    # タグ付け
    rows: list[dict[str, Any]] = []
    n_unsplit = 0
    for r in raw:
        conc, meas, ok = split_parts(r["text"])
        n_unsplit += not ok
        row: dict[str, Any] = {"docID": r["docID"], "split": ok}
        for k, p in CONCERNS.items():
            row[k] = bool(re.search(p, conc))
        for k, p in MEASURES.items():
            row[k] = bool(re.search(p, meas))
        row["concern_excerpt"] = first_hit(conc, CONCERNS)
        row["measure_excerpt"] = first_hit(meas, MEASURES)
        rows.append(row)
    tags = pd.DataFrame(rows).set_index("docID")
    # 生成
    gens: dict[str, np.ndarray] = {}
    for key, (gdir, setting) in SINGLE.items():
        e51._GEN = gdir
        g = e51.load_gen("c2", setting)
        g = g[g["seed"] == 0].set_index("docID").loc[order]
        if not np.allclose(g[[f"x0_{n}" for n in names]].to_numpy(float), x0, atol=1e-9):
            raise ValueError(f"{key}: 始点が一致しない")
        gens[key] = g[[f"x1_{n}" for n in names]].to_numpy(float)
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
        return {"A1 債務超過": y @ na_c > 0,
                "A2 資金繰り": (d[:, idx[CASH]] >= TAU) | ((cry >= 1.0) & (cry > cr0)),
                "A3 有利子負債": debt(d) <= -TAU,
                "A4 資産の毀損": actions(y)[:, 4],
                "A5 BS外(損益・CF)": (d[:, idx[RE]] >= TAU) | (d @ na_c >= TAU)}
    res_rows = []
    for key, y in gens.items():
        rs = resolved(y)
        ry, _ = ratios(y, members, idx)
        for k in CONCERNS:
            m = tags[k].to_numpy()
            extra = np.nan
            if k == "A1 債務超過" and m.any():
                extra = float(np.median(ry["自己資本比率"][m] - r0["自己資本比率"][m]))
            if k == "A3 有利子負債" and m.any():
                extra = float(np.median(r0["ネット有利子負債/総資産"][m]
                                        - ry["ネット有利子負債/総資産"][m]))
            res_rows.append({"model": key, "concern": k, "n_tag": int(m.sum()),
                             "rate_tag": float(rs[k][m].mean()) if m.any() else np.nan,
                             "rate_untag": float(rs[k][~m].mean()) if (~m).any() else np.nan,
                             "extra": extra})
    res = pd.DataFrame(res_rows)
    res.to_csv(OUT / "concern_resolution.csv", index=False, float_format="%.3f")
    # 一致
    acts = {k: actions(y) for k, y in gens.items()}
    mt = np.column_stack([tags[m].to_numpy() for m in ACT_TO_MEASURE])
    match_rows = []
    for key, ac in acts.items():
        for j, a in enumerate(ACTIONS):
            p_, n_ = ac[:, j], mt[:, j]
            match_rows.append({"model": key, "action": a, "measure": ACT_TO_MEASURE[j],
                               "n_model": int(p_.sum()), "n_note": int(n_.sum()),
                               "base": float(n_.mean()),
                               "precision": float(n_[p_].mean()) if p_.any() else np.nan,
                               "recall": float(p_[n_].mean()) if n_.any() else np.nan,
                               "agree": float((p_ == n_).mean())})
    match = pd.DataFrame(match_rows)
    match.to_csv(OUT / "measure_match.csv", index=False, float_format="%.3f")
    bs_cols = [0, 1, 2, 4]  # B1・B2・B4・B5(①②③⑤)
    split_rows = []
    for key, ac in acts.items():
        has_bs = mt[:, bs_cols].any(axis=1)
        cov = (ac[:, bs_cols] & mt[:, bs_cols]).sum(axis=1) / np.maximum(
            mt[:, bs_cols].sum(axis=1), 1)
        b3, b6 = tags["B3 増資"].to_numpy(), tags["B6 BS外(P/L改革)"].to_numpy()
        split_rows.append({"model": key, "n_bs": int(has_bs.sum()),
                           "bs_recall": float(cov[has_bs].mean()),
                           "b3_share": float(b3.mean()),
                           "b3_with_act4": float(ac[b3, 3].mean()) if b3.any() else np.nan,
                           "b6_share": float(b6.mean()),
                           "b6_only": int((b6 & ~mt.any(axis=1)).sum())})
    spl = pd.DataFrame(split_rows)
    spl.to_csv(OUT / "measure_split.csv", index=False, float_format="%.3f")
    # 1 社 1 行の対照表(主モデル)
    ym = gens[MAIN]
    rm, _ = ratios(ym, members, idx)
    am = acts[MAIN]
    rs_m = resolved(ym)
    comp_rows = []
    jac = []
    for i, doc in enumerate(order):
        code = code_of.get(doc, "")
        t = tags.loc[doc]
        ck = [k for k in CONCERNS if t[k]]
        mk = [k for k in MEASURES if t[k]]
        nset = {j for j in range(5) if mt[i, j]}
        pset = {j for j in range(5) if am[i, j]}
        uni = nset | pset
        jac.append(len(nset & pset) / len(uni) if uni else np.nan)
        d = ym[i] - x0[i]
        change = (f"純資産 {pct(float(x0[i] @ na_c))}→{pct(float(ym[i] @ na_c))}、"
                  f"流動比率 {f3(r0['流動比率'][i])}→{f3(rm['流動比率'][i])}、"
                  f"有利子負債 {pct(float(debt(x0[i:i + 1])[0]))}→"
                  f"{pct(float(debt(ym[i:i + 1])[0]))}、"
                  f"払込資本 Δ{float(sum(d[idx[n]] for n in PAID)):+.3f}、"
                  f"利益剰余金 Δ{float(d[idx[RE]]):+.3f}")
        bs_concerns = [k for k in ck if k != "A5 BS外(損益・CF)"]
        res_txt = ("懸念解消 " + "・".join(f"{k.split()[0]}{'○' if rs_m[k][i] else '×'}"
                                         for k in bs_concerns)) if bs_concerns else "BS の懸念なし"
        hit = [ACTIONS[j][0] for j in sorted(nset & pset)]
        miss = [ACT_TO_MEASURE[j].split()[0] for j in sorted(nset - pset)]
        extra_a = [ACTIONS[j][0] for j in sorted(pset - nset)]
        note_out = [k.split()[0] for k in mk if k in ("B3 増資", "B6 BS外(P/L改革)")]
        judge = (f"{res_txt} / 策一致 {'・'.join(hit) or 'なし'} / 乖離: 未処方 "
                 f"{'・'.join(miss) or 'なし'}、注記にない処方 {'・'.join(extra_a) or 'なし'}"
                 + (f"、資本イベント・BS外の策 {'・'.join(note_out)}" if note_out else ""))
        comp_rows.append({
            "docID": doc, "企業名": filer.get(doc, ""), "コード": code,
            "業種": ind.labels([code])[0],
            "GC注記の懸念要因": "・".join(k.split()[0] for k in ck) or "なし",
            "GC注記の対応策": "・".join(k.split()[0] for k in mk) or "なし",
            "注記の要点": " ".join(s for s in (t["concern_excerpt"], t["measure_excerpt"]) if s),
            "生成BSの主要変化": change,
            "モデルの処方": "".join(ACTIONS[j][0] for j in range(5) if am[i, j]) or "なし",
            "整合性判定": judge, "jaccard": jac[-1], "n_note_bs": len(nset),
            "n_match": len(nset & pset)})
    cdf = pd.DataFrame(comp_rows)
    cdf.to_csv(OUT / "gc_note_all55_comparison.csv", index=False, float_format="%.3f")
    head = ("| 企業名 | コード | 業種 | GC注記の懸念要因 | GC注記の対応策 | 注記の要点(抜粋) "
            "| 生成BSの主要変化(主モデル) | モデルの処方 | 整合性判定 |")
    md = ["# class 2 の 55 社: GC 注記と生成 BS の対照表(ステージ86)", "",
          "懸念: A1 債務超過・A2 資金繰り・A3 有利子負債・A4 資産の毀損・A5 BS 外(損益・CF)。"
          "対応策: B1 有利子負債・B2 手元資金・B3 増資・B4 減資・B5 資産売却・B6 BS 外(P/L 改革)。",
          "処方(主モデル、τ = 0.01): ① 有利子負債の圧縮・② 現預金の増強・③ 減資・④ 増資・"
          "⑤ 営業資産の圧縮。タグは `criteria_stage86.md` §3 の辞書による機械的な判定。"
          "抜粋は原文の 1〜2 文(120 字以内)。", "", head, "|---|---|---|---|---|---|---|---|---|"]
    for _, r_ in cdf.iterrows():
        md.append("| " + " | ".join(str(r_[c]).replace("|", "/") for c in (
            "企業名", "コード", "業種", "GC注記の懸念要因", "GC注記の対応策", "注記の要点",
            "生成BSの主要変化", "モデルの処方", "整合性判定")) + " |")
    (OUT / "gc_note_all55_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    # 代表事例
    cd = cdf.dropna(subset=["jaccard"])
    good = cd.sort_values(["jaccard", "n_match", "docID"], ascending=[False, False, True]).head(3)
    bad = cd[cd["n_note_bs"] >= 2].sort_values(["jaccard", "n_note_bs", "docID"],
                                               ascending=[True, False, True]).head(3)
    # 手作業の確認
    man_lines: list[str] = []
    mpath = OUT / "manual_check.csv"
    if mpath.exists():
        man = pd.read_csv(mpath, dtype={"docID": str}).set_index("docID")
        cols = [*CONCERNS, *MEASURES]
        agree = {c: float((man[c].astype(bool) == tags.loc[man.index, c]).mean()) for c in cols}
        tot = float(np.mean([agree[c] for c in cols]))
        man_lines = [f"手作業の確認({len(man)} 社、criteria §6)、"
                     f"辞書のタグとの一致率: 全体 {pct(tot)}。"
                     "タグごと: " + "、".join(f"{c.split()[0]} {pct(v)}" for c, v in agree.items())
                     + "。"]
        diff_rows = [(d_, c) for d_ in man.index for c in cols
                     if bool(man.loc[d_, c]) != bool(tags.loc[d_, c])]
        if diff_rows:
            man_lines.append("不一致: " + "、".join(
                f"{filer.get(d_, d_)} の {c.split()[0]}(手 {'あり' if man.loc[d_, c] else 'なし'}"
                f"・辞書 {'あり' if tags.loc[d_, c] else 'なし'})" for d_, c in diff_rows) + "。")
    # レポート
    rep = ["# ステージ86 報告: GC 注記の懸念要因・対応策と、生成 BS の変化の全社照合", "",
           "規則は `criteria_stage86.md`(コミット 991dcc4、計算の前に記録)。"
           "数値は小数第 3 位、割合は % で小数第 1 位。", "", "<!-- 要約(手で書く) -->", "",
           "## 1. 原文の取得", "",
           f"55 社中 {sum(r['element'] != 'なし' for r in raw)} 社で、"
           "ローカルの XBRL(`data/raw/documents/`)"
           f"から GC 注記の原文を取得した(連結 {sum(r['element'] == '連結' for r in raw)} 社、"
           f"個別 {sum(r['element'] == '個別' for r in raw)} 社)。"
           "EDINET からの追加の取得はしていない。"
           f"懸念と対応策の部分に分割できなかった注記は {n_unsplit} 社(全文を両方に使った)。", "",
           *man_lines, "", "## 2. タグの件数", "", "| タグ | 社数 | 割合 |", "|---|---:|---:|"]
    for k in [*CONCERNS, *MEASURES]:
        rep.append(f"| {k} | {int(tags[k].sum())} | {pct(float(tags[k].mean()))} |")
    rep += ["", "## 3-1. 懸念の解消(タグが付いた群 / 付いていない群)", "",
            "| 懸念 | 社数 | " + " | ".join(SINGLE) + " |", "|---|---:|" + "---|" * len(SINGLE)]
    for k in CONCERNS:
        sub = res[res["concern"] == k].set_index("model")
        rep.append(f"| {k} | {int(sub['n_tag'].iloc[0])} | " + " | ".join(
            f"{pct(sub.loc[m, 'rate_tag'])} / {pct(sub.loc[m, 'rate_untag'])}" for m in SINGLE)
                   + " |")
    rep += ["", "判定: A1 = 純資産 > 0、A2 = Δ現金 ≥ 0.01 または流動比率が 1.0 以上に上がる、"
            "A3 = 有利子負債の水準が 0.01 以上減る、A4 = 処方 ⑤、"
            "A5 = Δ利益剰余金 ≥ 0.01 または Δ純資産 ≥ 0.01。"
            "**A5 は損益・キャッシュ・フローの問題で、モデルの対象外**"
            "(BS 上の余力を見るだけ)。", "",
            "| 系列 | A1 群の自己資本比率の改善幅(中央値) "
            "| A3 群のネット有利子負債/総資産の低下幅(中央値) |",
            "|---|---:|---:|"]
    for m in SINGLE:
        sub = res[res["model"] == m].set_index("concern")
        rep.append(f"| {m} | {f3(sub.loc['A1 債務超過', 'extra'])} "
                   f"| {f3(sub.loc['A3 有利子負債', 'extra'])} |")
    rep += ["", "## 3-2. 注記の対応策と、モデルの処方の一致", "",
            "| 系列 | 処方 | 注記の策 | 処方の社数 | 注記の社数(基準率) "
            "| 適合率 | 再現率 | 一致率 |",
            "|---|---|---|---:|---|---:|---:|---:|"]
    for _, r_ in match.iterrows():
        rep.append(f"| {r_['model']} | {r_['action']} | {r_['measure']} | {r_['n_model']} "
                   f"| {r_['n_note']}({pct(r_['base'])}) | {pct(r_['precision'])} "
                   f"| {pct(r_['recall'])} | {pct(r_['agree'])} |")
    rep += ["", "切り分け:", "",
            "| 系列 | BS で表せる策(B1・B2・B4・B5)を書いた社数 | その再現率(企業平均) "
            "| B3 増資を書いた割合 | うち処方 ④ あり "
            "| B6 P/L 改革を書いた割合 | 策が B6 だけの社数 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r_ in spl.iterrows():
        rep.append(f"| {r_['model']} | {r_['n_bs']} | {pct(r_['bs_recall'])} "
                   f"| {pct(r_['b3_share'])} "
                   f"| {pct(r_['b3_with_act4'])} | {pct(r_['b6_share'])} | {r_['b6_only']} |")
    rep += ["", "## 4. 代表事例(criteria §5 の規則で選んだもの、主モデル)", ""]
    bad_title = "乖離した例(注記の BS の策が 2 つ以上で、Jaccard の下位 3 社)"
    for title, sub in (("一致した例(Jaccard の上位 3 社)", good), (bad_title, bad)):
        rep += [f"### {title}", ""]
        for _, r_ in sub.iterrows():
            rep += [f"#### {r_['企業名']}({r_['コード']}、{r_['業種']}、"
                    f"Jaccard {f3(r_['jaccard'])})", "",
                    f"- 懸念: {r_['GC注記の懸念要因']} / 対応策: {r_['GC注記の対応策']}",
                    f"- 注記の要点: {r_['注記の要点']}",
                    f"- 生成 BS: {r_['生成BSの主要変化']}",
                    f"- 処方: {r_['モデルの処方']} / {r_['整合性判定']}", "",
                    f"<!-- 解説: {r_['docID']} -->", ""]
    rep += ["全 55 社の対照表: `gc_note_all55_comparison.md`。", "", "<!-- 考察(手で書く) -->", ""]
    (OUT / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
