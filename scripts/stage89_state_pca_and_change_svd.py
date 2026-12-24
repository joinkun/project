#!/usr/bin/env python
"""ステージ89: 状態空間の重み付き中心化 PCA(左)と変化空間の原点保持 SVD(右)の統合図
(scipy・matplotlib のプロセス)。

規則は ``results/stage89/criteria_stage89.md``。新しい生成はしない
(バックテストはステージ85、2024 年度の対象はステージ83 の生成。読み込みはステージ88 と共通)。

出力: ``results/stage89/report.md``(要約・図の読み方・考察は手で書き足す欄を残す)、
``state_pca_and_change_svd_biplot.png``、``state_pca_and_change_svd_c2_strata.png``、集計の CSV。

    uv run python scripts/stage89_state_pca_and_change_svd.py

注意: 再実行すると、report.md の手で書いた欄が消える。
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.linalg import subspace_angles  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402
from stage82_final import f3, pct  # noqa: E402
from stage88_svd_biplot_audit import (  # noqa: E402
    C_GEN,
    C_LOAD,
    C_ROUGH,
    C_SAFE,
    C_STAG,
    C_STRATA,
    EN,
    EN_STRATA,
    M_STRATA,
    STRATA,
    Data,
    _arrow,
    comp,
    load,
    svd_oriented,
)

OUT = Path("results/stage89")
B_AXIS, B_CI = 1000, 2000
FONT = 8.0


def wpca(x: np.ndarray, w: np.ndarray, mh: np.ndarray, md: np.ndarray
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """重み付き中心化 PCA。平均・特異値・V(列 = 軸)。軸の向きは criteria §2.1。"""
    w = w / w.sum()
    mu = w @ x
    _u, s, vt = np.linalg.svd(np.sqrt(w)[:, None] * (x - mu), full_matrices=False)
    v = vt.T.copy()
    d = mh - md
    if d @ v[:, 0] < 0:
        v[:, 0] *= -1
    if d @ v[:, 1] > 0:
        v[:, 1] *= -1
    out_mu: np.ndarray = mu
    return out_mu, s, v


def axis_angles(v: np.ndarray, vb: np.ndarray) -> tuple[float, float, float]:
    a1 = float(np.degrees(np.arccos(min(1.0, abs(float(v[:, 0] @ vb[:, 0]))))))
    a2 = float(np.degrees(np.arccos(min(1.0, abs(float(v[:, 1] @ vb[:, 1]))))))
    return a1, a2, float(np.degrees(subspace_angles(v[:, :2], vb[:, :2]).max()))


def summarize_angles(angs: list[tuple[float, float, float]]) -> str:
    a = np.array(angs)
    return "・".join(f"{k} 中央値 {np.median(a[:, j]):.1f}° / 95% 点 "
                    f"{np.quantile(a[:, j], 0.95):.1f}°"
                    for j, k in enumerate(("第 1 軸", "第 2 軸", "部分空間の最大主角度")))


@dataclass
class Version:
    key: str
    rec: np.ndarray
    safe: np.ndarray
    rough: np.ndarray
    stag: np.ndarray


def versions(d: Data) -> tuple[list[Version], np.ndarray, str]:
    codes = np.array(d.codes)
    rec_dup = d.rec & np.isin(codes, codes[d.stag])
    if rec_dup.sum() != 3:
        raise ValueError(f"重複する企業が 3 社でない: {rec_dup.sum()}")
    info = "、".join(f"{c}({'安全' if s else '荒療治'})" for c, s in
                    zip(codes[rec_dup], d.safe[rec_dup], strict=True))
    main = Version("主(重複は滞留のみ)", d.rec & ~rec_dup, d.safe & ~rec_dup, d.rough & ~rec_dup,
                   d.stag)
    s88 = Version("ステージ88 準拠", d.rec, d.safe, d.rough, d.stag)
    return [main, s88], rec_dup, info


def main() -> None:  # noqa: PLR0915
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    a_coef = d.members["jppfs_cor_Assets"]
    vers, rec_dup, dup_info = versions(d)
    vm = vers[0]
    x0, x1, yg = d.bx0, d.bx1, comp(d.by, a_coef)
    t0, t1 = d.tx0, comp(d.ty, a_coef)
    dr, dg, dt = x1 - x0, yg - x0, t1 - t0
    rep: list[str] = [
        "# ステージ89 報告: 状態空間の中心化 PCA(左)と変化空間の原点保持 SVD(右)の統合図", "",
        "規則は `criteria_stage89.md`(コミット 913d525、計算の前に記録)。"
        "数値は小数第 3 位、割合は % で小数第 1 位、角度は度で小数第 1 位。",
        "左右とも標準化しない(総資産の構成と、その差)。新しい生成はしていない。"
        "`results/stage75`〜`stage88` は変更していない。", "", "<!-- 要約(手で書く) -->", "",
        "## 0. データ", "",
        f"- 重複する 3 社: {dup_info}。主の集計では回復群から除き、滞留群だけに入れる。",
        *[f"- {v.key}: 回復群 {int(v.rec.sum())}(安全 {int(v.safe.sum())}・荒療治 "
          f"{int(v.rough.sum())})、滞留群 {int(v.stag.sum())}。" for v in vers],
        "- 2024 年度の対象 54 社(極楽湯 HD を除く): "
        + "、".join(f"{s} {int((d.tstrat == s).sum())}" for s in STRATA) + "。",
        *[f"- {n}" for n in d.notes], ""]
    # ===================== 左: 状態 PCA =====================
    xh = d.xh
    dist = np.vstack([x0[~rec_dup], t0])
    mh, md = xh.mean(axis=0), dist.mean(axis=0)
    xs = np.vstack([xh, dist])
    ws = np.concatenate([np.full(len(xh), 0.5 / len(xh)), np.full(len(dist), 0.5 / len(dist))])
    mu_w, s_w, v_w = wpca(xs, ws, mh, md)
    mu_h, s_h, v_h = wpca(xh, np.ones(len(xh)), mh, md)
    a_w = np.sqrt(ws / ws.sum())[:, None] * (xs - mu_w)
    a_h = (xh - mu_h) / np.sqrt(len(xh))
    rng = np.random.default_rng(0)
    ang_w, ang_h = [], []
    for _ in range(B_AXIS):
        ih = rng.integers(0, len(xh), len(xh))
        idd = rng.integers(0, len(dist), len(dist))
        xb = np.vstack([xh[ih], dist[idd]])
        _m, _s, vb = wpca(xb, ws, xh[ih].mean(axis=0), dist[idd].mean(axis=0))
        ang_w.append(axis_angles(v_w, vb))
        _m, _s, vb = wpca(xh[ih], np.ones(len(xh)), xh[ih].mean(axis=0), md)
        ang_h.append(axis_angles(v_h, vb))
    rep += ["## 1. 左: 状態空間の中心化 PCA(標準化なし)", "", "### 1.1 ランク・寄与率・安定性", "",
            "| 基底 | 行列 | 数値ランク | 上位 5 成分の寄与率 | 累積寄与率 k = 1〜5 |",
            "|---|---|---:|---|---|"]
    for key, a_, s_ in (("主: 重み付き(健全 0.5 : 苦境の始点 0.5)", a_w, s_w),
                        ("比較: 健全企業だけ", a_h, s_h)):
        e = s_ ** 2 / (s_ ** 2).sum()
        rep.append(f"| {key} | {a_.shape[0]}×{a_.shape[1]} | {np.linalg.matrix_rank(a_)} | "
                   + " / ".join(pct(v) for v in e[:5]) + " | "
                   + " / ".join(pct(v) for v in np.cumsum(e)[:5]) + " |")
    rep += ["", f"ブートストラップ({B_AXIS} 回、群の中で復元抽出)のずれの角度:",
            f"- 重み付き: {summarize_angles(ang_w)}",
            f"- 健全企業だけ: {summarize_angles(ang_h)}", ""]
    # 苦境 → 健全の移動を捉えるか
    sm = vm.safe
    d1 = mh - md
    d2 = x1[sm].mean(axis=0) - x0[sm].mean(axis=0)
    rep += ["**苦境 → 健全の移動を 2 次元で捉える割合**(‖V₂ᵀ d‖ / ‖d‖):", "",
            "| 基底 | d₁ = 健全の平均 − 苦境の始点の平均 "
            "| d₂ = 安全な回復の平均の移動(主の 69 社の版) |",
            "|---|---:|---:|"]
    for key, vb_ in (("重み付き", v_w), ("健全企業だけ", v_h)):
        rep.append(f"| {key} | {pct(np.linalg.norm(vb_[:, :2].T @ d1) / np.linalg.norm(d1))} "
                   f"| {pct(np.linalg.norm(vb_[:, :2].T @ d2) / np.linalg.norm(d2))} |")
    load_rows = []
    for key, vb_ in (("重み付き", v_w), ("健全企業だけ", v_h)):
        ln = np.linalg.norm(vb_[:, :2], axis=1)
        for j in np.argsort(-ln):
            load_rows.append({"basis": key, "account": d.ja.get(d.names[j], d.names[j]),
                              "v1": vb_[j, 0], "v2": vb_[j, 1], "norm2": ln[j]})
    ldf = pd.DataFrame(load_rows)
    rep += ["", "### 1.2 科目のローディング(‖V_(a,1:2)‖ の上位 8)", ""]
    for key in ("重み付き", "健全企業だけ"):
        sub = ldf[ldf["basis"] == key].head(8)
        rep += [f"**{key}**(PC1 の正 = 健全の側、PC2 の負 = 健全の側):", "",
                "| 科目 | PC1 | PC2 | 2 次元の長さ |", "|---|---:|---:|---:|"]
        rep += [f"| {r_['account']} | {f3(r_['v1'])} | {f3(r_['v2'])} | {f3(r_['norm2'])} |"
                for _, r_ in sub.iterrows()]
        rep.append("")

    def proj(p: np.ndarray) -> np.ndarray:
        out: np.ndarray = (p - mu_w) @ v_w[:, :2]
        return out
    ph = proj(xh)
    kde = gaussian_kde(ph.T)
    lev50, lev90 = np.quantile(kde(ph.T), 0.50), np.quantile(kde(ph.T), 0.10)

    def inside(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dens = kde(proj(p).T)
        return dens >= lev50, dens >= lev90

    def state_groups(v: Version) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {"安全な回復(実績)": (x0[v.safe], x1[v.safe]),
                "安全の始点からの生成": (x0[v.safe], yg[v.safe]),
                "荒療治の回復(実績)": (x0[v.rough], x1[v.rough]),
                "荒療治の始点からの生成": (x0[v.rough], yg[v.rough]),
                "滞留群(実績)": (x0[v.stag], x1[v.stag]),
                "参考: 回復群の始点の全体からの生成": (x0[v.rec], yg[v.rec]),
                "参考: 滞留群の始点からの生成": (x0[v.stag], yg[v.stag])}
    sg_rows = []
    for v in vers:
        groups = state_groups(v)
        if v is vm:
            groups |= {f"2024: {s}(生成)": (t0[d.tstrat == s], t1[d.tstrat == s])
                       for s in STRATA}
        for gk, (p0, p1) in groups.items():
            c0, c1 = proj(p0).mean(axis=0), proj(p1).mean(axis=0)
            mv = p1 - p0
            fid = (((mv @ v_w[:, :2]) ** 2).sum(axis=1)
                   / np.where((mv ** 2).sum(axis=1) > 0, (mv ** 2).sum(axis=1), np.nan))
            i50s, i90s = inside(p0)
            i50e, i90e = inside(p1)
            sg_rows.append({"version": v.key, "group": gk, "n": len(p0), "s1": c0[0], "s2": c0[1],
                            "e1": c1[0], "e2": c1[1], "fid_med": float(np.nanmedian(fid)),
                            "hdr50_start": i50s.mean(), "hdr50_end": i50e.mean(),
                            "hdr90_start": i90s.mean(), "hdr90_end": i90e.mean()})
    sgdf = pd.DataFrame(sg_rows)
    sgdf.to_csv(OUT / "state_groups.csv", index=False, float_format="%.4f")
    rep += ["### 1.3 群の重心・移動の 2 次元の忠実度・健全企業の HDR への到達率", "",
            "忠実度 = 企業ごとの ‖V₂ᵀ(終点 − 始点)‖² / ‖終点 − 始点‖² の中央値"
            "(移動のうち 2 次元に乗る割合)。HDR は 2 次元の射影での健全企業の最高密度領域。", "",
            "| 版 | 群 | 社数 | 始点の重心 | 終点の重心 | 忠実度 | HDR 50% 始点 → 終点 "
            "| HDR 90% 始点 → 終点 |", "|---|---|---:|---|---|---:|---|---|"]
    for _, r_ in sgdf.iterrows():
        rep.append(f"| {r_['version']} | {r_['group']} | {r_['n']} "
                   f"| ({f3(r_['s1'])}, {f3(r_['s2'])}) | ({f3(r_['e1'])}, {f3(r_['e2'])}) "
                   f"| {pct(r_['fid_med'])} | {pct(r_['hdr50_start'])} → {pct(r_['hdr50_end'])} "
                   f"| {pct(r_['hdr90_start'])} → {pct(r_['hdr90_end'])} |")
    hp = ph.mean(axis=0)
    rep += ["", f"参考: 健全企業の重心 ({f3(hp[0])}, {f3(hp[1])})。", ""]
    # 安全な回復と生成の終点の重心
    rep += ["**安全な回復の終点の重心と、同じ始点からの生成の終点の重心**:", "",
            "| 版 | 社数 | 2 次元の距離 [95% CI] | 32 次元の距離 | 安全な回復の移動の 2 次元の長さ "
            "| 距離 / 移動の長さ | HDR 50% の到達率の差(生成 − 実績)[95% CI] |",
            "|---|---:|---|---:|---:|---:|---|"]
    for v in vers:
        m = v.safe
        e_r, e_g = proj(x1[m]), proj(yg[m])
        dist2 = float(np.linalg.norm(e_g.mean(axis=0) - e_r.mean(axis=0)))
        dist32 = float(np.linalg.norm(yg[m].mean(axis=0) - x1[m].mean(axis=0)))
        mv2 = float(np.linalg.norm(e_r.mean(axis=0) - proj(x0[m]).mean(axis=0)))
        i_r, i_g = inside(x1[m])[0], inside(yg[m])[0]
        rng = np.random.default_rng(0)
        bd, bh = [], []
        for _ in range(B_CI):
            ii = rng.integers(0, int(m.sum()), int(m.sum()))
            bd.append(float(np.linalg.norm(e_g[ii].mean(axis=0) - e_r[ii].mean(axis=0))))
            bh.append(float(i_g[ii].mean() - i_r[ii].mean()))
        lo, hi = np.quantile(bd, (0.025, 0.975))
        hlo, hhi = np.quantile(bh, (0.025, 0.975))
        rep.append(f"| {v.key} | {int(m.sum())} | {f3(dist2)} [{f3(lo)}, {f3(hi)}] | {f3(dist32)} "
                   f"| {f3(mv2)} | {f3(dist2 / mv2)} | {pct(i_g.mean() - i_r.mean())} "
                   f"[{pct(hlo)}, {pct(hhi)}] |")
    rep.append("")
    # 事後: 健全企業だけの基底で同じ指標
    ph_h = (xh - mu_h) @ v_h[:, :2]
    kde_h = gaussian_kde(ph_h.T)
    lev50_h = np.quantile(kde_h(ph_h.T), 0.50)
    rep += ["**事後(計算の後に追加)**: 健全企業だけの基底で、同じ群の移動の忠実度と HDR 50% の"
            "到達率(終点)を出し、重み付きの基底と並べる(主の 69 社の版)。", "",
            "| 群 | 社数 | 忠実度 重み付き / 健全だけ "
            "| HDR 50% の到達率(終点)重み付き / 健全だけ |",
            "|---|---:|---|---|"]
    groups_ph = state_groups(vm) | {f"2024: {s}(生成)": (t0[d.tstrat == s], t1[d.tstrat == s])
                                    for s in STRATA}
    for gk, (p0, p1) in groups_ph.items():
        mv = p1 - p0
        nn = np.where((mv ** 2).sum(axis=1) > 0, (mv ** 2).sum(axis=1), np.nan)
        fw = float(np.nanmedian(((mv @ v_w[:, :2]) ** 2).sum(axis=1) / nn))
        fh = float(np.nanmedian(((mv @ v_h[:, :2]) ** 2).sum(axis=1) / nn))
        hw = float(inside(p1)[0].mean())
        hh = float((kde_h(((p1 - mu_h) @ v_h[:, :2]).T) >= lev50_h).mean())
        rep.append(f"| {gk} | {len(p0)} | {pct(fw)} / {pct(fh)} | {pct(hw)} / {pct(hh)} |")
    rep.append("")
    # ===================== 右: 変化 SVD =====================
    s88 = pd.read_csv("results/stage88/svd_loadings.csv")
    s88 = s88[s88["basis"] == "M_raw"].set_index("name").reindex(d.names)
    bases: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for v in vers:
        m_ = np.vstack([dr[v.rec], dg[v.rec]])
        s_, vv = svd_oriented(m_)
        bases[v.key] = (m_, s_, vv)
    _m88, _s88, v88 = bases[vers[1].key]
    if not np.allclose(v88[:, :2], s88[["v1", "v2"]].to_numpy(float), atol=1e-3):
        raise ValueError("ステージ88 の M_raw の基底を再現できない")
    m_d, s_d, v_d = bases[vm.key]
    rep += ["## 2. 右: 変化空間の原点保持 SVD(標準化なし)", "",
            "ステージ88 に準じた版(72 + 72)の V の上位 2 軸は、ステージ88 の `svd_loadings.csv`"
            "(M_raw)と一致した(許容誤差 10⁻³)。", "",
            "| 版 | 行列 | 数値ランク | 累積寄与率 k = 1〜5 | ブートストラップのずれ(1,000 回) |",
            "|---|---|---:|---|---|"]
    for v in vers:
        m_, s_, vv = bases[v.key]
        ir = np.flatnonzero(v.rec)
        rng = np.random.default_rng(0)
        angs = []
        for _ in range(B_AXIS):
            ii = rng.choice(ir, len(ir))
            _s, vb = svd_oriented(np.vstack([dr[ii], dg[ii]]))
            angs.append(axis_angles(vv, vb))
        e = np.cumsum(s_ ** 2) / (s_ ** 2).sum()
        rep.append(f"| {v.key} | {m_.shape[0]}×{m_.shape[1]} | {np.linalg.matrix_rank(m_)} | "
                   + " / ".join(pct(x_) for x_ in e[:5]) + f" | {summarize_angles(angs)} |")
    pa = np.degrees(subspace_angles(v_d[:, :2], v88[:, :2]))
    rep += ["", "主の基底とステージ88 に準じた基底の上位 2 軸の主角度: "
            + " / ".join(f"{a:.1f}°" for a in pa) + "。", "",
            "**科目のローディング**(主の基底、‖V_(a,1:2)‖ の上位 8):", "",
            "| 科目 | SVD1 | SVD2 | 2 次元の長さ |", "|---|---:|---:|---:|"]
    ln = np.linalg.norm(v_d[:, :2], axis=1)
    for j in np.argsort(-ln)[:8]:
        rep.append(f"| {d.ja.get(d.names[j], d.names[j])} | {f3(v_d[j, 0])} | {f3(v_d[j, 1])} "
                   f"| {f3(ln[j])} |")
    ch_rows = []
    for v in vers:
        vv = bases[v.key][2]
        groups_d = {"安全の始点からの生成": dg[v.safe], "安全な回復(実績)": dr[v.safe],
                    "荒療治の回復(実績)": dr[v.rough], "滞留群(実績)": dr[v.stag],
                    "参考: 回復群の始点の全体からの生成": dg[v.rec],
                    "参考: 滞留群の始点からの生成": dg[v.stag]}
        if v is vm:
            groups_d |= {f"2024: {s}(生成)": dt[d.tstrat == s] for s in STRATA}
        safe_len = float(np.linalg.norm((dr[v.safe] @ vv[:, :2]).mean(axis=0)))
        for gk, z in groups_d.items():
            p = z @ vv[:, :2]
            mu = p.mean(axis=0)
            ch_rows.append({"version": v.key, "group": gk, "n": len(z), "x": mu[0], "y": mu[1],
                            "len2": float(np.linalg.norm(mu)),
                            "angle": float(np.degrees(np.arctan2(mu[1], mu[0]))),
                            "ratio_safe": float(np.linalg.norm(mu)) / safe_len,
                            "energy_med": float(np.median((p ** 2).sum(axis=1)
                                                          / (z ** 2).sum(axis=1)))})
    chdf = pd.DataFrame(ch_rows)
    chdf.to_csv(OUT / "change_groups.csv", index=False, float_format="%.4f")
    rep += ["", "### 2.1 群の平均の変化ベクトル", "",
            "エネルギー = 企業ごとの ‖V₂ᵀ Δ‖² / ‖Δ‖² の中央値。"
            "長さの比は、同じ版の安全な回復の平均ベクトル"
            "の 2 次元の長さに対する比。", "",
            "| 版 | 群 | 社数 | SVD1 | SVD2 | 長さ | 角度 | 長さの比(対 安全) | エネルギー |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r_ in chdf.iterrows():
        rep.append(f"| {r_['version']} | {r_['group']} | {r_['n']} | {f3(r_['x'])} | {f3(r_['y'])} "
                   f"| {f3(r_['len2'])} | {r_['angle']:.1f}° | {f3(r_['ratio_safe'])} "
                   f"| {pct(r_['energy_med'])} |")
    rep.append("")
    ldf.to_csv(OUT / "state_loadings.csv", index=False, float_format="%.4f")
    # ===================== 図 =====================
    notes_main = draw_main(d, vm, proj, ph, kde, (lev50, lev90), v_w, v_d, x0, x1, yg, dr, dg)
    notes_c2 = draw_strata(d, proj, ph, kde, (lev50, lev90), v_w, v_d, t0, t1, dt)
    rep += ["## 3. 図", "", "### 3.1 統合図(バックテスト、主の 69 社の版)", "",
            "![](state_pca_and_change_svd_biplot.png)", ""]
    rep += [f"- {n}" for n in notes_main]
    rep += ["", "<!-- 図 1 の読み方(手で書く) -->", "", "### 3.2 2024 年度の対象 54 社の 3 層", "",
            "![](state_pca_and_change_svd_c2_strata.png)", ""]
    rep += [f"- {n}" for n in notes_c2]
    rep += ["", "<!-- 図 2 の読み方(手で書く) -->", "",
            "## 4. ステージ88 の財務比率の地図との比較", "", "<!-- 比較と提案(手で書く) -->", "",
            "## 5. 考察", "", "<!-- 考察(手で書く) -->", ""]
    (OUT / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


# ---------------------------------------------------------------- 描画
Proj = Callable[[np.ndarray], np.ndarray]
LABEL_MIN = 0.15  # ローディングの長さが最大の 15% 未満の科目は、矢印だけ描き名前は注記に回す(事後)


def _frame(points: list[np.ndarray], q: float) -> tuple[np.ndarray, np.ndarray]:
    p = np.vstack(points)
    lo = np.minimum(np.quantile(p, q, axis=0), 0.0)
    hi = np.maximum(np.quantile(p, 1 - q, axis=0), 0.0)
    pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def _out(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    out: np.ndarray = ~((p >= lo) & (p <= hi)).all(axis=1)
    return out


def _loadings(ax: Axes, d: Data, v2: np.ndarray, lo: np.ndarray, hi: np.ndarray,
              frac: float, origin: np.ndarray | None = None) -> tuple[float, list[str]]:
    """上位 8 科目のローディングの矢印。共通の倍率と、名前を省いた科目を返す。"""
    o = np.zeros(2) if origin is None else origin
    half = 0.5 * float(min(hi - lo))
    ln = np.linalg.norm(v2, axis=1)
    top = np.argsort(-ln)[:8]
    c = frac * half / float(ln[top].max())
    placed: list[tuple[float, float, str]] = []
    gap = 0.06 * float(hi[1] - lo[1])
    small: list[str] = []
    for j in top[np.argsort(-(v2[top, 1]))]:
        tip = o + v2[j] * c
        ax.annotate("", xy=(float(tip[0]), float(tip[1])), xytext=(float(o[0]), float(o[1])),
                    arrowprops={"arrowstyle": "-|>", "color": C_LOAD, "lw": 0.9,
                                "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0}, zorder=4)
        if ln[j] < LABEL_MIN * ln[top].max():
            small.append(EN[d.names[j]])
            continue
        u = v2[j] / ln[j]
        tx, ty = float(tip[0] + 0.03 * half * u[0]), float(tip[1] + 0.03 * half * u[1])
        ha = "left" if u[0] >= 0 else "right"
        xr = float(hi[0] - lo[0])
        if ha == "right" and tx - float(lo[0]) < 0.18 * xr:  # 枠の端に近いときは内側に置く
            ha, tx = "left", float(tip[0]) + 0.015 * xr
        elif ha == "left" and float(hi[0]) - tx < 0.18 * xr:
            ha, tx = "right", float(tip[0]) - 0.015 * xr
        for px, py, pha in placed:
            if pha == ha and abs(py - ty) < gap and abs(px - tx) < 0.5 * half:
                ty = py - gap
        placed.append((tx, ty, ha))
        ax.text(tx, ty, EN[d.names[j]], fontsize=FONT, color=C_LOAD, zorder=9, ha=ha, va="center",
                clip_on=True,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 0.5})
    return c, small


def _centroid_arrow(ax: Axes, c0: np.ndarray, c1: np.ndarray, col: str, lw: float, ls: str,
                    lo: np.ndarray, hi: np.ndarray, name: str, notes: list[str] | None) -> None:
    q0, q1 = np.clip(c0, lo, hi), np.clip(c1, lo, hi)
    if np.allclose(q0, q1):
        return
    _arrow(ax, q0, q1, col, lw, ls, head=17)
    clipped = not (np.allclose(q0, c0) and np.allclose(q1, c1))
    if clipped:
        if notes is not None:
            notes.append(f"{name}: centroid outside the frame (start ({c0[0]:.2f}, {c0[1]:.2f}),"
                         f" end ({c1[0]:.2f}, {c1[1]:.2f})); arrow clipped, open circle")
        for q, c in ((q0, c0), (q1, c1)):
            if not np.allclose(q, c):
                ax.scatter([q[0]], [q[1]], s=70, facecolor="white", edgecolor=col, lw=1.8,
                           zorder=8)
    if np.allclose(q0, c0):
        ax.scatter([q0[0]], [q0[1]], s=40, color=col, edgecolor="white", lw=1.2, zorder=8)


def _background(ax: Axes, ph: np.ndarray, kde: gaussian_kde, lev: tuple[float, float],
                lo: np.ndarray, hi: np.ndarray) -> None:
    ax.scatter(ph[:, 0], ph[:, 1], s=3, color="#9a9a9a", alpha=0.10, lw=0, zorder=1)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    gz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contour(gx, gy, gz, levels=sorted(lev), colors=["#9a9a9a", "#6f6f6f"],
               linewidths=[0.8, 1.0], zorder=2)


def _thin(ax: Axes, p0: np.ndarray, p1: np.ndarray, col: str) -> None:
    ax.quiver(p0[:, 0], p0[:, 1], p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1], angles="xy",
              scale_units="xy", scale=1, color=col, alpha=0.15, width=0.0022, zorder=3)


def _mean_scale(means: list[np.ndarray], lo: np.ndarray, hi: np.ndarray) -> float:
    half = 0.5 * float(min(hi - lo))
    longest = max(float(np.linalg.norm(m)) for m in means)
    return 1.0 if longest >= 0.3 * half else 0.6 * half / longest


def _finish_state(ax: Axes, lo: np.ndarray, hi: np.ndarray, title: str) -> None:
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("PC 1 of state composition (weighted centered PCA)  →  healthy side",
                  fontsize=FONT + 1)
    ax.set_ylabel("PC 2 (healthy side down)", fontsize=FONT + 1)
    ax.set_title(title, fontsize=FONT + 2, loc="left")


def _state_panel(ax: Axes, d: Data, ph: np.ndarray, kde: gaussian_kde,  # noqa: PLR0913
                 lev: tuple[float, float], v_w: np.ndarray,
                 arrows: list[tuple[str, np.ndarray, np.ndarray, str, str]], thin: list[int],
                 lo: np.ndarray, hi: np.ndarray, notes: list[str], title: str) -> None:
    _background(ax, ph, kde, lev, lo, hi)
    for i in thin:
        _thin(ax, arrows[i][1], arrows[i][2], arrows[i][3])
    c, small = _loadings(ax, d, v_w[:, :2], lo, hi, 0.8)
    for n, p0, p1, col, ls in arrows:
        _centroid_arrow(ax, p0.mean(axis=0), p1.mean(axis=0), col, 3.2, ls, lo, hi,
                        title.split(")")[0] + ") " + n, notes)
    _finish_state(ax, lo, hi, title + f"; loadings ×{c:.2f}")
    outs = [f"{n}: {int((_out(p0, lo, hi) | _out(p1, lo, hi)).sum())} of {len(p0)}"
            for n, p0, p1, _c, _l in arrows]
    notes.append(title.split(")")[0] + ") firms with start or end outside the frame — "
                 + "; ".join(outs) + f"; healthy firms {int(_out(ph, lo, hi).sum())} of {len(ph)}"
                 + (f". Unlabelled short loadings: {', '.join(small)}" if small else ""))


def _change_panel(ax: Axes, d: Data, v_d: np.ndarray,  # noqa: PLR0913
                  sets: list[tuple[str, np.ndarray, str, str]], notes: list[str],
                  title: str) -> None:
    v2 = v_d[:, :2]
    pts = [z @ v2 for _n, z, _c, _l in sets]
    lo, hi = _frame(pts, 0.01)
    k = _mean_scale([p.mean(axis=0) for p in pts], lo, hi)
    for p, (_n, _z, col, _ls) in zip(pts, sets, strict=True):
        ax.scatter(p[:, 0], p[:, 1], s=10, color=col, alpha=0.15, lw=0, zorder=2)
    c, small = _loadings(ax, d, v2, lo, hi, 0.9)
    for p, (_n, _z, col, ls) in zip(pts, sets, strict=True):
        _arrow(ax, np.zeros(2), k * p.mean(axis=0), col, 3.2, ls, head=17)
    ax.axhline(0, color="#999999", lw=0.6, zorder=1)
    ax.axvline(0, color="#999999", lw=0.6, zorder=1)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("SVD 1 of Δ composition (uncentered, unstandardized)", fontsize=FONT + 1)
    ax.set_ylabel("SVD 2", fontsize=FONT + 1)
    ax.set_title(title, fontsize=FONT + 2, loc="left")
    outs = [f"{n}: {int(_out(p, lo, hi).sum())} of {len(p)}"
            for p, (n, _z, _c, _l) in zip(pts, sets, strict=True)]
    notes.append(title.split(")")[0] + f") mean vectors ×{k:.1f}, loadings ×{c:.1f}; points "
                 "outside the frame — " + "; ".join(outs)
                 + (f". Unlabelled short loadings: {', '.join(small)}" if small else ""))


def _footer(fig: Figure, notes: list[str], y: float) -> None:
    txt = "\n".join(textwrap.fill(n, 190) for n in notes)
    fig.text(0.01, y, txt, ha="left", va="top", fontsize=FONT - 0.5, color="#444444")


def draw_main(d: Data, vm: object, proj: Proj, ph: np.ndarray,  # noqa: PLR0913
              kde: gaussian_kde, lev: tuple[float, float], v_w: np.ndarray, v_d: np.ndarray,
              x0: np.ndarray, x1: np.ndarray, yg: np.ndarray, dr: np.ndarray,
              dg: np.ndarray) -> list[str]:
    """統合図(criteria §4.2)。左は全体と拡大(拡大は事後に追加)の 2 段。"""
    assert isinstance(vm, Version)
    notes: list[str] = []
    safe, rough, stag = vm.safe, vm.rough, vm.stag
    raw = [("Generated from the safe-recovery starts", x0[safe], yg[safe], C_GEN, "-"),
           ("Real safe recovery (no violation)", x0[safe], x1[safe], C_SAFE, "-"),
           ("Real rough recovery (with violation)", x0[rough], x1[rough], C_ROUGH, "--"),
           ("Real stagnation", x0[stag], x1[stag], C_STAG, ":")]
    arrows = [(n.split(" (")[0], proj(a), proj(b), col, ls) for n, a, b, col, ls in raw]
    fig = plt.figure(figsize=(17, 11.5))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.55, 1), height_ratios=(1, 1.25),
                          left=0.05, right=0.99, top=0.93, bottom=0.2, wspace=0.12, hspace=0.3)
    ax_f, ax_z, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(
        gs[:, 1])
    lo, hi = _frame([ph, *[p for a in arrows for p in a[1:3]]], 0.005)
    _state_panel(ax_f, d, ph, kde, lev, v_w, arrows, [0, 1], lo, hi, notes,
                 "(a) State space, full view")
    # 拡大: 安全・生成・荒療治の重心と健全企業の重心を含む箱(滞留群の矢印は枠で切る)
    cen = np.vstack([np.vstack([a[1].mean(axis=0), a[2].mean(axis=0)]) for a in arrows[:3]]
                    + [ph.mean(axis=0)[None, :]])
    span = float((cen.max(axis=0) - cen.min(axis=0)).max())
    zlo, zhi = cen.min(axis=0) - 0.25 * span, cen.max(axis=0) + 0.25 * span
    ax_f.add_patch(Rectangle((float(zlo[0]), float(zlo[1])), float(zhi[0] - zlo[0]),
                                 float(zhi[1] - zlo[1]), fill=False, ec="#333333", lw=0.8,
                                 ls="--", zorder=10))
    _state_panel(ax_z, d, ph, kde, lev, v_w, arrows, [0, 1], zlo, zhi, notes,
                 "(a′) Zoom on the dashed box (post hoc)")
    sets = [(n, z, col, ls) for (n, *_r, col, ls), z in
            zip(arrows, (dg[safe], dr[safe], dr[rough], dr[stag]), strict=True)]
    _change_panel(ax_b, d, v_d, sets, notes, "(b) Change space: which accounts moved")
    handles = [Line2D([], [], color=col, lw=3, ls=ls, label=f"{n} (n={len(a)})")
               for n, a, _b, col, ls in raw]
    handles += [Line2D([], [], color=C_LOAD, lw=0.9, label="Account loading (top 8)"),
                Line2D([], [], color="#6f6f6f", lw=1.0,
                       label="Healthy firms (class 0, n=3,768): 50% / 90% HDR in the plane")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.12), ncol=3,
               fontsize=FONT + 0.5, frameon=False)
    _footer(fig, notes, 0.095)
    fig.suptitle("Where firms moved (state PCA) and which accounts moved (change SVD): "
                 "2022→2024 backtest, main model (stage 89)", fontsize=FONT + 3)
    fig.savefig(OUT / "state_pca_and_change_svd_biplot.png", dpi=300)
    plt.close(fig)
    return notes


def draw_strata(d: Data, proj: Proj, ph: np.ndarray, kde: gaussian_kde,  # noqa: PLR0913
                lev: tuple[float, float], v_w: np.ndarray, v_d: np.ndarray, t0: np.ndarray,
                t1: np.ndarray, dt: np.ndarray) -> list[str]:
    """2024 年度の対象の 3 層(criteria §4.3)。"""
    notes: list[str] = []
    masks = [d.tstrat == s for s in STRATA]
    arrows = [(EN_STRATA[s].split(" (")[0], proj(t0[m]), proj(t1[m]), C_STRATA[s], "-")
              for s, m in zip(STRATA, masks, strict=True)]
    fig = plt.figure(figsize=(17, 8.8))
    gs = fig.add_gridspec(1, 2, width_ratios=(1.55, 1), left=0.05, right=0.99, top=0.9,
                          bottom=0.24, wspace=0.12)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    lo, hi = _frame([ph, *[p for a in arrows for p in a[1:3]]], 0.005)
    _state_panel(ax_a, d, ph, kde, lev, v_w, arrows, [0, 1, 2], lo, hi, notes,
                 "(a) State space: start → generated end")
    sets = [(EN_STRATA[s].split(" (")[0], dt[m], C_STRATA[s], "-")
            for s, m in zip(STRATA, masks, strict=True)]
    _change_panel(ax_b, d, v_d, sets, notes, "(b) Change space: generated change vectors")
    handles = [Line2D([], [], color=C_STRATA[s], lw=3, marker=M_STRATA[s],
                      label=f"{EN_STRATA[s]}, n={int(m.sum())}")
               for s, m in zip(STRATA, masks, strict=True)]
    handles += [Line2D([], [], color=C_LOAD, lw=0.9, label="Account loading (top 8)"),
                Line2D([], [], color="#6f6f6f", lw=1.0,
                       label="Healthy firms (class 0): 50% / 90% HDR in the plane")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.12), ncol=3,
               fontsize=FONT + 0.5, frameon=False)
    _footer(fig, notes, 0.1)
    fig.suptitle("2024 class 2 test firms (n=54) by insolvency stratum, main model (stage 89)",
                 fontsize=FONT + 3)
    fig.savefig(OUT / "state_pca_and_change_svd_c2_strata.png", dpi=300)
    plt.close(fig)
    return notes


if __name__ == "__main__":
    main()
