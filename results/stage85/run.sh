#!/bin/bash
# ステージ85: 輸送(POT)→ 生成(cvxpy)→ 評価・図・レポート(sklearn・scipy・matplotlib)
# 注意: 最後の評価を再実行すると、report.md の手で書いた要約・図の読み方が消える。
set -e
L=data/interim/stage85/logs
mkdir -p $L
for g in f0 f1 f2 f3 f4 c2rec stag; do echo $g; done |
  xargs -P 7 -I{} bash -c 'uv run python scripts/stage85_backtest_ot.py --group {} > data/interim/stage85/logs/ot_{}.txt 2>&1 || echo "FAIL ot {}"'
for g in f0 f1 f2 f3 f4 c2rec stag; do for m in KDE0p A1 R1; do echo "$g $m"; done; done |
  xargs -P 14 -L 1 bash -c 'uv run python scripts/stage85_backtest_qp.py --group $0 --model $1 > data/interim/stage85/logs/qp_$0_$1.txt 2>&1 || echo "FAIL qp $0 $1"'
uv run python scripts/stage85_validity_and_mds_audit.py > $L/audit.txt 2>&1
echo finished
