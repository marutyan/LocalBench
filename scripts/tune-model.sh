#!/usr/bin/env bash
# 1モデルの取得 → パラメータ探索（スイープ）→ 上位昇格・フル速度計測 → ハーネス検証 → 一覧表更新を1コマンドで流す。
# 使い方（emma で実行）: bash scripts/tune-model.sh conf/tune/<model>.yaml [--harness claude-code]
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "使い方: bash scripts/tune-model.sh <conf/tune/*.yaml> [localbench-tune sweep の追加引数...]" >&2
  exit 1
fi

SPEC="$1"
shift
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

WEIGHTS="$(uv run python -c "import sys; from omegaconf import OmegaConf; print(OmegaConf.load(sys.argv[1])['weights'])" "${SPEC}")"
uv run localbench-tune fetch "${WEIGHTS}"
uv run localbench-tune sweep "${SPEC}" --promote-per-role "$@"
uv run localbench-report
