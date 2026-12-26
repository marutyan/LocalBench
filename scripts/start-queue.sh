#!/usr/bin/env bash
# 流すコードの commit を固定した専用の worktree を作り、計測の計画をそこから動かす。
#
# 計測は1日以上続く。作業中の worktree から直接動かすと、途中の項目からコードや設定が変わってしまうため、分ける。
#
# 使い方（emma で、このリポジトリのどれかの worktree の中から）:
#   scripts/start-queue.sh <commit> <計画 YAML> check   # worktree を作り、計画と残ったコンテナを表示する
#   scripts/start-queue.sh <commit> <計画 YAML> start   # 上と同じ確認をしてから計測を始める。ssh が切れても続く
# worktree の場所は RUN_DIR で変えられる（既定は ~/PrivateDev/LocalBench-run）。
#
# 止まったときは、同じコマンドをもう一度流す。終わった項目は飛ばす。
# 結果の置き場所:
#   <worktree>/results/<ベンチ>/<ジョブ名>.json              計測の記録
#   <worktree>/outputs/queue-<日時>.log                      この計画の進み具合
#   ~/.local/share/localbench/harbor/jobs/                   課題ごとの軌跡と採点、推論サーバのログ（worktree によらず共通）
# 持ち帰り方: 終わったら、新しい記録だけを作業用の worktree へ写して commit する。
#   cp -n ~/PrivateDev/LocalBench-run/results/code-swebench-verified/<ジョブ名>.json results/code-swebench-verified/
set -euo pipefail

commit=$(git rev-parse --verify "$1^{commit}")
plan=$2
mode=$3
run_dir=${RUN_DIR:-$HOME/PrivateDev/LocalBench-run}
export PATH="$HOME/.local/bin:$PATH"

if [[ $mode != check && $mode != start ]]; then
  echo "3つ目の引数は check か start にする: $mode" >&2
  exit 1
fi
if [[ ! -e $run_dir ]]; then
  git worktree add --detach "$run_dir" "$commit"
fi
cd "$run_dir"
if [[ $(git rev-parse HEAD) != "$commit" ]] || ! git diff --quiet HEAD; then
  echo "$run_dir が $commit と違うか、変更がある。計測中でないことを確かめてから、worktree を作り直す" >&2
  exit 1
fi

uv sync --frozen --quiet
uv run localbench-queue run "$plan" --dry-run
echo "動いているコンテナ（前の計測の課題のコンテナが残っていたら、止めてから始める）:"
docker ps --format '  {{.Names}} {{.Status}}'

if [[ $mode == start ]]; then
  mkdir -p outputs
  log=$run_dir/outputs/queue-$(date +%Y%m%dT%H%M%S).log
  setsid nohup uv run localbench-queue run "$plan" >"$log" 2>&1 </dev/null &
  echo "計測を始めた: PID $!、ログ $log"
fi
