"""emma のローカルLLMを評価し記録するツール。"""

from pathlib import Path

# リポジトリの最上位ディレクトリ。conf/ や results/ の既定位置を各 module で共有する
REPO_ROOT = Path(__file__).resolve().parents[2]
