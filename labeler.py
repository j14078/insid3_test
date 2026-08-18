"""INSID3 ラベラーの起動スクリプト。

upstream のリポジトリ直下から起動できるようにするためだけのもの。
src/ を sys.path に通してから CLI を呼ぶ。

    python labeler.py --images ./data/images --project ./data/project --mock
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from insid3_labeler.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
