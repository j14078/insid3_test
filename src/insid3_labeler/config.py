"""起動時設定。

CLI 引数をそのまま持ち回るのではなく、この dataclass に集約する。
セッション・エンジン・エクスポートが同じ設定オブジェクトを見るので、
「UI では 768px なのに推論は 1024px で走っていた」といった食い違いが起きない。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# INSID3 が受け付けるエンコーダのサイズ。large ほど精度が高く、そのぶん遅い。
MODEL_SIZES = ("small", "base", "large")

# DINOv3 の重みの入手経路。詳細は AppConfig.dinov3_source を参照。
DINOV3_SOURCES = ("hub", "hf")

# DINOv3 の ViT のパッチサイズ。image_size はこの倍数でないと、
# 特徴マップの縦横計算が合わずに落ちる。
PATCH_SIZE = 16

# 入力画像をどう model に合わせるか。
#   "aspect" … 縦横比を保ったまま、各辺を PATCH_SIZE の倍数に切り上げる（既定）
#   "square" … upstream と同じ image_size x image_size の正方形に潰す
RESIZE_MODES = ("aspect", "square")


def fit_to_patch_grid(
    height: int,
    width: int,
    budget: int,
    mode: str = "aspect",
    patch: int = PATCH_SIZE,
) -> tuple[int, int]:
    """モデルに入れる画像サイズ (h, w) を決める。

    ViT はパッチに割るので、**辺が patch の倍数でないと特徴マップの縦横が
    合わずに落ちる**。upstream はこれを「常に正方形へ潰す」ことで回避して
    いるが、それだと縦長の傷や細長い部品の縦横比が壊れる。

    "aspect" では長辺を budget に合わせて縮尺し、各辺を patch の倍数へ
    **切り上げる**。切り下げないのは、端の 1 行 1 列を捨てると画像の端に
    ある欠陥が消えるため。切り上げぶんはリサイズで引き伸ばされるだけで、
    情報は落ちない。

    Args:
        height, width: 元画像の大きさ。
        budget: 長辺の目安（AppConfig.image_size）。計算量の上限を決める。
        mode: "aspect" か "square"。

    Returns:
        (h, w)。どちらも patch の倍数で 1 パッチ以上。
    """
    if mode == "square":
        return budget, budget
    if mode != "aspect":
        raise ValueError(f"未知のリサイズ方式です: {mode}")
    if height <= 0 or width <= 0:
        raise ValueError(f"画像サイズが不正です: {height}x{width}")

    # 長辺を budget に合わせる。小さい画像は引き伸ばす（upstream も同じ）。
    # パッチ数が増えるほどマスクの輪郭は細かくなるので、
    # 小さい画像をそのまま入れると粗いマスクしか作れない。
    scale = budget / max(height, width)
    return _ceil_to_patch(height * scale, patch), _ceil_to_patch(width * scale, patch)


def _ceil_to_patch(value: float, patch: int) -> int:
    """patch の倍数へ切り上げる（最低 1 パッチ）。"""
    import math

    return max(patch, int(math.ceil(value / patch)) * patch)

# 参照として一度に渡す枚数の上限。INSID3 の論文評価は 1-shot と 5-shot。
# 増やすほど推論時間が線形に伸びるので、GUI では 5 を上限にする。
MAX_SHOTS = 5

# 予測マスクを個別インスタンスに割るときの最小面積（画素）。
# これ未満の島はノイズとして捨てる。外観検査の微小欠陥を消したくない場合は
# CLI の --min-area で下げる。
DEFAULT_MIN_AREA = 32


@dataclass(slots=True)
class AppConfig:
    """アプリ全体の設定。"""

    images_dir: Path
    project_dir: Path

    # 推論バックエンド。"insid3" は DINOv3 の重みが要る。
    # "mock" は重み無しで動く色類似ベースの簡易エンジン（UI と出力経路の確認用）。
    backend: str = "insid3"

    model_size: str = "base"
    image_size: int = 768
    device: str = "cpu"

    # 入力画像の合わせ方。既定は縦横比を保って 16 の倍数へ切り上げ。
    # upstream の評価は "square" で行われているので、論文の数値と比べるときは
    # そちらに切り替えること。
    resize_mode: str = "aspect"

    # DINOv3 の重みをどこから読むか。
    #   "hub" … upstream と同じ torch.hub + Meta 配布の pretrain/*.pth（確実）
    #   "hf"  … HuggingFace の facebook/dinov3-*（申請メールを待たずに済むが未検証）
    dinov3_source: str = "hub"

    # INSID3 のハイパーパラメータ。既定値は upstream の opts.py に合わせる。
    tau: float = 0.6
    merge_threshold: float = 0.2
    svd_components: int = 500

    # 参照として渡す枚数。バンクに貯まった中から選ばれる。
    shots: int = 1

    min_area: int = DEFAULT_MIN_AREA

    # 予測マスクを連結成分ごとのインスタンスに分けるか。
    # 「1 画像に 1 個体しか写らない」ことが分かっている場合は False にすると、
    # 途切れた同一個体が複数インスタンスに割れるのを防げる。
    split_instances: bool = True

    # DINOv3 の重みを置くディレクトリ（リポジトリ直下の pretrain/）。
    pretrain_dir: Path = field(default_factory=lambda: Path("pretrain"))

    def ensure_dirs(self) -> None:
        """プロジェクト配下の作業ディレクトリを作る。"""
        for directory in (
            self.project_dir,
            self.annotations_dir,
            self.references_dir,
            self.exports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def annotations_dir(self) -> Path:
        return self.project_dir / "annotations"

    @property
    def references_dir(self) -> Path:
        """参照画像とその参照マスクの保管場所。

        元画像とは別に **コピーを持つ**。参照は資産なので、
        元の画像フォルダを整理・移動してもラベリングを続けられる必要がある。
        """
        return self.project_dir / "references"

    @property
    def exports_dir(self) -> Path:
        return self.project_dir / "exports"
