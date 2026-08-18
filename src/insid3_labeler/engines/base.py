"""推論バックエンドの共通インターフェース。"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class SegmentationEngine(ABC):
    """参照（画像＋マスク）から対象画像を切り出すエンジン。

    このインターフェースには **クラス名もテキストも出てこない**。
    INSID3 にとって「何を切るか」は参照マスクが全てで、
    クラスという概念はラベラー側の都合だから。
    """

    #: UI に出す表示名。
    name: str = "engine"

    #: 重みのロードが必要か（起動メッセージの出し分けに使う）。
    needs_weights: bool = True

    @abstractmethod
    def predict(
        self,
        target: np.ndarray,
        references: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """対象画像を参照に従ってセグメントする。

        Args:
            target: RGB 画像 (H, W, 3) uint8。
            references: (RGB 画像, bool マスク) の並び。1 件以上。

        Returns:
            対象画像と同じ大きさの bool マスク (H, W)。
        """

    def patch_features(self, image: np.ndarray) -> np.ndarray:
        """画像のパッチ特徴を (h, w, C) で返す。L2 正規化済み。

        クリック 1 回で領域を選ぶ機能（RegionPicker）が使う。h, w は
        画像そのものの大きさではなく **特徴マップの粗い格子**で、
        DINOv3 なら画像を 16px ごとに割った格子になる。

        セグメンテーション本体とは別口にしてある。参照マスクを作る段階では
        まだ参照が無く、predict を呼べないため。
        """
        raise NotImplementedError(
            f"{type(self).__name__} はクリックによる領域選択に対応していません。"
        )

    def warmup(self) -> None:
        """重みを先読みする。UI 起動直後の初回だけ極端に遅くなるのを避ける。"""

    def unload(self) -> None:
        """メモリを解放する。"""
