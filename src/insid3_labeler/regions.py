"""クリック 1 回で領域を選ぶ仕組み。

参照マスクを全部ブラシで塗るのは、この道具でいちばん重い作業になる。
そこで **INSID3 が内部で使っているのと同じクラスタリング**を参照画像にかけ、
クリックしたパッチが属する塊をそのままマスクにする。

upstream の predict_mask は対象画像のパッチ特徴を
`agglomerative_clustering(feat, tau)` で意味のある塊に割ってから、
参照プロトタイプに近い塊を集めて予測マスクを作っている。ここでやるのは
その前半だけで、「どの塊か」を人がクリックで指す。

つまり **モデルが region として認識する単位で選ぶ**ことになるので、
人が塗ったマスクより推論時の切れ方と整合しやすい。
"""

from __future__ import annotations

import logging

import numpy as np

from .config import AppConfig
from .engines.base import SegmentationEngine

logger = logging.getLogger(__name__)

# クラスタリング結果を保持する画像の枚数。
# 1 枚あたり (h*w) の int32 なので軽いが、際限なく持つ意味も無い。
LABEL_CACHE_SIZE = 4

# パッチ数がこれを超えると agglomerative clustering が重すぎる。
# 距離行列が N x N なので、N=4096 で 16M 要素。CPU では十数秒かかる。
MAX_PATCHES = 6000


class RegionTooLargeError(RuntimeError):
    """特徴格子が大きすぎてクラスタリングできない。"""


class RegionPicker:
    """クリック位置から、その画素が属する特徴クラスタを取り出す。"""

    def __init__(self, engine: SegmentationEngine, config: AppConfig) -> None:
        self.engine = engine
        self.config = config
        # key -> (labels (h, w) int, クラスタ数)
        self._cache: dict[str, np.ndarray] = {}
        self._order: list[str] = []

    # ------------------------------------------------------------------

    def supported(self) -> bool:
        """このバックエンドでクリック選択が使えるか。"""
        return type(self.engine).patch_features is not SegmentationEngine.patch_features

    def clear_cache(self) -> None:
        self._cache.clear()
        self._order.clear()

    def labels_for(self, key: str, image: np.ndarray) -> np.ndarray:
        """画像のクラスタラベル (h, w) を返す。同じ画像なら再計算しない。

        **キャッシュは必須。** クラスタリングは CPU で数秒かかるので、
        クリックのたびに走ると領域選択が使いものにならない。
        """
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        features = self.engine.patch_features(image)
        height, width, _ = features.shape
        if height * width > MAX_PATCHES:
            raise RegionTooLargeError(
                f"特徴格子が大きすぎます（{height}x{width}）。"
                "--image-size を下げてください。"
            )

        labels = _cluster(features, self.config.tau)

        self._cache[key] = labels
        self._order.append(key)
        while len(self._order) > LABEL_CACHE_SIZE:
            self._cache.pop(self._order.pop(0), None)

        logger.info(
            "クラスタリング: %s (%dx%d → %d 塊)",
            key, height, width, int(labels.max()) + 1,
        )
        return labels

    def region_at(
        self,
        key: str,
        image: np.ndarray,
        x: int,
        y: int,
        whole_cluster: bool = False,
    ) -> np.ndarray:
        """クリック位置 (x, y) を含む領域のマスクを画像サイズで返す。

        Args:
            whole_cluster: True なら同じクラスタを画像全体から拾う
                （同じ見た目のものを一度に選ぶ）。False なら
                クリック位置と繋がっている塊だけ。

        Returns:
            画像と同じ大きさの bool マスク。該当が無ければ全 False。
        """
        image_height, image_width = image.shape[:2]
        if not (0 <= x < image_width and 0 <= y < image_height):
            return np.zeros((image_height, image_width), dtype=bool)

        labels = self.labels_for(key, image)
        grid_height, grid_width = labels.shape

        # 元画像の座標を特徴格子の座標に写す。特徴は画像を正方形に
        # リサイズしてから取っているので、縦横それぞれ独立に比率で割る。
        grid_x = min(grid_width - 1, int(x * grid_width / image_width))
        grid_y = min(grid_height - 1, int(y * grid_height / image_height))

        selected = labels == labels[grid_y, grid_x]

        if not whole_cluster:
            selected = _connected_part(selected, grid_y, grid_x)

        return _upscale(selected, (image_height, image_width))


def _cluster(features: np.ndarray, tau: float) -> np.ndarray:
    """パッチ特徴を凝集型クラスタリングで塊に割る。

    upstream の `utils.clustering.agglomerative_clustering` と同じ設定
    （コサイン距離・average linkage・しきい値 1 - tau）にそろえてある。
    torch を経由せず sklearn を直接使うのは、簡易バックエンドでも
    同じ経路を通せるようにするため。
    """
    from sklearn.cluster import AgglomerativeClustering

    height, width, channels = features.shape
    flat = features.reshape(-1, channels)

    similarity = np.clip(flat @ flat.T, -1.0, 1.0)
    distance = 1.0 - similarity

    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=float(1.0 - tau),
    )
    return model.fit_predict(distance).reshape(height, width)


def _connected_part(mask: np.ndarray, row: int, column: int) -> np.ndarray:
    """マスクのうち、指定位置と繋がっている成分だけを残す。"""
    import cv2

    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask

    target = labels[row, column]
    if target == 0:  # 背景（起こらないはずだが保険）
        return mask
    return labels == target


def _upscale(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """特徴格子のマスクを画像サイズへ最近傍で拡大する。

    **境界は格子の粗さで頭打ちになる**（DINOv3 なら 16px 刻み）。
    細い傷は階段状になるので、UI 側でブラシによる微修正と併用させる。
    """
    import cv2

    height, width = size
    enlarged = cv2.resize(
        mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
    )
    return enlarged.astype(bool)
