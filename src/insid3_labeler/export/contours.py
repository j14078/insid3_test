"""マスクからポリゴン輪郭を取り出す共通処理。

COCO の polygon 形式と YOLO-seg の両方が使う。
OpenCV が入っていない環境では ImportError を分かりやすい日本語にして投げ直す。
"""

from __future__ import annotations

import numpy as np

# 面積がこれ未満の輪郭はノイズとみなして捨てる（画素数）。
MIN_CONTOUR_AREA = 4

# 輪郭の頂点数を減らす近似の強さ（周長に対する比率）。
POLYGON_EPSILON_RATIO = 0.002


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - 環境依存
        raise ImportError(
            "ポリゴン形式のエクスポートには opencv-python が必要です。"
            "`pip install opencv-python` を実行してください。"
        ) from exc
    return cv2


def mask_to_polygons(mask: np.ndarray, simplify: bool = True) -> list[list[float]]:
    """bool マスクを ``[x1, y1, x2, y2, ...]`` のポリゴンリストに変換する。

    穴あき領域の内側の輪郭は無視し、外側の輪郭のみを返す。
    COCO の polygon 形式も YOLO-seg も穴を表現できないため。
    """
    cv2 = _require_cv2()

    binary = np.ascontiguousarray(mask.astype(np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons: list[list[float]] = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue

        if simplify:
            epsilon = POLYGON_EPSILON_RATIO * cv2.arcLength(contour, True)
            contour = cv2.approxPolyDP(contour, epsilon, True)

        # ポリゴンとして成立するには最低 3 頂点必要。
        if len(contour) < 3:
            continue

        polygons.append([float(v) for v in contour.reshape(-1)])

    return polygons


def largest_polygon(mask: np.ndarray) -> list[float] | None:
    """最大面積の輪郭のみを返す。1 インスタンス 1 ポリゴンを要求する形式向け。"""
    polygons = mask_to_polygons(mask)
    if not polygons:
        return None
    # 頂点数ではなく囲む面積で選ぶ。
    return max(polygons, key=_polygon_area)


def _polygon_area(polygon: list[float]) -> float:
    """靴ひも公式でポリゴン面積を求める。"""
    points = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    x, y = points[:, 0], points[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2.0)
