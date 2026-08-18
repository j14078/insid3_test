"""マスクの重ね描画ユーティリティ。

Gradio の `AnnotatedImage` はラベル付きマスクを扱えるが、
確定済みインスタンスと候補を同時に色分けして見せたいので、
確定済みは画像に焼き込み、候補は AnnotatedImage 側に渡す。
"""

from __future__ import annotations

import numpy as np

from ..store.annotations import ImageAnnotation
from ..store.project import ClassDef

# 確定済みマスクを焼き込むときの不透明度。
CONFIRMED_ALPHA = 0.45

# 描いたボックスの枠の太さ（画素）。
BOX_THICKNESS = 3


def burn_confirmed(
    image: np.ndarray,
    annotation: ImageAnnotation | None,
    classes: list[ClassDef],
) -> np.ndarray:
    """確定済みインスタンスを半透明で焼き込んだ画像を返す。"""
    if annotation is None or not annotation.instances:
        return image

    colors = {c.name: np.array(c.color, dtype=np.float32) for c in classes}
    canvas = image.astype(np.float32)

    for instance in annotation.instances:
        color = colors.get(instance.class_name)
        if color is None:
            continue
        mask = instance.mask()
        canvas[mask] = canvas[mask] * (1 - CONFIRMED_ALPHA) + color * CONFIRMED_ALPHA

    return canvas.clip(0, 255).astype(np.uint8)


def draw_boxes(
    image: np.ndarray,
    boxes: list[list[float]],
    color: tuple[int, int, int] = (255, 255, 0),
) -> np.ndarray:
    """ボックスの枠を描いた画像を返す（ユーザーが描画中の矩形の可視化）。"""
    if not boxes:
        return image

    canvas = image.copy()
    height, width = canvas.shape[:2]
    tint = np.array(color, dtype=np.uint8)

    for box in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, x2 = sorted((max(0, x1), min(width - 1, x2)))
        y1, y2 = sorted((max(0, y1), min(height - 1, y2)))

        thickness = BOX_THICKNESS
        canvas[y1 : y1 + thickness, x1 : x2 + 1] = tint  # 上辺
        canvas[max(0, y2 - thickness + 1) : y2 + 1, x1 : x2 + 1] = tint  # 下辺
        canvas[y1 : y2 + 1, x1 : x1 + thickness] = tint  # 左辺
        canvas[y1 : y2 + 1, max(0, x2 - thickness + 1) : x2 + 1] = tint  # 右辺

    return canvas


# 編集中のマスクを塗る色（他の確定マスクと区別できるシアン系）。
EDIT_MASK_COLOR = (0, 220, 255)
EDIT_MASK_ALPHA = 0.5

# 正例クリックは緑、負例クリックは赤。
POSITIVE_POINT_COLOR = (0, 255, 80)
NEGATIVE_POINT_COLOR = (255, 40, 40)


def overlay_edit_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """編集中のマスクを半透明で重ね、輪郭を強調した画像を返す。"""
    canvas = image.astype(np.float32)
    color = np.array(EDIT_MASK_COLOR, dtype=np.float32)

    canvas[mask] = canvas[mask] * (1 - EDIT_MASK_ALPHA) + color * EDIT_MASK_ALPHA
    result = canvas.clip(0, 255).astype(np.uint8)

    # 輪郭を不透明で描くと、境界のずれが目視で判断しやすくなる。
    edges = _mask_edges(mask)
    result[edges] = np.array(EDIT_MASK_COLOR, dtype=np.uint8)
    return result


def _mask_edges(mask: np.ndarray) -> np.ndarray:
    """マスクの輪郭画素を求める（1 画素幅）。

    OpenCV に頼らず、4 近傍とのずれで境界を出す。
    """
    if not mask.any():
        return np.zeros_like(mask)

    edges = np.zeros_like(mask)
    edges[:-1, :] |= mask[:-1, :] != mask[1:, :]
    edges[1:, :] |= mask[:-1, :] != mask[1:, :]
    edges[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    edges[:, 1:] |= mask[:, :-1] != mask[:, 1:]
    return edges & mask


def draw_click_points(
    image: np.ndarray, points: list[tuple[int, int, int]], radius: int = 5
) -> np.ndarray:
    """精緻化のクリック点を描く。

    Args:
        points: (x, y, label) のリスト。label 1=正例(緑)、0=負例(赤)。
    """
    canvas = image.copy()
    for x, y, label in points:
        color = POSITIVE_POINT_COLOR if label == 1 else NEGATIVE_POINT_COLOR
        canvas = draw_point(canvas, (x, y), color=color, radius=radius)
        # 中心を白く抜いて、重なっても数が分かるようにする。
        canvas = draw_point(canvas, (x, y), color=(255, 255, 255), radius=max(1, radius - 3))
    return canvas


def draw_point(
    image: np.ndarray,
    point: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 0),
    radius: int = 6,
) -> np.ndarray:
    """クリック地点にマーカーを描く（ボックスの 1 点目の可視化）。"""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    x, y = point

    y_min, y_max = max(0, y - radius), min(height, y + radius + 1)
    x_min, x_max = max(0, x - radius), min(width, x + radius + 1)

    yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
    circle = (yy - y) ** 2 + (xx - x) ** 2 <= radius**2
    canvas[y_min:y_max, x_min:x_max][circle] = np.array(color, dtype=np.uint8)

    return canvas
