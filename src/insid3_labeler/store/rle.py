"""COCO 非圧縮 RLE のエンコード / デコード。

pycocotools は Windows でのビルドが不安定なので自前で実装する。
COCO の RLE は **列優先 (Fortran order)** で平坦化し、
「0 の連長」から交互に数える約束になっている点に注意。
"""

from __future__ import annotations

import numpy as np


def encode(mask: np.ndarray) -> dict:
    """二値マスクを COCO 非圧縮 RLE 形式の dict に変換する。

    Args:
        mask: shape (H, W) の bool もしくは 0/1 配列。

    Returns:
        ``{"size": [H, W], "counts": [...]}``。counts は 0 の連長から始まる。
    """
    if mask.ndim != 2:
        raise ValueError(f"mask は 2 次元である必要があります: {mask.shape}")

    binary = np.asarray(mask, dtype=bool)
    height, width = binary.shape

    # 列優先で平坦化するのが COCO の約束。
    flat = binary.flatten(order="F")

    # 値が切り替わる位置を求めて連長に直す。
    if flat.size == 0:
        return {"size": [height, width], "counts": []}

    switches = np.flatnonzero(np.diff(flat)) + 1
    boundaries = np.concatenate(([0], switches, [flat.size]))
    runs = np.diff(boundaries).tolist()

    # counts は必ず 0 の連長から始まる。先頭が 1 なら長さ 0 のダミーを差し込む。
    if flat[0]:
        runs.insert(0, 0)

    return {"size": [height, width], "counts": runs}


def decode(rle: dict) -> np.ndarray:
    """COCO 非圧縮 RLE を二値マスクに戻す。

    Args:
        rle: ``{"size": [H, W], "counts": [...]}``。

    Returns:
        shape (H, W) の bool 配列。
    """
    height, width = rle["size"]
    counts = rle["counts"]

    flat = np.zeros(height * width, dtype=bool)
    position = 0
    value = False  # counts は 0 の連長から始まる

    for run in counts:
        if run < 0:
            raise ValueError(f"RLE の連長が負です: {run}")
        end = position + run
        if end > flat.size:
            raise ValueError("RLE の合計長がマスクサイズを超えています")
        if value:
            flat[position:end] = True
        position = end
        value = not value

    if position != flat.size:
        raise ValueError(f"RLE の合計長 {position} がマスクサイズ {flat.size} と一致しません")

    return flat.reshape((height, width), order="F")


def area(rle: dict) -> int:
    """RLE が表すマスクの面積（画素数）を counts から直接求める。"""
    # counts は 0 始まりの交互なので、奇数番目 (index 1, 3, ...) が前景。
    return int(sum(rle["counts"][1::2]))


def to_bbox(rle: dict) -> list[int]:
    """RLE から xywh 形式のバウンディングボックスを求める。

    前景が空の場合は ``[0, 0, 0, 0]`` を返す。
    """
    mask = decode(rle)
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not rows.any():
        return [0, 0, 0, 0]

    y_indices = np.flatnonzero(rows)
    x_indices = np.flatnonzero(cols)
    y_min, y_max = int(y_indices[0]), int(y_indices[-1])
    x_min, x_max = int(x_indices[0]), int(x_indices[-1])

    return [x_min, y_min, x_max - x_min + 1, y_max - y_min + 1]
