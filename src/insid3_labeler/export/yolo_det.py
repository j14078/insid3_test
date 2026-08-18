"""Ultralytics YOLO 検出（bbox）形式へのエクスポート。

1 画像 1 テキストファイル。各行は::

    <class_index> <cx> <cy> <w> <h>

中心座標と幅高さを画像サイズで 0〜1 に正規化する。クラスインデックスは 0 始まり。

**セグメンテーション版と違い、微小マスクが落ちない。** bbox は RLE から直接
求まるので輪郭抽出（OpenCV）が要らず、1px のマスクでも 1px の箱として残る。
ピンホールのような微小欠陥を検出したいだけならこちらを使う。
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from ..store.annotations import ImageAnnotation
from .dataset_layout import DatasetSplit, write_dataset


def export_yolo_det(
    annotations: list[ImageAnnotation],
    class_names: list[str],
    output_dir: Path,
    val_ratio: float = 0.2,
    copy_source_images: bool = True,
    missing_images: list[str] | None = None,
    dropped: list[str] | None = None,
) -> DatasetSplit:
    """YOLO 検出形式のデータセット一式を書き出す。

    Args:
        val_ratio: val に回す割合。0.0 で分割しない。
        copy_source_images: 元画像を images/ にコピーするか。
        missing_images: 元画像が見つからなかったパスを追記するリスト。
        dropped: 書き出せなかったインスタンスの説明を追記するリスト。
            幅か高さが 0 の退化した箱のみが該当する。

    Returns:
        train/val の振り分け結果。
    """
    return write_dataset(
        annotations,
        class_names,
        output_dir,
        task="detect",
        label_lines=partial(_label_lines, dropped=dropped),
        val_ratio=val_ratio,
        copy_source_images=copy_source_images,
        missing_images=missing_images,
    )


def _label_lines(
    annotation: ImageAnnotation,
    class_indices: dict[str, int],
    dropped: list[str] | None,
) -> list[str]:
    """1 画像分のラベル行を組み立てる。"""
    lines: list[str] = []

    for instance in annotation.instances:
        index = class_indices.get(instance.class_name)
        if index is None:
            continue

        x1, y1, x2, y2 = instance.box_xyxy
        width = x2 - x1
        height = y2 - y1

        # 空マスク由来の退化した箱。YOLO は幅 0 の箱を学習できない。
        if width <= 0 or height <= 0:
            if dropped is not None:
                dropped.append(
                    f"{Path(annotation.image_path).name}: "
                    f"{instance.class_name} (幅または高さが 0)"
                )
            continue

        values = [
            (x1 + x2) / 2 / annotation.width,
            (y1 + y2) / 2 / annotation.height,
            width / annotation.width,
            height / annotation.height,
        ]
        clamped = [min(1.0, max(0.0, v)) for v in values]
        lines.append(f"{index} " + " ".join(f"{v:.6f}" for v in clamped))

    return lines
