"""Ultralytics YOLO-seg 形式へのエクスポート。

1 画像 1 テキストファイル。各行は::

    <class_index> <x1> <y1> <x2> <y2> ...

座標は画像サイズで 0〜1 に正規化する。クラスインデックスは 0 始まり。
train/val 分割と画像コピーまで済ませた `data.yaml` を出すので、
そのまま `yolo train` に渡せる。
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from ..store.annotations import ImageAnnotation
from .contours import largest_polygon
from .dataset_layout import DatasetSplit, write_dataset


def export_yolo_seg(
    annotations: list[ImageAnnotation],
    class_names: list[str],
    output_dir: Path,
    val_ratio: float = 0.2,
    copy_source_images: bool = True,
    missing_images: list[str] | None = None,
    dropped: list[str] | None = None,
) -> DatasetSplit:
    """YOLO-seg のデータセット一式を書き出す。

    Args:
        val_ratio: val に回す割合。0.0 で分割しない。
        copy_source_images: 元画像を images/ にコピーするか。
        missing_images: 元画像が見つからなかったパスを追記するリスト。
        dropped: 書き出せなかったインスタンスの説明を追記するリスト。
            2x2px 以下のマスクは輪郭を作れず落ちる。

    Returns:
        train/val の振り分け結果。
    """
    return write_dataset(
        annotations,
        class_names,
        output_dir,
        task="segment",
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

        # YOLO-seg は 1 インスタンス 1 ポリゴンなので、
        # マスクが分割されている場合は最大の輪郭だけを採用する。
        polygon = largest_polygon(instance.mask())
        if polygon is None:
            # 輪郭を作れないほど小さいマスク（2x2px 以下）。
            if dropped is not None:
                dropped.append(
                    f"{Path(annotation.image_path).name}: "
                    f"{instance.class_name} ({instance.area()} px)"
                )
            continue

        coords = []
        for position, value in enumerate(polygon):
            # 偶数番目が x、奇数番目が y。
            divisor = annotation.width if position % 2 == 0 else annotation.height
            normalized = min(1.0, max(0.0, value / divisor))
            coords.append(f"{normalized:.6f}")

        lines.append(f"{index} " + " ".join(coords))

    return lines
