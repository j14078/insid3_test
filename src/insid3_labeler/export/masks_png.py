"""セマンティックセグメンテーション用の PNG マスク書き出し。

画素値 = クラスインデックス (0 = 背景, 1〜 = 各クラス) の
8bit パレット PNG を 1 画像につき 1 枚出す。

インスタンスが重なった場合は **クラスリストで後ろにあるクラスが上書き**する。
外観検査では欠陥同士が重なることは稀だが、重なった場合の挙動を
決めておかないと再現性が無くなるため明示的に定義している。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..store.annotations import ImageAnnotation
from ..store.project import DEFAULT_PALETTE, safe_stem


def _build_palette(class_names: list[str]) -> list[int]:
    """PIL の putpalette 用に 768 要素 (256色 x RGB) のパレットを作る。"""
    palette = [0, 0, 0]  # index 0 = 背景 (黒)
    for index in range(len(class_names)):
        palette.extend(DEFAULT_PALETTE[index % len(DEFAULT_PALETTE)])
    # 残りを黒で埋めて 768 要素にする。
    palette.extend([0] * (768 - len(palette)))
    return palette[:768]


def export_png_masks(
    annotations: list[ImageAnnotation],
    class_names: list[str],
    output_dir: Path,
) -> list[Path]:
    """クラスインデックス PNG を書き出し、書いたパスのリストを返す。"""
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - 環境依存
        raise ImportError(
            "PNG 出力には Pillow が必要です。`pip install pillow` を実行してください。"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    class_indices = {name: index + 1 for index, name in enumerate(class_names)}
    palette = _build_palette(class_names)

    written: list[Path] = []
    for annotation in annotations:
        canvas = np.zeros((annotation.height, annotation.width), dtype=np.uint8)

        # クラス順に描くことで、重なりの解決順序を決定的にする。
        ordered = sorted(
            annotation.instances,
            key=lambda inst: class_indices.get(inst.class_name, 0),
        )
        for instance in ordered:
            index = class_indices.get(instance.class_name)
            if index is None:
                continue
            canvas[instance.mask()] = index

        image = Image.fromarray(canvas, mode="P")
        image.putpalette(palette)

        path = output_dir / f"{safe_stem(annotation.image_path)}.png"
        image.save(path)
        written.append(path)

    return written
