"""COCO instance segmentation 形式へのエクスポート。

`segmentation` は polygon / RLE のどちらかを選べる。
- polygon: 多くの学習フレームワークが直接読める。穴は表現できない。
- rle    : 穴あき形状も正確。pycocotools が読める非圧縮 RLE。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from ..store.annotations import ImageAnnotation
from ..store import rle as rle_codec
from .contours import mask_to_polygons

SegmentationFormat = Literal["polygon", "rle"]


def image_file_name(image_path: str, image_root: Path | None) -> str:
    """COCO の ``file_name`` に書く名前を決める。

    **ファイル名だけを書いてはいけない。** 画像ディレクトリは再帰的に走査するので、
    ``lineA/img.png`` と ``lineB/img.png`` が両方 ``img.png`` になり、
    学習側が file_name で画像を引くと別の画像を読む（あるいは落ちる）。

    そこで image_root からの相対パスを使い、root の外にある画像
    （フォルダを切り替えて作業した場合など）は絶対パスにする。
    どちらも一意で、かつ人が見て元画像に辿り着ける。
    """
    path = Path(image_path)
    if image_root is not None:
        try:
            return path.resolve().relative_to(image_root.resolve()).as_posix()
        except ValueError:
            # image_root の外。相対化できないので絶対パスで一意性を確保する。
            pass
    return path.as_posix()


def export_coco(
    annotations: list[ImageAnnotation],
    class_names: list[str],
    output_path: Path,
    segmentation_format: SegmentationFormat = "polygon",
    dropped: list[str] | None = None,
    image_root: Path | None = None,
) -> dict:
    """COCO JSON を書き出し、書いた内容を返す。

    Args:
        annotations: エクスポート対象のアノテーション。
        class_names: カテゴリ順を固定するためのクラス名リスト。
        output_path: 出力先の .json パス。
        segmentation_format: "polygon" か "rle"。
        dropped: 書き出せなかったインスタンスの説明を追記するリスト。
            polygon 形式では 2x2px 以下のマスクが輪郭を作れず落ちるため、
            呼び出し側が件数をユーザーに伝えられるようにする。
        image_root: file_name をこのディレクトリからの相対パスにする。
            None だと絶対パスになる。詳細は image_file_name を参照。

    Returns:
        書き出した COCO 辞書。
    """
    # カテゴリ ID は 1 始まり（COCO の慣例）。
    category_ids = {name: index + 1 for index, name in enumerate(class_names)}

    coco: dict = {
        "info": {
            "description": "INSID3 Labeler export",
            "date_created": datetime.now(timezone.utc).isoformat(),
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": category_id, "name": name, "supercategory": "defect"}
            for name, category_id in category_ids.items()
        ],
    }

    annotation_id = 1
    for image_id, annotation in enumerate(annotations, start=1):
        coco["images"].append(
            {
                "id": image_id,
                "file_name": image_file_name(annotation.image_path, image_root),
                "width": annotation.width,
                "height": annotation.height,
            }
        )

        for instance in annotation.instances:
            category_id = category_ids.get(instance.class_name)
            if category_id is None:
                # プロジェクトから削除されたクラスは書き出さない。
                continue

            if segmentation_format == "polygon":
                segmentation = mask_to_polygons(instance.mask())
                if not segmentation:
                    # ポリゴン化できないほど小さいマスク（2x2px 以下）。
                    # 黙って落とすと学習データから欠陥が消えるので記録する。
                    if dropped is not None:
                        dropped.append(
                            f"{Path(annotation.image_path).name}: "
                            f"{instance.class_name} ({instance.area()} px)"
                        )
                    continue
            else:
                segmentation = instance.rle

            x, y, w, h = rle_codec.to_bbox(instance.rle)
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "segmentation": segmentation,
                    "area": instance.area(),
                    "bbox": [x, y, w, h],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return coco
