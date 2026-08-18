"""エクスポート（COCO / YOLO / PNG マスク）のテスト。"""

from __future__ import annotations

import json

import numpy as np

from insid3_labeler.export import (
    export_coco,
    export_png_masks,
    export_yolo_det,
    export_yolo_seg,
    split_annotations,
)

from conftest import circle_mask


def _annotated(session, count: int = 3):
    """全画像に手描きインスタンスを 1 件ずつ入れて確定させる。"""
    session.project.add_class("blob")
    for index in range(min(count, session.image_count)):
        session.goto(index)
        session.add_manual_instance("blob", circle_mask((30, 30), radius=10))
        session.mark_reviewed()
    return [a for a in session.project.all_annotations() if a.instances]


class TestCoco:
    def test_polygon_export(self, session, tmp_path):
        annotations = _annotated(session)
        path = tmp_path / "coco.json"
        export_coco(annotations, ["blob"], path)

        data = json.loads(path.read_text(encoding="utf-8"))
        assert len(data["images"]) == len(annotations)
        assert len(data["annotations"]) == len(annotations)
        assert data["categories"][0]["name"] == "blob"
        # polygon は [x1, y1, x2, y2, ...] のリストのリスト。
        assert isinstance(data["annotations"][0]["segmentation"][0], list)

    def test_rle_export(self, session, tmp_path):
        annotations = _annotated(session)
        path = tmp_path / "coco_rle.json"
        export_coco(annotations, ["blob"], path, segmentation_format="rle")

        data = json.loads(path.read_text(encoding="utf-8"))
        assert "counts" in data["annotations"][0]["segmentation"]

    def test_unknown_class_is_skipped(self, session, tmp_path):
        annotations = _annotated(session)
        path = tmp_path / "coco.json"
        # 削除されたクラスのインスタンスは書き出さない。
        export_coco(annotations, ["other"], path)
        assert json.loads(path.read_text(encoding="utf-8"))["annotations"] == []

    def test_tiny_mask_is_reported_not_silently_dropped(self, session, tmp_path):
        session.project.add_class("blob")
        session.goto(0)
        tiny = np.zeros((96, 96), dtype=bool)
        tiny[10, 10] = True
        session.add_manual_instance("blob", tiny)
        session.mark_reviewed()

        dropped: list[str] = []
        export_coco(
            [session.current_annotation()], ["blob"], tmp_path / "coco.json",
            dropped=dropped,
        )
        assert len(dropped) == 1


class TestYolo:
    def test_seg_layout(self, session, tmp_path):
        annotations = _annotated(session)
        output = tmp_path / "yolo_seg"
        split = export_yolo_seg(annotations, ["blob"], output, val_ratio=0.0)

        assert (output / "data.yaml").exists()
        assert list((output / "labels" / "train").glob("*.txt"))
        assert len(split.train) == len(annotations)

        line = next((output / "labels" / "train").glob("*.txt")).read_text().strip()
        values = line.split()
        assert values[0] == "0"
        # 座標は 0〜1 に正規化されている。
        assert all(0.0 <= float(v) <= 1.0 for v in values[1:])

    def test_det_keeps_tiny_masks(self, session, tmp_path):
        session.project.add_class("blob")
        session.goto(0)
        tiny = np.zeros((96, 96), dtype=bool)
        tiny[10, 10] = True
        session.add_manual_instance("blob", tiny)
        session.mark_reviewed()

        output = tmp_path / "yolo_det"
        dropped: list[str] = []
        export_yolo_det(
            [session.current_annotation()], ["blob"], output,
            val_ratio=0.0, dropped=dropped,
        )
        # 検出形式は輪郭抽出を通さないので、1 画素でも箱として残る。
        assert dropped == []
        assert next((output / "labels" / "train").glob("*.txt")).read_text().strip()

    def test_data_yaml_has_no_path_key(self, session, tmp_path):
        annotations = _annotated(session)
        output = tmp_path / "yolo"
        export_yolo_seg(annotations, ["blob"], output, val_ratio=0.0)

        text = (output / "data.yaml").read_text(encoding="utf-8")
        # path: を書くと Ultralytics が ~/datasets を基準に解決して落ちる。
        assert "path:" not in text
        assert "train: images/train" in text

    def test_val_falls_back_to_train_when_empty(self, session, tmp_path):
        annotations = _annotated(session)
        output = tmp_path / "yolo"
        export_yolo_seg(annotations, ["blob"], output, val_ratio=0.0)
        assert "val: images/train" in (output / "data.yaml").read_text(encoding="utf-8")

    def test_class_name_with_colon_is_quoted(self, session, tmp_path):
        annotations = _annotated(session)
        output = tmp_path / "yolo"
        export_yolo_seg(annotations, ["傷: 深い"], output, val_ratio=0.0)

        import yaml

        data = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
        assert data["names"][0] == "傷: 深い"


class TestSplit:
    def test_split_is_deterministic(self, session):
        annotations = _annotated(session)
        first = split_annotations(annotations, val_ratio=0.34)
        second = split_annotations(annotations, val_ratio=0.34)
        # ランダムだと再エクスポートのたびに val が入れ替わり、
        # 前回 val だった画像が train に移ってリークする。
        assert [a.image_path for a in first.val] == [a.image_path for a in second.val]

    def test_image_appears_in_only_one_subset(self, session):
        annotations = _annotated(session)
        split = split_annotations(annotations, val_ratio=0.34)
        train = {a.image_path for a in split.train}
        val = {a.image_path for a in split.val}
        assert not (train & val)


class TestPngMasks:
    def test_writes_one_png_per_image(self, session, tmp_path):
        annotations = _annotated(session)
        output = tmp_path / "masks"
        written = export_png_masks(annotations, ["blob"], output)

        assert len(written) == len(annotations)

        from PIL import Image

        array = np.array(Image.open(written[0]))
        # 画素値はクラスインデックス（背景 0、blob は 1）。
        assert set(np.unique(array)) <= {0, 1}
        assert (array == 1).any()


class TestCocoFileName:
    def test_same_name_in_different_folders_stays_unique(self, tmp_path):
        from insid3_labeler.export.coco import image_file_name

        root = tmp_path / "images"
        a = root / "lineA" / "img.png"
        b = root / "lineB" / "img.png"

        names = {image_file_name(str(a), root), image_file_name(str(b), root)}
        # 再帰走査が前提なので、名前だけでは衝突して別画像を読んでしまう。
        assert names == {"lineA/img.png", "lineB/img.png"}

    def test_path_outside_root_falls_back_to_absolute(self, tmp_path):
        from insid3_labeler.export.coco import image_file_name

        outside = tmp_path / "elsewhere" / "img.png"
        name = image_file_name(str(outside), tmp_path / "images")
        # 相対化できない画像でも一意性は保つ。
        assert name.endswith("elsewhere/img.png")
        assert "elsewhere" in name

    def test_export_writes_unique_names(self, session, tmp_path):
        annotations = _annotated(session)
        path = tmp_path / "coco.json"
        export_coco(
            annotations, ["blob"], path, image_root=session.config.images_dir
        )

        data = json.loads(path.read_text(encoding="utf-8"))
        names = [image["file_name"] for image in data["images"]]
        assert len(set(names)) == len(names)


class TestNegativeImages:
    def test_reviewed_empty_image_is_exported(self, session, tmp_path):
        """欠陥なしと人が確認した画像は負例として残す。"""
        session.project.add_class("blob")
        session.goto(0)
        session.mark_reviewed()  # 何も無いまま確定＝欠陥なし
        session.goto(1)
        session.add_manual_instance("blob", circle_mask((30, 30), radius=10))
        session.mark_reviewed()

        annotations = [
            a for a in session.project.all_annotations() if a.instances or a.reviewed
        ]
        assert len(annotations) == 2

        path = tmp_path / "coco.json"
        export_coco(annotations, ["blob"], path)
        data = json.loads(path.read_text(encoding="utf-8"))
        # 画像は 2 枚、アノテーションは 1 件（負例には矩形が付かない）。
        assert len(data["images"]) == 2
        assert len(data["annotations"]) == 1

    def test_yolo_writes_empty_label_file_for_negative(self, session, tmp_path):
        session.project.add_class("blob")
        session.goto(0)
        session.mark_reviewed()

        output = tmp_path / "yolo"
        export_yolo_seg(
            [session.current_annotation()], ["blob"], output, val_ratio=0.0
        )
        label = next((output / "labels" / "train").glob("*.txt"))
        # Ultralytics は空のラベルファイルを「背景のみ」として学習に使う。
        assert label.read_text().strip() == ""
