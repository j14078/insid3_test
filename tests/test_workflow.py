"""参照づくり → スキップ → 一括処理 → レビュー の動線のテスト。

「参照を数枚作ってから残りを一括処理」という実際の使い方を、
途中で人の作業が壊れないかという観点で押さえる。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from insid3_labeler.config import AppConfig
from insid3_labeler.session import LabelSession
from insid3_labeler.store.annotations import SOURCE_AUTO, SOURCE_MANUAL

from conftest import circle_mask, synthetic_image


class TestRegisterReference:
    def test_registers_reference_and_annotation(self, session):
        image = session.load_image(session.project.images[0])
        mask = circle_mask((30, 30))

        message = session.register_reference("blob", image, mask)

        assert "参照を登録" in message
        assert session.bank.count("blob") == 1

        annotation = session.current_annotation()
        # 手で描いたマスクは人間が作った正解。データセットから漏らさない。
        assert len(annotation.instances) == 1
        assert annotation.instances[0].source == SOURCE_MANUAL
        assert annotation.reviewed

    def test_reference_only_when_disabled(self, session):
        image = session.load_image(session.project.images[0])
        session.register_reference("blob", image, circle_mask((30, 30)), also_annotate=False)

        assert session.bank.count("blob") == 1
        assert session.current_annotation() is None

    def test_mismatched_size_does_not_annotate(self, session):
        # 別画像（アップロードしたお手本など）のマスクを現在の画像に貼ると、
        # 存在しない場所に欠陥があることになる。
        other = np.full((40, 40, 3), 100, dtype=np.uint8)
        other[10:30, 10:30] = (230, 40, 40)
        mask = np.zeros((40, 40), dtype=bool)
        mask[10:30, 10:30] = True

        message = session.register_reference("blob", other, mask)

        assert session.bank.count("blob") == 1
        assert "アノテーションには追加していません" in message
        assert session.current_annotation() is None

    def test_empty_class_name_rejected(self, session):
        image = session.load_image(session.project.images[0])
        with pytest.raises(ValueError, match="クラス名"):
            session.register_reference("   ", image, circle_mask((30, 30)))


class TestSkip:
    def test_skip_is_persisted(self, seeded_session):
        seeded_session.goto(1)
        assert seeded_session.skip_for_reference()

        reloaded = LabelSession(seeded_session.config)
        reloaded.goto(1)
        # 再起動しても同じ難しい画像に戻らない。
        assert reloaded.current_annotation().reference_skipped
        assert not reloaded.is_reference_candidate(reloaded.current_path)

    def test_skipped_image_is_still_an_autorun_target(self, seeded_session):
        seeded_session.goto(1)
        seeded_session.skip_for_reference()
        # 参照にはしないが、推論には回して後でレビューで直す。
        assert seeded_session.is_autorun_target(seeded_session.project.images[1])

    def test_candidate_navigation_skips_done_images(self, seeded_session):
        image = seeded_session.load_image(seeded_session.project.images[0])
        seeded_session.goto(0)
        seeded_session.register_reference("blob", image, circle_mask((30, 30)))
        seeded_session.goto(1)
        seeded_session.skip_for_reference()

        # 0 は参照済み、1 はスキップ済みなので、残るのは 2 だけ。
        assert seeded_session.next_reference_candidate(0) == 2

    def test_progress_counts_remaining(self, seeded_session):
        remaining, total = seeded_session.reference_progress()
        assert (remaining, total) == (3, 3)

        seeded_session.goto(0)
        seeded_session.skip_for_reference()
        assert seeded_session.reference_progress()[0] == 2

    def test_goto_candidate_returns_false_when_none_left(self, seeded_session):
        for index in range(seeded_session.image_count):
            seeded_session.goto(index)
            seeded_session.skip_for_reference()
        assert not seeded_session.goto_reference_candidate()


class TestAutorunDoesNotDestroyWork:
    def test_in_progress_image_is_not_overwritten(self, seeded_session):
        """回帰テスト: 確定を押していない作業中の画像が一括処理で消えた。"""
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        assert not seeded_session.current_annotation().reviewed

        seeded_session.autorun(["blob"], threshold=0.0)

        seeded_session.project._annotation_cache.clear()
        annotation = seeded_session.project.load_annotation(
            seeded_session.project.images[0]
        )
        assert len(annotation.instances) == 1
        assert annotation.instances[0].source == SOURCE_MANUAL

    def test_reference_image_is_not_overwritten(self, session):
        image = session.load_image(session.project.images[0])
        session.goto(0)
        session.register_reference("blob", image, circle_mask((30, 30)))

        result = session.autorun(["blob"], threshold=0.0)

        # 参照にした画像は確定済みなので対象外。残り 2 枚だけ処理される。
        assert result.processed == 2
        assert session.project.load_annotation(
            session.project.images[0]
        ).instances[0].source == SOURCE_MANUAL

    def test_redo_rebuilds_everything(self, seeded_session):
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))

        result = seeded_session.autorun(["blob"], threshold=0.0, redo=True)

        assert result.processed == 3
        seeded_session.project._annotation_cache.clear()
        annotation = seeded_session.project.load_annotation(
            seeded_session.project.images[0]
        )
        # やり直しは明示的に選んだときだけ。人の作業も消える。
        assert all(i.source == SOURCE_AUTO for i in annotation.instances)

    def test_pending_count_shrinks_after_run(self, seeded_session):
        assert seeded_session.autorun_pending() == 3
        seeded_session.autorun(["blob"], threshold=0.0, limit=1)
        assert seeded_session.autorun_pending() == 2


class TestSwitchImagesDir:
    def _make_folder(self, root: Path, name: str, count: int) -> Path:
        folder = root / name
        folder.mkdir(parents=True)
        for index in range(count):
            Image.fromarray(synthetic_image((30, 30))).save(folder / f"{name}{index}.png")
        return folder

    def test_switch_keeps_classes_and_references(self, seeded_session, tmp_path):
        other = self._make_folder(tmp_path, "other", 2)

        count = seeded_session.switch_images_dir(other)

        assert count == 2
        assert seeded_session.image_count == 2
        # 参照バンクとクラスは project 側にあるので使い回せる。
        assert seeded_session.bank.count("blob") == 1
        assert seeded_session.project.class_names() == ["blob"]

    def test_annotations_do_not_mix_between_folders(self, seeded_session, tmp_path):
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        first_folder = seeded_session.config.images_dir

        other = self._make_folder(tmp_path, "other", 2)
        seeded_session.switch_images_dir(other)
        assert all(
            seeded_session.project.load_annotation(p) is None
            for p in seeded_session.project.images
        )

        seeded_session.switch_images_dir(first_folder)
        assert seeded_session.project.load_annotation(
            seeded_session.project.images[0]
        ).instances

    def test_switch_clears_candidates(self, seeded_session, tmp_path):
        seeded_session.predict(["blob"])
        assert seeded_session.candidates

        seeded_session.switch_images_dir(self._make_folder(tmp_path, "other", 1))
        # 別フォルダの画像に前フォルダの候補を採用できてはいけない。
        assert seeded_session.candidates == []
        assert seeded_session.index == 0

    def test_missing_folder_raises(self, seeded_session, tmp_path):
        with pytest.raises(ValueError, match="フォルダがありません"):
            seeded_session.switch_images_dir(tmp_path / "nope")

    def test_autorun_runs_on_the_new_folder(self, seeded_session, tmp_path):
        other = self._make_folder(tmp_path, "other", 2)
        seeded_session.switch_images_dir(other)

        result = seeded_session.autorun(["blob"], threshold=0.0)
        assert result.processed == 2
