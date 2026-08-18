"""セッション（推論→採用→確定→一括処理→レビュー）のテスト。

推論は簡易バックエンドで行う。DINOv3 の重みが要らない代わりに、
「色が違う円を切れる」ことしか保証しないので、テストの合成画像は
その前提が成り立つように作ってある。
"""

from __future__ import annotations

import numpy as np

from insid3_labeler.refs import ACCEPTED
from insid3_labeler.store.annotations import SOURCE_AUTO, SOURCE_EDITED, SOURCE_MANUAL

from conftest import circle_mask


class TestPredictAndAccept:
    def test_predict_produces_candidates(self, seeded_session):
        candidates = seeded_session.predict(["blob"])
        assert candidates
        assert all(c.class_name == "blob" for c in candidates)

    def test_predict_without_reference_returns_nothing(self, session):
        session.project.add_class("blob")
        assert session.predict(["blob"]) == []

    def test_accept_saves_instance(self, seeded_session):
        seeded_session.predict(["blob"])
        assert seeded_session.accept_candidates([0]) == 1

        annotation = seeded_session.current_annotation()
        assert len(annotation.instances) == 1
        # 保存されていること（メモリ上だけでないこと）を確認する。
        assert seeded_session.project.annotation_path(
            seeded_session.current_path
        ).exists()

    def test_accepted_candidate_is_removed_from_list(self, seeded_session):
        seeded_session.predict(["blob"])
        before = len(seeded_session.candidates)
        seeded_session.accept_candidates([0])
        assert len(seeded_session.candidates) == before - 1

    def test_changing_image_discards_candidates(self, seeded_session):
        seeded_session.predict(["blob"])
        assert seeded_session.candidates
        seeded_session.next_image()
        # 前の画像の候補で「採用」できると、別画像のマスクが混入する。
        assert seeded_session.candidates == []


class TestEditing:
    def test_replace_mask_marks_edited(self, seeded_session):
        seeded_session.predict(["blob"])
        seeded_session.accept_candidates([0])

        seeded_session.replace_instance_mask(0, circle_mask((30, 30), radius=6))
        instance = seeded_session.current_annotation().instances[0]
        assert instance.source == SOURCE_EDITED

    def test_manual_instance_keeps_manual_source_after_edit(self, seeded_session):
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        seeded_session.replace_instance_mask(0, circle_mask((30, 30), radius=6))
        assert seeded_session.current_annotation().instances[0].source == SOURCE_MANUAL

    def test_empty_mask_deletes_instance(self, seeded_session):
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        # 全部消したのに面積 0 のインスタンスが残ると、エクスポートで
        # 退化した箱になる。削除として扱う。
        seeded_session.replace_instance_mask(0, np.zeros((96, 96), dtype=bool))
        assert seeded_session.current_annotation().instances == []

    def test_add_manual_rejects_empty_mask(self, seeded_session):
        assert not seeded_session.add_manual_instance(
            "blob", np.zeros((96, 96), dtype=bool)
        )


class TestPromotion:
    def test_promote_adds_accepted_reference(self, seeded_session):
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        message = seeded_session.promote_instance_to_reference(0)

        assert "参照に追加" in message
        assert seeded_session.bank.count("blob") == 2
        assert any(r.kind == ACCEPTED for r in seeded_session.bank.for_class("blob"))

    def test_promote_out_of_range(self, seeded_session):
        assert "ありません" in seeded_session.promote_instance_to_reference(5)


class TestAutorun:
    def test_autorun_marks_images_unreviewed(self, seeded_session):
        result = seeded_session.autorun(["blob"], threshold=0.0)

        assert result.processed == seeded_session.image_count
        for path in seeded_session.project.images:
            annotation = seeded_session.project.load_annotation(path)
            assert annotation.auto_generated
            # 人の目が入っていない状態を区別できないと、レビュー画面が機能しない。
            assert not annotation.reviewed
            assert all(i.source == SOURCE_AUTO for i in annotation.instances)

    def test_autorun_reports_classes_without_reference(self, seeded_session):
        seeded_session.project.add_class("other")
        result = seeded_session.autorun(["blob", "other"], threshold=0.0)
        assert result.skipped_no_reference == ["other"]

    def test_autorun_respects_limit(self, seeded_session):
        result = seeded_session.autorun(["blob"], threshold=0.0, limit=1)
        assert result.processed == 1

    def test_autorun_skips_already_processed(self, seeded_session):
        seeded_session.autorun(["blob"], threshold=0.0)
        second = seeded_session.autorun(["blob"], threshold=0.0)
        assert second.processed == 0

    def test_high_threshold_accepts_nothing(self, seeded_session):
        result = seeded_session.autorun(["blob"], threshold=1.01)
        assert result.accepted == 0


class TestReview:
    def test_queue_puts_empty_images_first(self, seeded_session):
        seeded_session.autorun(["blob"], threshold=0.0)

        # 1 枚を「検出 0 件」に変える。
        path = seeded_session.project.images[1]
        annotation = seeded_session.project.load_annotation(path)
        annotation.instances = []
        seeded_session.project.save_annotation(annotation)

        queue = seeded_session.review_queue()
        assert queue[0][1].image_path == str(path)

    def test_reviewed_images_leave_the_queue(self, seeded_session):
        seeded_session.autorun(["blob"], threshold=0.0)
        before = len(seeded_session.review_queue())

        seeded_session.goto(0)
        seeded_session.mark_reviewed()
        assert len(seeded_session.review_queue()) == before - 1

    def test_correction_rate_recorded_once(self, seeded_session):
        seeded_session.autorun(["blob"], threshold=0.0)
        seeded_session.goto(0)

        annotation = seeded_session.current_annotation()
        if annotation.instances:
            seeded_session.delete_instance(0)

        seeded_session.mark_reviewed()
        recorded = seeded_session.current_annotation().correction_rate_value

        # 2 回目の確定で値がぶれないこと。
        seeded_session.mark_reviewed()
        assert seeded_session.current_annotation().correction_rate_value == recorded


class TestNavigation:
    def test_goto_unreviewed_wraps_around(self, seeded_session):
        seeded_session.goto(2)
        assert seeded_session.goto_unreviewed()

    def test_goto_unreviewed_returns_false_when_all_done(self, seeded_session):
        for index in range(seeded_session.image_count):
            seeded_session.goto(index)
            seeded_session.mark_reviewed()
        assert not seeded_session.goto_unreviewed()

    def test_index_is_clamped(self, seeded_session):
        seeded_session.goto(999)
        assert seeded_session.index == seeded_session.image_count - 1


class TestStats:
    def test_counts_references_and_instances(self, seeded_session):
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        stats = seeded_session.stats()

        assert stats["instances_total"] == 1
        assert stats["instances_per_class"]["blob"] == 1
        assert stats["references_per_class"]["blob"] == 1
