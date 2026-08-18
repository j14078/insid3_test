"""クリックによる領域選択のテスト。

DINOv3 の重みは使わず、簡易バックエンドの色ベース特徴で経路を通す。
特徴の中身が変わっても「クリック位置の塊が返る」という契約は同じなので、
ここで押さえるのは座標の対応付けと足し引きの挙動。
"""

from __future__ import annotations

import numpy as np
import pytest

from insid3_labeler.engines.base import SegmentationEngine
from insid3_labeler.regions import RegionPicker, RegionTooLargeError

from conftest import IMAGE_SIZE, circle_mask


class TestPatchFeatures:
    def test_mock_engine_returns_normalized_grid(self, session):
        image = session.load_image(session.project.images[0])
        features = session.engine.patch_features(image)

        # DINOv3 と同じ刻み（image_size / 16）の格子。
        side = session.config.image_size // 16
        assert features.shape[:2] == (side, side)

        norms = np.linalg.norm(features, axis=2)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_base_engine_is_unsupported(self):
        # 対応していないバックエンドは、黙って変な結果を返すより例外。
        class Bare(SegmentationEngine):
            def predict(self, target, references):
                raise NotImplementedError

        with pytest.raises(NotImplementedError, match="領域選択"):
            Bare().patch_features(np.zeros((4, 4, 3), np.uint8))


class TestRegionPicker:
    def test_supported_for_mock_engine(self, session):
        assert session.picker.supported()

    def test_click_on_object_selects_it(self, session):
        image = session.load_image(session.project.images[0])
        # conftest の合成画像は (30, 30) 中心・半径 12 の円。
        mask = session.picker.region_at("k", image, x=30, y=30)

        assert mask.shape == image.shape[:2]
        assert mask[30, 30]

        # 円をおおむね覆い、背景まで大きく漏れていない。
        truth = circle_mask((30, 30))
        overlap = (mask & truth).sum() / truth.sum()
        assert overlap > 0.6
        assert mask.sum() < truth.sum() * 3

    def test_click_on_background_does_not_select_object(self, session):
        image = session.load_image(session.project.images[0])
        mask = session.picker.region_at("k", image, x=85, y=85)
        assert not mask[30, 30]

    def test_click_outside_image_returns_empty(self, session):
        image = session.load_image(session.project.images[0])
        assert not session.picker.region_at("k", image, x=999, y=5).any()

    def test_labels_are_cached_per_key(self, session):
        image = session.load_image(session.project.images[0])
        calls = []
        original = session.engine.patch_features

        def counting(img):
            calls.append(1)
            return original(img)

        session.engine.patch_features = counting
        session.picker.region_at("k", image, 30, 30)
        session.picker.region_at("k", image, 31, 31)
        # クラスタリングは数秒かかる。クリックのたびに走ると使いものにならない。
        assert len(calls) == 1

        session.picker.clear_cache()
        session.picker.region_at("k", image, 30, 30)
        assert len(calls) == 2

    def test_whole_cluster_picks_up_disconnected_parts(self, session):
        image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 120, dtype=np.uint8)
        left = circle_mask((30, 20), radius=9)
        right = circle_mask((30, 75), radius=9)
        image[left | right] = (230, 40, 40)

        connected = session.picker.region_at("a", image, x=20, y=30)
        whole = session.picker.region_at("a", image, x=20, y=30, whole_cluster=True)

        assert not connected[30, 75]
        assert whole[30, 75]

    def test_grid_too_large_is_rejected(self, session, monkeypatch):
        import insid3_labeler.regions as regions

        monkeypatch.setattr(regions, "MAX_PATCHES", 4)
        image = session.load_image(session.project.images[0])
        with pytest.raises(RegionTooLargeError):
            RegionPicker(session.engine, session.config).labels_for("k", image)


class TestClickDraft:
    def test_first_click_creates_draft(self, session):
        assert session.draft_mask is None
        assert session.click_draft(30, 30) == ""
        assert session.draft_mask is not None
        assert session.draft_mask[30, 30]
        assert session.draft_clicks == [(30, 30, 1)]

    def test_negative_click_removes_area(self, session):
        session.click_draft(30, 30)
        before = int(session.draft_mask.sum())

        session.click_draft(30, 30, positive=False)
        # 同じ領域を引いたので空になり、None に戻る。
        assert before > 0
        assert session.draft_mask is None

    def test_clicks_accumulate(self, session):
        image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 120, dtype=np.uint8)
        image[circle_mask((25, 25), radius=9)] = (230, 40, 40)
        image[circle_mask((70, 70), radius=9)] = (40, 60, 230)
        path = session.project.images[0]
        session._image_cache[str(path)] = image

        session.click_draft(25, 25)
        first = int(session.draft_mask.sum())
        session.click_draft(70, 70)

        assert int(session.draft_mask.sum()) > first
        assert session.draft_mask[25, 25] and session.draft_mask[70, 70]

    def test_changing_image_clears_draft(self, session):
        session.click_draft(30, 30)
        session.next_image()
        # 別画像に前の選択が残ったまま登録できると、
        # 写っていない場所のマスクを参照にしてしまう。
        assert session.draft_mask is None
        assert session.draft_clicks == []

    def test_registering_clears_draft(self, seeded_session):
        seeded_session.goto(0)
        seeded_session.click_draft(30, 30)
        seeded_session.register_reference(
            "blob", seeded_session.current_image(), seeded_session.draft_mask
        )
        assert seeded_session.draft_mask is None

    def test_set_draft_mask_from_brush(self, session):
        session.set_draft_mask(circle_mask((30, 30)))
        assert session.draft_mask is not None

        # 空マスクは「選択なし」として扱う。
        session.set_draft_mask(np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool))
        assert session.draft_mask is None

    def test_unsupported_engine_reports_clearly(self, session, monkeypatch):
        monkeypatch.setattr(session.picker, "supported", lambda: False)
        message = session.click_draft(30, 30)
        assert "対応していません" in message
        assert session.draft_mask is None
