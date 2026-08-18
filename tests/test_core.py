"""RLE・インスタンス分割・参照バンクの単体テスト。"""

from __future__ import annotations

import numpy as np
import pytest

from insid3_labeler.instances import plausibility_score, split_mask
from insid3_labeler.refs import ACCEPTED, SEED
from insid3_labeler.store import rle as rle_codec

from conftest import circle_mask


class TestRle:
    def test_roundtrip(self):
        mask = circle_mask((40, 40), radius=15)
        assert np.array_equal(rle_codec.decode(rle_codec.encode(mask)), mask)

    def test_area_matches_mask(self):
        mask = circle_mask((40, 40), radius=15)
        assert rle_codec.area(rle_codec.encode(mask)) == int(mask.sum())

    def test_mask_starting_with_foreground(self):
        # counts は 0 の連長から始まる約束。左上が前景だと長さ 0 の
        # ダミーが要る。ここを落とすと 1 画素ずれる。
        mask = np.zeros((4, 4), dtype=bool)
        mask[0, 0] = True
        encoded = rle_codec.encode(mask)
        assert encoded["counts"][0] == 0
        assert np.array_equal(rle_codec.decode(encoded), mask)

    def test_empty_mask_bbox(self):
        encoded = rle_codec.encode(np.zeros((5, 5), dtype=bool))
        assert rle_codec.to_bbox(encoded) == [0, 0, 0, 0]


class TestSplitMask:
    def test_splits_two_blobs(self):
        mask = circle_mask((20, 20), radius=8) | circle_mask((70, 70), radius=8)
        pieces = split_mask(mask, min_area=4)
        assert len(pieces) == 2
        assert all(piece.sum() > 0 for piece in pieces)

    def test_merges_when_split_disabled(self):
        mask = circle_mask((20, 20), radius=8) | circle_mask((70, 70), radius=8)
        pieces = split_mask(mask, min_area=4, split=False)
        assert len(pieces) == 1
        assert pieces[0].sum() == mask.sum()

    def test_drops_small_islands(self):
        mask = circle_mask((20, 20), radius=8)
        mask[80, 80] = True  # 1 画素のノイズ
        pieces = split_mask(mask, min_area=10)
        assert len(pieces) == 1
        assert not pieces[0][80, 80]

    def test_empty_mask(self):
        assert split_mask(np.zeros((10, 10), dtype=bool)) == []

    def test_sorted_by_area_descending(self):
        mask = circle_mask((20, 20), radius=12) | circle_mask((70, 70), radius=5)
        pieces = split_mask(mask, min_area=4)
        assert pieces[0].sum() > pieces[1].sum()


class TestPlausibilityScore:
    def test_matching_area_scores_high(self):
        mask = circle_mask((40, 40), radius=12)
        ratio = mask.sum() / mask.size
        assert plausibility_score(mask, (ratio, 0.0)) > 0.95

    def test_wildly_larger_area_scores_low(self):
        mask = np.ones((96, 96), dtype=bool)
        assert plausibility_score(mask, (0.01, 0.0)) < 0.2

    def test_empty_mask_scores_zero(self):
        assert plausibility_score(np.zeros((10, 10), dtype=bool), (0.1, 0.0)) == 0.0

    def test_without_reference_returns_neutral(self):
        # 「スコアが無い」を 0 にするとレビューの優先順位が壊れる。
        assert plausibility_score(circle_mask((40, 40)), None) == 0.5


class TestReferenceBank:
    def test_add_and_reload(self, session):
        from insid3_labeler.refs import ReferenceBank

        image = session.load_image(session.project.images[0])
        session.bank.add("blob", image, circle_mask((30, 30)))

        reloaded = ReferenceBank(session.config)
        assert reloaded.count("blob") == 1

    def test_rejects_empty_mask(self, session):
        image = session.load_image(session.project.images[0])
        with pytest.raises(ValueError, match="空"):
            session.bank.add("blob", image, np.zeros(image.shape[:2], dtype=bool))

    def test_rejects_size_mismatch(self, session):
        image = session.load_image(session.project.images[0])
        with pytest.raises(ValueError, match="大きさ"):
            session.bank.add("blob", image, np.ones((10, 10), dtype=bool))

    def test_select_prefers_seed_then_newest(self, session):
        image = session.load_image(session.project.images[0])
        seed = session.bank.add("blob", image, circle_mask((30, 30)), kind=SEED)
        session.bank.add("blob", image, circle_mask((30, 30), 10), kind=ACCEPTED)
        newest = session.bank.add("blob", image, circle_mask((30, 30), 11), kind=ACCEPTED)

        selected = session.bank.select("blob", shots=2)
        assert [r.id for r in selected] == [seed.id, newest.id]

    def test_select_without_references(self, session):
        assert session.bank.select("unknown", shots=1) == []

    def test_remove_deletes_files(self, session):
        image = session.load_image(session.project.images[0])
        ref = session.bank.add("blob", image, circle_mask((30, 30)))
        image_path = session.bank.image_path(ref)

        assert session.bank.remove(ref.id)
        assert not image_path.exists()
        assert session.bank.count("blob") == 0

    def test_load_drops_references_with_missing_files(self, session):
        from insid3_labeler.refs import ReferenceBank

        image = session.load_image(session.project.images[0])
        ref = session.bank.add("blob", image, circle_mask((30, 30)))
        session.bank.mask_path(ref).unlink()

        # 実体が消えた参照を抱えたまま推論に進むと、原因の分かりにくい
        # 失敗になる。読み込み時に落とす。
        assert ReferenceBank(session.config).count("blob") == 0
