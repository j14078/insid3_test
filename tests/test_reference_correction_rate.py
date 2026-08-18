"""参照づくりの修正率（クリックで取れた領域 → ブラシ修正）のテスト。

「クリック選択が実用に足るか」を数字で見るための指標。
レビューの修正率と同じ形（ベースラインとの XOR ÷ ベースライン面積）で、
違うのは測る相手だけ ―― あちらは一括処理の出力、こちらはクリックの塊。

とくに押さえたいのは **0.0 と None の区別**。
0.0 は「直す必要が無かった」、None は「クリックを使っていないので測れない」。
ここを混ぜると、ブラシだけで作った参照が「修正ゼロの優等生」として
平均に混ざり、クリック選択が効いていない事実を隠してしまう。
"""

from __future__ import annotations

import json

import numpy as np

from insid3_labeler.refs import ACCEPTED
from conftest import IMAGE_SIZE, circle_mask


def _brush_over(session, extra: np.ndarray) -> None:
    """いまの選択にブラシで足した、という状態を作る。"""
    session.set_draft_mask(session.draft_mask | extra)


class TestMeasurement:
    def test_no_draft_at_all_is_unmeasurable(self, session):
        assert session.draft_correction_rate() is None

    def test_clicks_only_is_zero(self, session):
        """クリックだけで登録したなら、直していないので 0.0。

        None ではない。「測ったうえで修正ゼロ」なので、平均に入れてよい。
        """
        session.click_draft(30, 30)

        assert session.draft_correction_rate() == 0.0

    def test_brush_only_is_unmeasurable(self, session):
        """クリックを使わずブラシだけで描いた場合は測れない。

        比べる相手（クリックで取れた塊）が存在しないので 0.0 にはできない。
        """
        session.set_draft_mask(circle_mask((30, 30)))

        assert session.draft_mask is not None
        assert session.draft_correction_rate() is None

    def test_brushing_after_a_click_is_measured(self, session):
        session.click_draft(30, 30)
        baseline = int(session.draft_baseline.sum())

        # 選択から離れたところに 20x20 足す。
        extra = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
        extra[70:90, 70:90] = True
        _brush_over(session, extra)

        rate = session.draft_correction_rate()
        assert rate is not None
        assert rate == 400 / baseline

    def test_the_denominator_is_the_clicked_area(self, session):
        """分母はクリックで取れた面積で固定。

        直した後の面積を分母にすると「消すほど率が上がる」という
        過大評価になる（レビューの修正率と同じ理由）。
        """
        session.click_draft(30, 30)
        baseline = int(session.draft_baseline.sum())

        # クリックで取れた領域の大半を消す。
        kept = session.draft_baseline.copy()
        kept[:60, :] = False
        session.set_draft_mask(kept)

        removed = baseline - int(kept.sum())
        assert session.draft_correction_rate() == removed / baseline

    def test_the_rate_is_capped_at_one(self, session):
        session.click_draft(30, 30)

        # クリック領域と重ならない、はるかに大きい範囲に置き換える。
        replacement = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
        replacement[60:, 60:] = True
        session.set_draft_mask(replacement)

        assert session.draft_correction_rate() == 1.0

    def test_the_baseline_only_accumulates_clicks(self, session):
        """ブラシで足した分はベースラインに入らない。

        入れてしまうと、次のクリックの時点で差が 0 に戻り、
        それまでの修正がすべて無かったことになる。
        """
        session.click_draft(30, 30)
        after_click = session.draft_baseline.copy()

        extra = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
        extra[70:90, 70:90] = True
        _brush_over(session, extra)

        assert np.array_equal(session.draft_baseline, after_click)
        assert session.draft_correction_rate() > 0.0

    def test_a_click_after_brushing_keeps_the_earlier_correction(self, session):
        """ブラシ → さらにクリック、と交互に来ても修正分が消えない。"""
        image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 120, dtype=np.uint8)
        image[circle_mask((25, 25), radius=9)] = (230, 40, 40)
        image[circle_mask((70, 70), radius=9)] = (40, 60, 230)
        session._image_cache[str(session.project.images[0])] = image

        session.click_draft(25, 25)
        extra = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
        extra[45:55, 45:55] = True
        _brush_over(session, extra)
        session.click_draft(70, 70)

        # 2 回目のクリック分はベースラインにも入るので修正には数えない。
        # ブラシで足した 100px はそのまま残る。
        assert session.draft_correction_rate() == 100 / int(session.draft_baseline.sum())


class TestResetPoints:
    """描きかけを捨てる経路では、ベースラインも一緒に捨てること。

    残ると、次に作る参照が「前の選択からの差」で測られる。
    """

    def test_clear_draft_resets_the_baseline(self, session):
        session.click_draft(30, 30)

        session.clear_draft()

        assert session.draft_baseline is None
        assert session.draft_correction_rate() is None

    def test_changing_image_resets_the_baseline(self, session):
        session.click_draft(30, 30)

        session.goto(1)

        assert session.draft_baseline is None

    def test_autorun_resets_the_baseline(self, seeded_session):
        seeded_session.goto(0)
        seeded_session.click_draft(30, 30)

        seeded_session.autorun(["blob"], threshold=0.0)

        assert seeded_session.draft_baseline is None

    def test_switching_folder_resets_the_baseline(self, seeded_session, tmp_path):
        from PIL import Image

        from conftest import synthetic_image

        other = tmp_path / "other"
        other.mkdir()
        Image.fromarray(synthetic_image((30, 30))).save(other / "a.png")
        seeded_session.click_draft(30, 30)

        seeded_session.switch_images_dir(other)

        assert seeded_session.draft_baseline is None

    def test_emptying_the_selection_resets_the_baseline(self, session):
        """クリックを引いて選択が空になったら、ベースラインも捨てる。

        残すと、次に塗った内容が「全部が修正」に見える。
        """
        session.click_draft(30, 30)
        session.click_draft(30, 30, positive=False)

        assert session.draft_mask is None
        assert session.draft_baseline is None
        assert session.draft_correction_rate() is None

    def test_registering_resets_the_baseline(self, session):
        session.click_draft(30, 30)

        session.register_reference(
            "blob", session.load_image(session.project.images[0]), session.draft_mask
        )

        assert session.draft_baseline is None


class TestStoredOnTheReference:
    def test_the_rate_is_saved_with_the_reference(self, session):
        session.click_draft(30, 30)
        extra = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
        extra[70:90, 70:90] = True
        _brush_over(session, extra)
        expected = session.draft_correction_rate()

        session.register_reference(
            "blob", session.load_image(session.project.images[0]), session.draft_mask
        )

        assert session.bank.references[0].click_correction_rate == expected

    def test_clicks_only_is_stored_as_zero(self, session):
        session.click_draft(30, 30)

        session.register_reference(
            "blob", session.load_image(session.project.images[0]), session.draft_mask
        )

        assert session.bank.references[0].click_correction_rate == 0.0

    def test_a_mask_from_elsewhere_is_not_measured(self, session):
        """画面で組み立てた選択とは別のマスクを渡された場合は測らない。

        外部から持ち込んだ手本に、いまの描きかけの数字を貼ってはいけない。
        """
        session.click_draft(30, 30)

        session.register_reference(
            "blob", session.load_image(session.project.images[0]), circle_mask((60, 60))
        )

        assert session.bank.references[0].click_correction_rate is None

    def test_a_promoted_prediction_is_not_measured(self, seeded_session):
        """予測からの昇格はクリックを経ていないので測れない。"""
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))

        seeded_session.promote_instance_to_reference(0)

        promoted = [r for r in seeded_session.bank.references if r.kind == ACCEPTED]
        assert len(promoted) == 1
        assert promoted[0].click_correction_rate is None

    def test_it_survives_a_reload(self, session):
        from insid3_labeler.refs import ReferenceBank

        session.click_draft(30, 30)
        session.register_reference(
            "blob", session.load_image(session.project.images[0]), session.draft_mask
        )

        reloaded = ReferenceBank(session.config)

        assert reloaded.references[0].click_correction_rate == 0.0

    def test_an_index_without_the_field_still_loads(self, session):
        """このフィールドが無い古い references.json も読めること。

        既存プロジェクトが開けなくなると、それまでの参照が丸ごと失われる。
        """
        from insid3_labeler.refs import ReferenceBank

        session.click_draft(30, 30)
        session.register_reference(
            "blob", session.load_image(session.project.images[0]), session.draft_mask
        )

        index = session.config.references_dir / "references.json"
        data = json.loads(index.read_text(encoding="utf-8"))
        for item in data["references"]:
            del item["click_correction_rate"]
        index.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        reloaded = ReferenceBank(session.config)

        assert len(reloaded.references) == 1
        assert reloaded.references[0].click_correction_rate is None


class TestAggregate:
    def _register(self, session, class_name: str, brush_extra: int) -> None:
        session.goto(0)
        session.clear_draft()
        session.click_draft(30, 30)
        if brush_extra:
            extra = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
            extra[70 : 70 + brush_extra, 70:80] = True
            _brush_over(session, extra)
        session.register_reference(
            class_name,
            session.load_image(session.project.images[0]),
            session.draft_mask,
        )

    def test_no_measurable_reference_gives_none(self, seeded_session):
        # seeded_session の参照はバンクに直接足したものなので測れない。
        assert seeded_session.bank.mean_click_correction_rate() is None

    def test_the_mean_ignores_unmeasurable_references(self, session):
        self._register(session, "blob", brush_extra=0)  # 0.0
        session.bank.add(  # クリックを経ていない参照
            "blob",
            session.load_image(session.project.images[0]),
            circle_mask((60, 60)),
            source_image="外部",
        )

        rates = session.bank.click_correction_rates()

        assert rates == [0.0]
        assert session.bank.mean_click_correction_rate() == 0.0

    def test_the_mean_is_per_class_when_asked(self, session):
        self._register(session, "blob", brush_extra=0)
        self._register(session, "scratch", brush_extra=10)

        blob = session.bank.mean_click_correction_rate("blob")
        scratch = session.bank.mean_click_correction_rate("scratch")

        assert blob == 0.0
        assert scratch > 0.0
        assert session.bank.mean_click_correction_rate() == (blob + scratch) / 2

    def test_renaming_a_class_carries_the_rates(self, session):
        """クラス改名で参照が移るので、平均も新しい名前で引ける。"""
        self._register(session, "blob", brush_extra=0)

        session.rename_class("blob", "scratch")

        assert session.bank.mean_click_correction_rate("scratch") == 0.0
        assert session.bank.mean_click_correction_rate("blob") is None
