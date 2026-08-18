"""状態が混ざった組み合わせのテスト。

既存のテストは「まっさらな状態から 1 本道を通す」形が中心で、
**別々に正しい操作を交差させたとき**に何が起きるかを見ていない。
前回はそこを突く形でデータ損失級のバグが出たので、ここでは

- クラスの改名・削除 × 参照バンク・保持中の候補
- 一括処理 × 描きかけの参照・作業中の画像
- フォルダ切り替え × エクスポート対象
- 自動処理由来と手描きが同じ画像に混ざったときの修正量

といった「交差点」だけを集めて押さえる。

「回帰テスト」と書いてあるものは、このファイルを書いたときに実測で見つけて
そのあと直した不具合。仕様の判断が要るもの（フォルダを跨いだエクスポートの
範囲、クラス削除の後始末）は望ましい形を決め打ちせず、
いまの挙動をそのまま固定してある。
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from insid3_labeler.export import export_coco
from insid3_labeler.store.annotations import SOURCE_AUTO, SOURCE_MANUAL

from conftest import circle_mask, synthetic_image


def _reload(session, index: int = 0):
    """キャッシュを捨ててディスクから読み直す。

    セッションはアノテーションをキャッシュするので、メモリ上のオブジェクトを
    見ているだけでは「保存されたか」を確かめたことにならない。
    """
    session.project._annotation_cache.clear()
    return session.project.load_annotation(session.project.images[index])


def _make_folder(root: Path, name: str, count: int) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    for index in range(count):
        Image.fromarray(synthetic_image((30, 30))).save(folder / f"{name}{index}.png")
    return folder


# ----------------------------------------------------------------------
# クラスの改名 × 参照バンク
# ----------------------------------------------------------------------


class TestClassRenameAndReferenceBank:
    """改名はアノテーションだけでなく参照バンクにも届く必要がある。

    参照バンクはこのツールの「学習」の実体なので、
    ここが追従しないと改名した瞬間にクラスが推論に使えなくなる。
    """

    def test_rename_updates_the_instances(self, seeded_session):
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))

        updated, _ = seeded_session.rename_class("blob", "scratch")

        assert updated == 1
        assert [i.class_name for i in _reload(seeded_session).instances] == ["scratch"]

    def test_rename_moves_the_reference_bank(self, seeded_session):
        """回帰テスト: 改名で参照が旧名に取り残され、バンクが迷子になっていた。"""
        assert seeded_session.bank.count("blob") == 1

        _, renamed = seeded_session.rename_class("blob", "scratch")

        assert renamed == 1
        assert seeded_session.bank.count("scratch") == 1
        assert seeded_session.bank.count("blob") == 0

    def test_renamed_class_is_still_usable_for_autorun(self, seeded_session):
        """回帰テスト: 改名するとそのクラスが推論に使えなくなっていた。"""
        seeded_session.rename_class("blob", "scratch")

        result = seeded_session.autorun(["scratch"], threshold=0.0, limit=1)

        assert result.skipped_no_reference == []
        assert result.processed == 1

    def test_no_reference_is_stranded_by_a_rename(self, seeded_session):
        """クラス一覧に出ない名前の参照が残っていないこと。

        UI はクラス一覧からしか操作させないので、取り残された参照は
        使うことも消すこともできない状態になる。
        """
        seeded_session.rename_class("blob", "scratch")

        stranded = seeded_session.bank.classes_with_references() - set(
            seeded_session.project.class_names()
        )
        assert stranded == set()

    def test_the_low_level_project_rename_does_not_reach_the_bank(self, seeded_session):
        """`Project.rename_class` 単体では参照バンクに届かない（届きようがない）。

        Project からはバンクが見えないので、UI・テストとも
        `LabelSession.rename_class` を使う必要がある。取り違えると
        参照が旧名に取り残されるので、その差をここで明示しておく。
        """
        seeded_session.project.rename_class("blob", "scratch")

        assert seeded_session.bank.count("scratch") == 0
        assert seeded_session.bank.count("blob") == 1


# ----------------------------------------------------------------------
# クラスの改名・削除 × 保持中の候補
# ----------------------------------------------------------------------


class TestClassChangeWithLiveCandidates:
    """推論した候補は古いクラス名を抱えたままメモリに残る。

    候補は `Candidate.class_name` に文字列で持っているだけなので、
    採用するまでの間にクラスを触ると、そのまま保存されて孤児になる。
    """

    def test_accepting_after_a_rename_uses_the_new_name(self, seeded_session):
        """回帰テスト: 改名前に出した候補が旧名のまま保存されていた。"""
        seeded_session.goto(0)
        assert seeded_session.predict(["blob"])

        seeded_session.rename_class("blob", "scratch")
        seeded_session.accept_candidates([0])

        assert [i.class_name for i in _reload(seeded_session).instances] == ["scratch"]

    def test_the_accepted_candidate_reaches_the_export(self, seeded_session, tmp_path):
        """実害が出ていた場所まで見る。

        旧名のまま保存されると、画面は「採用 1 件」と出るのに
        エクスポートが未知クラスとして黙って落としていた。
        """
        seeded_session.goto(0)
        seeded_session.predict(["blob"])
        seeded_session.rename_class("blob", "scratch")
        seeded_session.accept_candidates([0])
        seeded_session.mark_reviewed()

        annotation = _reload(seeded_session)
        path = tmp_path / "coco.json"
        export_coco([annotation], seeded_session.project.class_names(), path)
        data = json.loads(path.read_text(encoding="utf-8"))

        assert len(data["annotations"]) == 1
        assert data["categories"][0]["name"] == "scratch"

    def test_accepting_after_a_class_removal_still_saves_the_instance(
        self, seeded_session
    ):
        """削除したクラスの候補も、そのまま保存される（同じ孤児化の経路）。"""
        seeded_session.goto(0)
        seeded_session.predict(["blob"])
        seeded_session.project.remove_class("blob")

        assert seeded_session.accept_candidates([0]) == 1
        assert [i.class_name for i in _reload(seeded_session).instances] == ["blob"]
        assert seeded_session.project.class_names() == []


# ----------------------------------------------------------------------
# クラス削除 × 再作成
# ----------------------------------------------------------------------


class TestRemovedClassResurrection:
    """クラス削除はインスタンスも参照も消さない。同名で作り直すと戻る。"""

    def test_instances_survive_the_removal(self, seeded_session):
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))

        affected = seeded_session.project.remove_class("blob")

        assert affected == 1
        assert len(_reload(seeded_session).instances) == 1

    def test_references_survive_the_removal(self, seeded_session):
        seeded_session.project.remove_class("blob")

        # クラス一覧からは消えるが、参照バンクにはそのまま残る。
        assert seeded_session.project.class_names() == []
        assert seeded_session.bank.count("blob") == 1

    def test_recreating_the_same_name_brings_everything_back(self, seeded_session):
        """削除 → 同名で再作成で、消したつもりの中身がまるごと復活する。

        「間違えて作ったクラスを消す」ための操作なので普段は問題にならないが、
        同じ名前を意図的に付け直したときに古いインスタンスが混ざる。
        いまの挙動をそのまま固定しておく。
        """
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        seeded_session.project.remove_class("blob")

        seeded_session.project.add_class("blob")

        annotation = _reload(seeded_session)
        assert [i.class_name for i in annotation.instances] == ["blob"]
        assert seeded_session.bank.count("blob") == 1


# ----------------------------------------------------------------------
# フォルダ切り替え × エクスポート
# ----------------------------------------------------------------------


class TestExportAfterFolderSwitch:
    """エクスポートは「いま開いているフォルダ」の分しか出ない。

    `all_annotations()` は `project.images`（＝現在のフォルダの走査結果）を
    舐めるので、A で作業してから B に切り替えると A の分が対象から外れる。
    ファイル自体は消えていないので、戻せば出てくる。
    """

    def test_switching_hides_the_previous_folders_work(self, seeded_session, tmp_path):
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        seeded_session.mark_reviewed()
        assert len(seeded_session.project.all_annotations()) == 1

        seeded_session.switch_images_dir(_make_folder(tmp_path, "folder_b", 2))

        # B には作業が無いので 0 件。A の 1 件はここに出てこない。
        assert seeded_session.project.all_annotations() == []

    def test_the_annotation_file_is_not_deleted(self, seeded_session, tmp_path):
        """消えているのは「対象からの見え方」だけで、ファイルは残っている。"""
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        seeded_session.mark_reviewed()

        seeded_session.switch_images_dir(_make_folder(tmp_path, "folder_b", 2))

        saved = list(seeded_session.config.annotations_dir.glob("*.json"))
        assert len(saved) == 1

    def test_switching_back_restores_the_work(self, seeded_session, tmp_path):
        original = seeded_session.config.images_dir
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        seeded_session.mark_reviewed()

        seeded_session.switch_images_dir(_make_folder(tmp_path, "folder_b", 2))
        seeded_session.switch_images_dir(original)

        annotations = seeded_session.project.all_annotations()
        assert len(annotations) == 1
        assert annotations[0].instances[0].source == SOURCE_MANUAL


# ----------------------------------------------------------------------
# 一括処理 × 描きかけの参照
# ----------------------------------------------------------------------


class TestDraftAcrossAutorun:
    """参照づくりの途中で一括処理をかけたときに、描きかけが取り残される。

    `goto` と `switch_images_dir` は描きかけを捨てるが、`autorun` は捨てない。
    一括処理は表示中の画像のアノテーションも作り替えるので、
    前提が変わったマスクが手元に残る。
    """

    def test_autorun_clears_the_draft(self, seeded_session):
        """回帰テスト: 一括処理が描きかけを残し、前提の変わったマスクが手元に残った。"""
        seeded_session.goto(0)
        seeded_session.set_draft_mask(circle_mask((30, 30)))

        seeded_session.autorun(["blob"], threshold=0.0)

        assert seeded_session.draft_mask is None

    def test_registering_on_an_auto_image_does_not_confirm_unseen_auto_masks(
        self, seeded_session
    ):
        """一括処理済みの画像で参照を作っても、未確認の auto は確定させない。

        回帰テスト: 参照登録が無条件に reviewed を立てていたため、
        誰も目を通していない自動マスクが人間確認済みとしてデータセットに入った。
        """
        seeded_session.autorun(["blob"], threshold=0.0)
        seeded_session.goto(0)
        assert _reload(seeded_session).auto_generated

        message = seeded_session.register_reference(
            "blob",
            seeded_session.load_image(seeded_session.project.images[0]),
            circle_mask((30, 30)),
        )

        annotation = _reload(seeded_session)
        assert not annotation.reviewed
        assert "レビューで確認してください" in message
        # 参照と手描きインスタンスの登録自体は済んでいる。
        assert seeded_session.bank.count("blob") == 2
        assert SOURCE_MANUAL in [i.source for i in annotation.instances]

    def test_the_auto_image_stays_in_the_review_queue(self, seeded_session):
        seeded_session.autorun(["blob"], threshold=0.0)
        seeded_session.goto(0)

        seeded_session.register_reference(
            "blob",
            seeded_session.load_image(seeded_session.project.images[0]),
            circle_mask((30, 30)),
        )

        assert 0 in [index for index, _ in seeded_session.review_queue()]

    def test_a_clean_image_is_still_confirmed_on_registration(self, seeded_session):
        """auto が絡まない普段の参照づくりは、これまでどおり確定済みになる。"""
        seeded_session.goto(0)

        message = seeded_session.register_reference(
            "blob",
            seeded_session.load_image(seeded_session.project.images[0]),
            circle_mask((30, 30)),
        )

        assert "確定済みにしました" in message
        assert _reload(seeded_session).reviewed

    def test_autorun_discards_the_candidates_of_the_current_image(self, seeded_session):
        """候補のほうは捨てられる（描きかけとの非対称）。"""
        seeded_session.goto(0)
        assert seeded_session.predict(["blob"])

        seeded_session.autorun(["blob"], threshold=0.0)

        assert seeded_session.candidates == []

    def test_folder_switch_drops_both_the_draft_and_the_candidates(
        self, seeded_session, tmp_path
    ):
        seeded_session.goto(0)
        seeded_session.predict(["blob"])
        seeded_session.set_draft_mask(circle_mask((30, 30)))

        seeded_session.switch_images_dir(_make_folder(tmp_path, "folder_b", 2))

        assert seeded_session.candidates == []
        assert seeded_session.draft_mask is None


# ----------------------------------------------------------------------
# 自動処理 × 人の手が同じ画像に混ざったときの修正量
# ----------------------------------------------------------------------


class TestCorrectionMetricsWithMixedSources:
    """修正量は「自動処理の結果を人がどれだけ直したか」を測る指標。

    1 枚の中で auto / insid3 / manual が混ざったときに数え落としがないかを見る。
    """

    def _auto_processed(self, session):
        session.autorun(["blob"], threshold=0.0)
        session.goto(0)
        assert _reload(session).auto_generated
        return session

    def test_deleting_an_auto_instance_counts_as_a_correction(self, seeded_session):
        session = self._auto_processed(seeded_session)
        session.delete_instance(0)

        session.mark_reviewed()

        annotation = _reload(session)
        assert annotation.correction_count == 1
        assert annotation.correction_rate() > 0.0

    def test_adding_a_manual_instance_counts_as_a_correction(self, seeded_session):
        session = self._auto_processed(seeded_session)
        session.add_manual_instance("blob", circle_mask((60, 60), radius=6))

        session.mark_reviewed()

        assert _reload(session).correction_count == 1

    def test_accepting_a_candidate_on_an_auto_image_counts_as_a_correction(
        self, seeded_session
    ):
        session = self._auto_processed(seeded_session)
        before = len(_reload(session).instances)

        session.predict(["blob"])
        assert session.accept_candidates([0]) == 1
        assert len(_reload(session).instances) == before + 1

        session.mark_reviewed()

        # 回帰テスト: source="insid3" が manual にも auto にも入らず、
        # 採用した候補が修正量から丸ごと抜け落ちていた。
        assert _reload(session).correction_count >= 1


# ----------------------------------------------------------------------
# 一括処理のやり直し × 人の作業
# ----------------------------------------------------------------------


class TestRedoWithLimit:
    """`redo=True` は人の作業も消す（仕様）。limit と重なる形を固定しておく。

    `redo` は対象条件を丸ごと無視して先頭から `limit` 枚を作り直すので、
    「1 枚だけ試すつもりで limit=1」にすると、
    **先頭の画像が確定済みでも消える**。
    """

    def test_redo_with_limit_overwrites_reviewed_work(self, seeded_session):
        image = seeded_session.load_image(seeded_session.project.images[0])
        seeded_session.goto(0)
        seeded_session.register_reference("blob", image, circle_mask((30, 30)))
        assert _reload(seeded_session).reviewed

        seeded_session.autorun(["blob"], threshold=0.0, redo=True, limit=1)

        annotation = _reload(seeded_session)
        assert not annotation.reviewed
        assert [i.source for i in annotation.instances] == [SOURCE_AUTO]

    def test_redo_leaves_the_reference_bank_intact(self, seeded_session):
        """アノテーションは消えるが、参照は別ファイルなので残る。

        参照バンクが残るので、やり直しても『教えた指示』は失われない。
        """
        image = seeded_session.load_image(seeded_session.project.images[0])
        seeded_session.goto(0)
        seeded_session.register_reference("blob", image, circle_mask((30, 30)))
        before = seeded_session.bank.count("blob")

        seeded_session.autorun(["blob"], threshold=0.0, redo=True)

        assert seeded_session.bank.count("blob") == before

    def test_without_redo_the_reviewed_image_is_untouched(self, seeded_session):
        image = seeded_session.load_image(seeded_session.project.images[0])
        seeded_session.goto(0)
        seeded_session.register_reference("blob", image, circle_mask((30, 30)))

        seeded_session.autorun(["blob"], threshold=0.0, limit=1)

        assert [i.source for i in _reload(seeded_session).instances] == [SOURCE_MANUAL]


# ----------------------------------------------------------------------
# 検出 0 件の自動処理結果は 2 つのキューに同時に載る
# ----------------------------------------------------------------------


class TestEmptyAutoResultIsInTwoQueues:
    """一括処理が何も出さなかった画像は、参照候補にもレビュー待ちにも載る。

    `is_reference_candidate` はインスタンスの有無しか見ないので、
    `auto_generated` でも中身が空なら候補に戻ってくる。
    「自動で取れなかったなら人が手本を作る」動線としては自然なので、
    いまの挙動を意図として固定する。
    """

    def _empty_auto_run(self, session):
        # しきい値を 1.0 超にして 1 件も採用させない。
        session.autorun(["blob"], threshold=1.01)
        return session.project.images[0]

    def test_it_returns_to_the_reference_queue(self, seeded_session):
        path = self._empty_auto_run(seeded_session)

        assert seeded_session.is_reference_candidate(path)

    def test_it_is_not_processed_again(self, seeded_session):
        path = self._empty_auto_run(seeded_session)

        # auto_generated が立っているので二度目は対象外。
        assert not seeded_session.is_autorun_target(path)
        assert seeded_session.autorun_pending() == 0

    def test_it_waits_for_review_at_the_front_of_the_queue(self, seeded_session):
        self._empty_auto_run(seeded_session)

        queue = seeded_session.review_queue()
        assert len(queue) == seeded_session.image_count
        # 検出 0 件は見落としの可能性があるので先頭に来る。
        assert queue[0][1].instances == []

    def test_registering_a_reference_takes_it_out_of_both_queues(self, seeded_session):
        path = self._empty_auto_run(seeded_session)
        seeded_session.goto(0)

        seeded_session.register_reference(
            "blob", seeded_session.load_image(path), circle_mask((30, 30))
        )

        assert not seeded_session.is_reference_candidate(path)
        assert [index for index, _ in seeded_session.review_queue()] != [0]


# ----------------------------------------------------------------------
# 「参照にしない」× 既に作業がある画像
# ----------------------------------------------------------------------


class TestSkipOnAnAlreadyWorkedImage:
    """`skip_for_reference` は一括処理の対象条件を緩めてはいけない。

    「参照にしない」は未着手の画像を推論に回すための逃げ道なので、
    既に人の手が入った画像に押しても、その作業を一括処理に晒してはならない。
    """

    def test_skipping_a_reviewed_image_keeps_it_out_of_autorun(self, seeded_session):
        image = seeded_session.load_image(seeded_session.project.images[0])
        seeded_session.goto(0)
        seeded_session.register_reference("blob", image, circle_mask((30, 30)))

        assert seeded_session.skip_for_reference()

        annotation = _reload(seeded_session)
        assert annotation.reference_skipped
        assert annotation.reviewed
        assert not seeded_session.is_autorun_target(seeded_session.project.images[0])

    def test_skipping_an_in_progress_image_keeps_it_out_of_autorun(self, seeded_session):
        """確定を押していない作業中（インスタンスだけある）画像でも同じ。"""
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))

        assert seeded_session.skip_for_reference()

        assert not seeded_session.is_autorun_target(seeded_session.project.images[0])

    def test_skipping_does_not_drop_existing_instances(self, seeded_session):
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))

        seeded_session.skip_for_reference()

        assert [i.source for i in _reload(seeded_session).instances] == [SOURCE_MANUAL]

    def test_autorun_still_reaches_a_skipped_untouched_image(self, seeded_session):
        """手つかずの画像に押した場合は、これまでどおり一括処理に回る。"""
        seeded_session.goto(0)

        assert seeded_session.skip_for_reference()

        assert seeded_session.is_autorun_target(seeded_session.project.images[0])


# ----------------------------------------------------------------------
# 参照登録 × 別画像のマスク
# ----------------------------------------------------------------------


class TestReferenceFromAnotherImage:
    """表示中の画像と大きさが違うマスクは、アノテーションに入れない。

    外観検査では同じカメラで撮った同寸の画像が並ぶため、
    **大きさの一致は「同じ画像である」ことの証明にならない**。
    ここではサイズが違う場合に守られていることだけを押さえる。
    """

    def test_a_differently_sized_mask_is_not_annotated(self, seeded_session, tmp_path):
        seeded_session.goto(0)
        # 別の場所から持ち込んだ手本（画像とマスクは互いに同寸だが、
        # 表示中の 96x96 とは大きさが違う）。
        outside_image = synthetic_image((20, 20))[:40, :40]
        outside_mask = circle_mask((20, 20), radius=6)[:40, :40]

        message = seeded_session.register_reference(
            "blob", outside_image, outside_mask
        )

        assert "アノテーションには追加していません" in message
        assert seeded_session.project.load_annotation(
            seeded_session.project.images[0]
        ) is None

    def test_a_same_sized_mask_is_annotated_onto_the_current_image(self, seeded_session):
        """同寸なら通る。ここが上のコメントで言っている穴。"""
        seeded_session.goto(1)

        seeded_session.register_reference(
            "blob",
            seeded_session.load_image(seeded_session.project.images[0]),
            circle_mask((30, 30)),
        )

        # 画像 0 の見た目から作ったマスクが、画像 1 のアノテーションになる。
        annotation = _reload(seeded_session, index=1)
        assert annotation is not None
        assert [i.source for i in annotation.instances] == [SOURCE_MANUAL]


# ----------------------------------------------------------------------
# 昇格 × その後の改名・削除
# ----------------------------------------------------------------------


class TestPromotionAcrossClassChanges:
    def test_promoting_after_a_rename_uses_the_new_name(self, seeded_session):
        """インスタンスは改名に追従するので、昇格先も新しい名前になる。"""
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        seeded_session.rename_class("blob", "scratch")

        message = seeded_session.promote_instance_to_reference(0)

        assert "scratch" in message
        # 改名で移ってきた種 1 件 + 昇格した 1 件。
        assert seeded_session.bank.count("scratch") == 2
        assert seeded_session.bank.count("blob") == 0

    def test_promoting_an_orphaned_instance_recreates_a_stranded_class(
        self, seeded_session
    ):
        """クラスを消したあとに昇格させると、一覧に無い名前の参照が増える。

        `promote_instance_to_reference` はクラス定義を確認しないので、
        削除済みの名前で参照だけが積み上がる。
        """
        seeded_session.goto(0)
        seeded_session.add_manual_instance("blob", circle_mask((30, 30)))
        seeded_session.project.remove_class("blob")

        seeded_session.promote_instance_to_reference(0)

        assert "blob" not in seeded_session.project.class_names()
        assert seeded_session.bank.count("blob") == 2
