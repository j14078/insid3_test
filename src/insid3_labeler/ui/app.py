"""Gradio UI。

**フェーズごとにタブを分けている。** 参照づくり・ラベリング・形状編集では
画像上のクリックの意味が変わるので、同じ画面に同居させると
「参照を描いたつもりで確定マスクを壊す」事故が起きる。
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from ..config import MAX_SHOTS
from ..export import (
    export_coco,
    export_png_masks,
    export_yolo_det,
    export_yolo_seg,
)
from ..session import DEFAULT_AUTO_THRESHOLD, LabelSession
from .overlay import burn_confirmed, draw_click_points, overlay_edit_mask

logger = logging.getLogger(__name__)

# 参照バンク一覧の列。
REFERENCE_COLUMNS = ["id", "クラス", "種別", "面積比", "修正率", "由来画像"]

# 確定インスタンス一覧の列。
INSTANCE_COLUMNS = ["#", "クラス", "面積(px)", "スコア", "由来"]

# レビュー待ち一覧の列。
REVIEW_COLUMNS = ["#", "ファイル", "件数", "最低スコア"]

SOURCE_LABELS = {
    "insid3": "推論→採用",
    "auto": "一括処理",
    "edited": "編集済み",
    "manual": "手描き",
}


def build_app(session: LabelSession) -> gr.Blocks:
    """セッションに紐づいた Gradio アプリを組み立てる。"""

    # ------------------------------------------------------------------
    # 表示の組み立て
    # ------------------------------------------------------------------

    def status_text() -> str:
        path = session.current_path
        if path is None:
            return "⚠️ 画像が 1 枚も見つかりません。--images のパスを確認してください。"

        annotation = session.current_annotation()
        done, total = session.project.progress()
        marks = []
        if annotation is None:
            marks.append("未着手")
        else:
            if annotation.reviewed:
                marks.append("✅ 確定済み")
            elif annotation.auto_generated:
                marks.append("🤖 一括処理済み（未確認）")
            elif annotation.reference_skipped and not annotation.instances:
                # スキップしただけの画像を「作業中」と出すと、
                # 手を付けたのかどうかが読み取れない。
                marks.append("⏭ 参照にしない")
            else:
                marks.append("作業中")
            marks.append(f"{len(annotation.instances)} 件")

        return (
            f"**[{session.index + 1}/{session.image_count}]** {path.name}　"
            f"— {' / '.join(marks)}　（確定済み {done}/{total} 枚）"
        )

    def display_image() -> np.ndarray | None:
        """確定マスクを焼き込んだ現在の画像。"""
        image = session.current_image()
        if image is None:
            return None
        return burn_confirmed(image, session.current_annotation(), session.project.classes)

    def instance_rows() -> list[list]:
        annotation = session.current_annotation()
        if annotation is None:
            return []
        return [
            [
                index,
                instance.class_name,
                instance.area(),
                round(instance.score, 3),
                SOURCE_LABELS.get(instance.source, instance.source),
            ]
            for index, instance in enumerate(annotation.instances)
        ]

    def instance_choices() -> list[str]:
        annotation = session.current_annotation()
        if annotation is None:
            return []
        return [
            f"{index}: {instance.class_name} ({instance.area()}px)"
            for index, instance in enumerate(annotation.instances)
        ]

    def reference_rows() -> list[list]:
        return [
            [
                ref.id,
                ref.class_name,
                "種" if ref.is_seed() else "採用",
                f"{ref.area_ratio * 100:.2f}%",
                # クリックを使わずに作った参照は測れないので "-"。
                # 0%（直す必要が無かった）と区別が付くようにしておく。
                "-"
                if ref.click_correction_rate is None
                else f"{ref.click_correction_rate * 100:.0f}%",
                Path(ref.source_image).name if ref.source_image else "-",
            ]
            for ref in session.bank.references
        ]

    def candidate_annotations() -> tuple:
        """gr.AnnotatedImage 用の (画像, [(mask, label), ...])。"""
        image = session.current_image()
        if image is None:
            return None
        return (
            image,
            [(candidate.mask, _candidate_label(index, candidate))
             for index, candidate in enumerate(session.candidates)],
        )

    def candidate_choices() -> list[str]:
        return [
            _candidate_label(index, candidate)
            for index, candidate in enumerate(session.candidates)
        ]

    def preselected_choices() -> list[str]:
        return [
            _candidate_label(index, candidate)
            for index, candidate in enumerate(session.candidates)
            if candidate.preselected
        ]

    def class_names() -> list[str]:
        return session.project.class_names()

    def reference_preview() -> np.ndarray | None:
        """参照づくり用の表示。選択中のマスクとクリック点を重ねる。"""
        image = session.current_image()
        if image is None:
            return None

        preview = image
        if session.draft_mask is not None:
            preview = overlay_edit_mask(preview, session.draft_mask)
        if session.draft_clicks:
            preview = draw_click_points(preview, session.draft_clicks)
        return preview

    def reference_status_text() -> str:
        """参照づくりの残り枚数と、一括処理に回せる枚数。"""
        remaining, total = session.reference_progress()
        pending = session.autorun_pending()
        text = (
            f"**参照候補 残り {remaining} / {total} 枚**　"
            f"（一括処理に回せる画像: {pending} 枚）\n\n"
            "難しい形状は「⏭ 参照にしない」で飛ばして構いません。"
            "飛ばした画像も一括処理の対象になり、あとでレビューから直せます。"
        )
        return text + _click_correction_note()

    def _click_correction_note() -> str:
        """クリック領域の平均修正率。クリック選択が効いているかの目安。

        **1 件ごとの値ではなく平均を出す。** 1 枚だけ手こずったのか、
        そもそもクリックで対象を指せていないのかは、続けて見ないと分からない。
        """
        rates = session.bank.click_correction_rates()
        if not rates:
            return ""

        mean = sum(rates) / len(rates)
        note = (
            f"\n\nクリック領域の修正率: **平均 {mean * 100:.0f}%**"
            f"（測れた参照 {len(rates)} 件）"
        )
        if mean >= CLICK_CORRECTION_WARN:
            note += (
                "　⚠️ クリックで取れる塊が対象と合っていません。"
                "毎回ブラシで大きく直しているなら、INSID3 が対象を"
                "1 つの塊として見えていないということです。"
            )
        return note

    def stats_markdown() -> str:
        stats = session.stats()
        lines = [
            f"- 画像: {stats['images_reviewed']} / {stats['images_total']} 枚 確定",
            f"- 参照候補（未着手）: {stats['images_reference_candidates']} 枚",
            f"- 一括処理に回せる: {stats['images_autorun_pending']} 枚",
            f"- レビュー待ち: {stats['images_pending_review']} 枚",
            f"- インスタンス合計: {stats['instances_total']} 件",
            "",
            "| クラス | 参照 | インスタンス |",
            "|---|---|---|",
        ]
        per_class = stats["instances_per_class"]
        per_ref = stats["references_per_class"]
        for name in class_names():
            lines.append(f"| {name} | {per_ref.get(name, 0)} | {per_class.get(name, 0)} |")
        if not class_names():
            lines.append("| （クラス未登録） | - | - |")
        return "\n".join(lines)

    # 画面の主要部品をまとめて更新する。ハンドラごとに戻り値の順番を
    # 覚えるのは事故のもとなので、必ずこの関数を通す。
    #
    # **選択肢を持つ部品は 1 つ残らずここに載せること。** 載せ忘れた
    # ドロップダウンは起動時の choices（新規プロジェクトでは空）のまま
    # 固まり、そのタブが永久に使えなくなる。
    def refresh(message: str = ""):
        names = class_names()
        instances = instance_choices()
        return (
            display_image(),
            status_text(),
            instance_rows(),
            gr.update(choices=instances, value=None),
            gr.update(choices=names),
            gr.update(choices=names),
            gr.update(choices=names),
            candidate_annotations(),
            gr.update(choices=candidate_choices(), value=preselected_choices()),
            message,
            stats_markdown(),
            reference_rows(),
            gr.update(choices=instances),
            gr.update(choices=names),
            gr.update(choices=names),
            reference_status_text(),
            reference_preview(),
        )

    REFRESH_OUTPUTS: list = []  # build 後に実体を入れる（下部で設定）

    # ------------------------------------------------------------------
    # 画面
    # ------------------------------------------------------------------

    # analytics_enabled=False: Gradio は既定で起動時に外部へ利用統計を送る。
    # 外観検査の画像は社外秘であることが多く、素性の分かる通信は減らしておく。
    with gr.Blocks(title="INSID3 ラベラー", fill_height=True, analytics_enabled=False) as app:
        gr.Markdown(
            "# INSID3 ラベラー\n"
            f"参照マスクからデータセットを作る。バックエンド: **{session.engine.name}**"
        )
        status = gr.Markdown(status_text())
        message_box = gr.Markdown("")

        with gr.Row():
            with gr.Column(scale=3):
                image_view = gr.Image(
                    value=display_image(),
                    label="現在の画像（確定マスクを重ねて表示）",
                    type="numpy",
                    interactive=False,
                    height=560,
                )
                with gr.Row():
                    previous_button = gr.Button("← 前の画像")
                    next_button = gr.Button("次の画像 →")
                    unreviewed_button = gr.Button("未確定へジャンプ")
                    reviewed_button = gr.Button("✅ 確定して次へ", variant="primary")

            with gr.Column(scale=2):
                with gr.Tabs():
                    # ----------------------------------------------------------
                    with gr.Tab("📌 参照づくり"):
                        gr.Markdown(
                            "INSID3 は **参照マスクが指示そのもの**です。"
                            "まず 1 枚、対象をブラシで塗って登録してください。\n\n"
                            "コツ: 対象の内側だけを塗る。背景を巻き込むと、"
                            "以降の推論がその背景ごと拾い続けます。"
                        )
                        reference_class = gr.Dropdown(
                            choices=class_names(),
                            label="クラス",
                            allow_custom_value=True,
                            info="無いクラス名を入力すると新規作成します",
                        )
                        reference_view = gr.Image(
                            value=reference_preview(),
                            label="クリックで領域を選ぶ",
                            type="numpy",
                            interactive=False,
                            height=380,
                        )
                        with gr.Row():
                            click_mode = gr.Radio(
                                choices=["追加", "削除"],
                                value="追加",
                                label="クリックの意味",
                                scale=2,
                            )
                            whole_cluster = gr.Checkbox(
                                value=False,
                                label="同じ見た目を全部選ぶ",
                                info="外すとクリック位置と繋がった塊だけ",
                                scale=2,
                            )
                        with gr.Row():
                            clear_draft_button = gr.Button("選択をやり直す")
                            register_button = gr.Button("参照として登録", variant="primary")

                        with gr.Accordion("ブラシで微修正する", open=False):
                            gr.Markdown(
                                "クリックで取れる領域は特徴の格子（16px 刻み）が最小単位なので、"
                                "細い傷は階段状になります。気になる場合だけここで直してください。\n\n"
                                "**塗ったら「塗った内容を反映」を押す**こと。押さないと選択に入りません。"
                            )
                            reference_editor = gr.ImageEditor(
                                label="対象をブラシで塗る",
                                type="numpy",
                                brush=gr.Brush(colors=["#00ff88"], color_mode="fixed"),
                                layers=False,
                                height=380,
                            )
                            with gr.Row():
                                load_current_button = gr.Button("いまの選択を読み込む")
                                apply_brush_button = gr.Button(
                                    "塗った内容を反映", variant="primary"
                                )
                        with gr.Row():
                            skip_reference_button = gr.Button("⏭ 参照にしない（難しい形状）")
                            next_candidate_button = gr.Button("次の参照候補へ")
                        reference_status = gr.Markdown(reference_status_text())
                        annotate_too = gr.Checkbox(
                            value=True,
                            label="描いたマスクをこの画像のアノテーションにも入れる",
                            info=(
                                "手描きは人間が作った正解なので、既定で入れます。"
                                "外すと参照バンクだけに入り、この画像はあとで一括処理の対象になります。"
                            ),
                        )
                        gr.Markdown("### 登録済みの参照")
                        reference_table = gr.Dataframe(
                            value=reference_rows(),
                            headers=REFERENCE_COLUMNS,
                            interactive=False,
                            wrap=True,
                        )
                        with gr.Row():
                            reference_id = gr.Textbox(
                                label="削除する参照の id", scale=3
                            )
                            delete_reference_button = gr.Button("削除", scale=1)

                    # ----------------------------------------------------------
                    with gr.Tab("🏷 ラベリング"):
                        predict_classes = gr.CheckboxGroup(
                            choices=class_names(),
                            label="推論するクラス",
                            info="クラスごとに 1 回推論します。CPU では 1 クラス数十秒。",
                        )
                        predict_button = gr.Button("🔍 推論する", variant="primary")
                        candidate_view = gr.AnnotatedImage(
                            label="候補", height=360
                        )
                        candidate_select = gr.CheckboxGroup(
                            choices=[], label="採用する候補"
                        )
                        with gr.Row():
                            accept_button = gr.Button("採用", variant="primary")
                            discard_button = gr.Button("候補を破棄")

                        gr.Markdown("### 確定済みインスタンス")
                        instance_table = gr.Dataframe(
                            value=instance_rows(),
                            headers=INSTANCE_COLUMNS,
                            interactive=False,
                        )
                        instance_select = gr.Dropdown(
                            choices=instance_choices(), label="操作するインスタンス"
                        )
                        with gr.Row():
                            delete_instance_button = gr.Button("削除")
                            promote_button = gr.Button(
                                "⭐ 参照に追加（賢くする）", variant="secondary"
                            )

                    # ----------------------------------------------------------
                    with gr.Tab("✏️ 形状編集"):
                        gr.Markdown(
                            "選んだインスタンスのマスクを塗り直します。"
                            "**保存すると元のマスクは置き換わります。**"
                        )
                        edit_select = gr.Dropdown(
                            choices=instance_choices(), label="編集するインスタンス"
                        )
                        edit_editor = gr.ImageEditor(
                            label="マスクを塗り直す",
                            type="numpy",
                            brush=gr.Brush(colors=["#00ff88"], color_mode="fixed"),
                            layers=False,
                            height=420,
                        )
                        with gr.Row():
                            edit_load_button = gr.Button("選んだマスクを読み込む")
                            edit_save_button = gr.Button("上書き保存", variant="primary")
                        gr.Markdown("---")
                        gr.Markdown(
                            "ゼロから描き足す場合は「現在の画像を読み込む」→ 塗る → 「新規追加」。"
                        )
                        with gr.Row():
                            edit_load_blank_button = gr.Button("現在の画像を読み込む")
                            manual_class = gr.Dropdown(
                                choices=class_names(), label="追加するクラス"
                            )
                        manual_save_button = gr.Button("いま塗った形を新規インスタンスとして追加")

                    # ----------------------------------------------------------
                    with gr.Tab("🤖 一括処理"):
                        gr.Markdown(
                            "未処理の画像に推論をかけ、しきい値以上を自動採用します。\n"
                            "結果は **未確認** のまま保存され、レビュータブに並びます。\n\n"
                            "**確定済み・一括処理済み・作業中（インスタンスがある）画像は対象外**です。"
                        )

                        gr.Markdown("### 対象フォルダ")
                        gr.Markdown(
                            "別のフォルダに切り替えても、クラスと参照バンクはそのまま使えます。"
                            "アノテーションはフルパスで管理しているのでフォルダ間で混ざりません。"
                        )
                        with gr.Row():
                            images_dir_box = gr.Textbox(
                                value=str(session.config.images_dir),
                                label="画像フォルダ（再帰的に走査）",
                                scale=4,
                            )
                            switch_dir_button = gr.Button("切り替え", scale=1)

                        gr.Markdown("### 実行")
                        auto_classes = gr.CheckboxGroup(
                            choices=class_names(), label="対象クラス"
                        )
                        auto_threshold = gr.Slider(
                            0.0, 1.0, value=DEFAULT_AUTO_THRESHOLD, step=0.05,
                            label="自動採用のしきい値",
                            info="参照マスクとの面積比の妥当さ。低いほど拾うが誤りも増える。",
                        )
                        auto_limit = gr.Number(
                            value=10, precision=0, label="最大処理枚数（0 で残り全部）",
                            info="CPU では 1 枚あたり数十秒かかります。まず少数で試すこと。",
                        )
                        auto_redo = gr.Checkbox(
                            value=False,
                            label="処理済みの画像もやり直す",
                            info=(
                                "⚠️ 既存のアノテーションを消して作り直します。"
                                "手描き・採用済みのマスクも消えます。"
                            ),
                        )
                        auto_button = gr.Button("一括処理を開始", variant="primary")
                        auto_log = gr.Markdown("")

                    # ----------------------------------------------------------
                    with gr.Tab("👀 レビュー"):
                        gr.Markdown(
                            "一括処理の結果を **怪しい順** に並べます。"
                            "検出 0 件の画像が最優先（見落としは気づきにくい）。"
                        )
                        review_refresh_button = gr.Button("一覧を更新")
                        review_table = gr.Dataframe(
                            headers=REVIEW_COLUMNS, interactive=False
                        )
                        review_index = gr.Number(
                            value=0, precision=0, label="開く画像の #"
                        )
                        review_open_button = gr.Button("その画像を開く", variant="primary")

                    # ----------------------------------------------------------
                    with gr.Tab("⚙️ 設定・出力"):
                        gr.Markdown("### クラス")
                        with gr.Row():
                            new_class_name = gr.Textbox(label="追加するクラス名", scale=3)
                            add_class_button = gr.Button("追加", scale=1)
                        with gr.Row():
                            manage_class = gr.Dropdown(
                                choices=class_names(), label="対象クラス", scale=2
                            )
                            rename_to = gr.Textbox(label="新しい名前", scale=2)
                        with gr.Row():
                            rename_button = gr.Button("改名")
                            remove_class_button = gr.Button("削除")

                        gr.Markdown("### 推論の設定")
                        shots_slider = gr.Slider(
                            1, MAX_SHOTS, value=session.config.shots, step=1,
                            label="参照の枚数 (shots)",
                            info="増やすと精度は上がるが、推論時間がほぼ比例して伸びる。",
                        )
                        split_checkbox = gr.Checkbox(
                            value=session.config.split_instances,
                            label="連結成分ごとにインスタンスへ分割する",
                            info="外すと 1 クラス 1 インスタンスにまとめます。",
                        )
                        min_area_number = gr.Number(
                            value=session.config.min_area, precision=0,
                            label="最小面積 (px)", info="これ未満の島は捨てます。",
                        )
                        apply_settings_button = gr.Button("設定を反映")

                        gr.Markdown("### 進捗")
                        stats_view = gr.Markdown(stats_markdown())

                        gr.Markdown("### エクスポート")
                        export_target = gr.Radio(
                            choices=["確定済みのみ", "すべて（未確認を含む）"],
                            value="確定済みのみ",
                            label="対象",
                            info="未確認を含めると、人の目が入っていないマスクが学習データに入ります。",
                        )
                        val_ratio = gr.Slider(
                            0.0, 0.5, value=0.2, step=0.05, label="val の割合 (YOLO)"
                        )
                        with gr.Row():
                            export_coco_button = gr.Button("COCO (polygon)")
                            export_coco_rle_button = gr.Button("COCO (RLE)")
                        with gr.Row():
                            export_yolo_seg_button = gr.Button("YOLO-seg")
                            export_yolo_det_button = gr.Button("YOLO-det")
                        export_png_button = gr.Button("クラス PNG マスク")
                        export_log = gr.Markdown("")

        REFRESH_OUTPUTS.extend(
            [
                image_view,
                status,
                instance_table,
                instance_select,
                predict_classes,
                auto_classes,
                manual_class,
                candidate_view,
                candidate_select,
                message_box,
                stats_view,
                reference_table,
                edit_select,
                manage_class,
                reference_class,
                reference_status,
                reference_view,
            ]
        )

        # refresh() の戻り値と outputs の長さがずれると、Gradio は例外を出さずに
        # 値を 1 つずつ隣の部品へ流し込む（画像の欄に文字列が入る等）。
        # 起動時に必ず気づけるようここで照合する。
        produced = len(refresh())
        if produced != len(REFRESH_OUTPUTS):
            raise RuntimeError(
                f"refresh() は {produced} 個返しますが、outputs は "
                f"{len(REFRESH_OUTPUTS)} 個です。両方を揃えてください。"
            )

        # --------------------------------------------------------------
        # ハンドラ
        # --------------------------------------------------------------

        def go_previous():
            session.previous_image()
            return refresh()

        def go_next():
            session.next_image()
            return refresh()

        def go_unreviewed():
            if not session.goto_unreviewed():
                return refresh("未確定の画像はありません。")
            return refresh()

        def confirm_and_next():
            session.mark_reviewed()
            moved = session.goto_unreviewed()
            note = "確定しました。" if moved else "確定しました（未確定の画像はもうありません）。"
            return refresh(note)

        def load_current_into_editor():
            """いまの選択（無ければ素の画像）をブラシ用エディタに読み込む。"""
            image = session.current_image()
            if image is None:
                return None
            layers = []
            if session.draft_mask is not None:
                layers.append(_mask_to_layer(session.draft_mask))
            return {"background": image, "layers": layers, "composite": image}

        def on_region_click(mode, whole, evt: gr.SelectData):
            """画像のクリック位置から領域を取り、選択に足す / から引く。"""
            if evt is None or evt.index is None:
                return refresh()
            x, y = evt.index[0], evt.index[1]

            note = session.click_draft(
                x, y, positive=(mode != "削除"), whole_cluster=bool(whole)
            )
            if note:
                return refresh(note)

            area = int(session.draft_mask.sum()) if session.draft_mask is not None else 0
            return refresh(f"選択中: {area} px（{len(session.draft_clicks)} クリック）")

        def clear_draft():
            session.clear_draft()
            return refresh("選択をやり直しました。")

        def apply_brush(editor_value):
            """ブラシで塗った内容を選択として取り込む。"""
            mask = _mask_from_editor(editor_value)
            if mask is None:
                return refresh("先に「いまの選択を読み込む」を押してください。")

            image = session.current_image()
            if image is not None and mask.shape != image.shape[:2]:
                mask = _resize_mask(mask, image.shape[:2])

            session.set_draft_mask(mask)
            if session.draft_mask is None:
                return refresh("塗られていないので、選択は空のままです。")

            message = f"ブラシの内容を反映しました（{int(mask.sum())} px）。"
            rate = session.draft_correction_rate()
            if rate is not None:
                message += f" クリックで取れた領域から {rate * 100:.0f}% 直しました。"
            return refresh(message)

        def register_reference(class_name, annotate):
            if not class_name or not str(class_name).strip():
                return refresh("クラス名を入力してください。")

            image = session.current_image()
            mask = session.draft_mask
            if image is None:
                return refresh("対象の画像がありません。")
            if mask is None:
                return refresh(
                    "領域が選ばれていません。画像の対象をクリックしてください。"
                )

            try:
                message = session.register_reference(
                    str(class_name), image, mask, also_annotate=bool(annotate)
                )
            except ValueError as exc:
                return refresh(f"登録できません: {exc}")

            # 登録できたら次の候補へ送る。1 枚ごとに手で移動させると、
            # 参照づくりのテンポが落ちて「あと 1 枚」が続かない。
            if session.goto_reference_candidate():
                return refresh(message + " 次の参照候補へ移動しました。")
            return refresh(message + " 参照候補は残っていません。")

        def skip_reference():
            if not session.skip_for_reference():
                return refresh("対象の画像がありません。")
            if session.goto_reference_candidate():
                return refresh("この画像は参照にしません。次の候補へ移動しました。")
            return refresh(
                "この画像は参照にしません。参照候補は残っていないので、"
                "「🤖 一括処理」タブで残りをまとめて処理してください。"
            )

        def goto_next_candidate():
            if session.goto_reference_candidate():
                return refresh()
            return refresh(
                "参照候補は残っていません。「🤖 一括処理」タブで残りをまとめて処理してください。"
            )

        def delete_reference(ref_id):
            if not ref_id:
                return refresh("削除する参照の id を入力してください。")
            if session.bank.remove(str(ref_id).strip()):
                return refresh("参照を削除しました。")
            return refresh("その id の参照はありません。")

        def run_predict(selected_classes):
            if not selected_classes:
                return refresh("推論するクラスを選んでください。")

            missing = [n for n in selected_classes if session.bank.count(n) == 0]
            if missing:
                return refresh(
                    f"参照が未登録のクラスがあります: {', '.join(missing)}"
                    "（「参照づくり」タブで登録してください）"
                )

            try:
                candidates = session.predict(selected_classes)
            except Exception as exc:
                logger.exception("推論に失敗")
                return refresh(f"❌ 推論に失敗しました。\n\n```\n{_short_error(exc)}\n```")

            if not candidates:
                return refresh("候補が見つかりませんでした。参照を増やすか、最小面積を下げてください。")
            return refresh(f"{len(candidates)} 件の候補が出ました。")

        def accept_selected(selected_labels):
            if not selected_labels:
                return refresh("採用する候補を選んでください。")
            indices = [_index_from_label(label) for label in selected_labels]
            accepted = session.accept_candidates(i for i in indices if i is not None)
            return refresh(f"{accepted} 件を採用しました。")

        def discard_candidates():
            session.candidates = []
            return refresh("候補を破棄しました。")

        def delete_selected_instance(label):
            index = _index_from_label(label)
            if index is None:
                return refresh("インスタンスを選んでください。")
            session.delete_instance(index)
            return refresh("削除しました。")

        def promote_selected_instance(label):
            index = _index_from_label(label)
            if index is None:
                return refresh("インスタンスを選んでください。")
            return refresh(session.promote_instance_to_reference(index))

        def load_instance_into_editor(label):
            index = _index_from_label(label)
            image = session.current_image()
            annotation = session.current_annotation()
            if index is None or image is None or annotation is None:
                return None
            if not 0 <= index < len(annotation.instances):
                return None

            mask = annotation.instances[index].mask()
            return {
                "background": image,
                "layers": [_mask_to_layer(mask)],
                "composite": image,
            }

        def save_edited_instance(label, editor_value):
            index = _index_from_label(label)
            if index is None:
                return refresh("編集するインスタンスを選んでください。")

            mask = _mask_from_editor(editor_value)
            if mask is None:
                return refresh("編集内容がありません。")

            image = session.current_image()
            if image is not None and mask.shape != image.shape[:2]:
                mask = _resize_mask(mask, image.shape[:2])

            if session.replace_instance_mask(index, mask):
                return refresh("マスクを更新しました。")
            return refresh("更新できませんでした。")

        def save_manual_instance(class_name, editor_value):
            if not class_name:
                return refresh("クラスを選んでください。")
            mask = _mask_from_editor(editor_value)
            if mask is None or not mask.any():
                return refresh("塗られていません。")

            image = session.current_image()
            if image is not None and mask.shape != image.shape[:2]:
                mask = _resize_mask(mask, image.shape[:2])

            if session.add_manual_instance(class_name, mask):
                return refresh("手描きインスタンスを追加しました。")
            return refresh("追加できませんでした。")

        def switch_images_dir(directory):
            try:
                count = session.switch_images_dir(directory or "")
            except ValueError as exc:
                return refresh(f"❌ {exc}")
            if count == 0:
                return refresh(
                    f"⚠️ {session.config.images_dir} に対応形式の画像が見つかりませんでした。"
                )
            return refresh(
                f"✅ 対象フォルダを切り替えました: {session.config.images_dir}（{count} 枚）"
            )

        def run_autorun(selected_classes, threshold, limit, redo, progress=gr.Progress()):
            if not selected_classes:
                return (*refresh("対象クラスを選んでください。"), "対象クラスを選んでください。")

            # 0 や空欄は「残り全部」。制限のつもりで 0 を入れて 0 枚処理されるより、
            # 全部走るほうが意図に近い（止めたければブラウザを閉じればよい）。
            limit_value = int(limit) if limit else None

            def report(position: int, total: int, name: str) -> None:
                progress((position, total), desc=f"{name} ({position}/{total})")

            result = session.autorun(
                list(selected_classes),
                threshold=float(threshold),
                limit=limit_value,
                redo=bool(redo),
                progress=report,
            )

            lines = [
                f"- 処理: {result.processed} 枚",
                f"- 自動採用: {result.accepted} 件",
                f"- 未処理の残り: {session.autorun_pending()} 枚",
            ]
            if result.skipped_no_reference:
                lines.append(
                    f"- ⚠️ 参照が無くスキップしたクラス: {', '.join(result.skipped_no_reference)}"
                )
            if result.failed:
                lines.append(f"- ❌ 失敗 {len(result.failed)} 枚:")
                lines.extend(f"  - {item}" for item in result.failed[:10])
            lines.append("")
            lines.append("結果は未確認です。「👀 レビュー」タブで怪しい順に確認してください。")
            log = "\n".join(lines)

            # 左の画像・進捗もまとめて更新する。処理が終わったのに画面が
            # 古いままだと、効いたのかどうかが分からない。
            return (*refresh(f"一括処理が終わりました（{result.processed} 枚）。"), log)

        def refresh_review():
            return [
                [
                    index,
                    Path(annotation.image_path).name,
                    len(annotation.instances),
                    ("-" if annotation.auto_min_score is None
                     else round(annotation.auto_min_score, 3)),
                ]
                for index, annotation in session.review_queue()
            ]

        def open_review_image(index):
            session.goto(int(index or 0))
            return refresh()

        def add_class(name):
            if not name or not name.strip():
                return refresh("クラス名を入力してください。")
            session.project.add_class(name.strip())
            return refresh(f"クラス {name.strip()} を追加しました。")

        def rename_class(old, new):
            if not old or not new:
                return refresh("対象クラスと新しい名前を入力してください。")
            try:
                # session 側を通す。project.rename_class を直接呼ぶと
                # 参照バンクと保持中の候補が旧名のまま取り残される。
                updated, renamed = session.rename_class(old, new.strip())
            except ValueError as exc:
                return refresh(f"改名できません: {exc}")
            return refresh(
                f"{old} → {new} に改名しました"
                f"（インスタンス {updated} 件 / 参照 {renamed} 件を更新）。"
            )

        def remove_class(name):
            if not name:
                return refresh("削除するクラスを選んでください。")
            try:
                affected = session.project.remove_class(name)
            except ValueError as exc:
                return refresh(f"削除できません: {exc}")
            return refresh(
                f"クラス {name} を削除しました。"
                f"（該当インスタンス {affected} 件は残りますが、エクスポートされません）"
            )

        def apply_settings(shots, split, min_area):
            session.config.shots = int(shots)
            session.config.split_instances = bool(split)
            session.config.min_area = max(1, int(min_area or 1))
            return refresh(
                f"設定を反映しました（shots={session.config.shots}, "
                f"分割={'する' if session.config.split_instances else 'しない'}, "
                f"最小面積={session.config.min_area}px）。"
            )

        # --- エクスポート ---

        def _target_annotations(target: str):
            """エクスポート対象のアノテーションを選ぶ。

            **インスタンス 0 件でも、人が確定した画像は残す。** 外観検査では
            「欠陥なしと人が確認した画像」が重要な負例になる。落とすと
            データセットが不良品だらけになり、モデルが過検出に倒れる。

            確認されていない 0 件（一括処理で何も出なかっただけ）は、
            本当に無いのか見落としなのか分からないので落とす。
            """
            annotations = session.project.all_annotations()
            if target == "確定済みのみ":
                annotations = [a for a in annotations if a.reviewed]
            return [a for a in annotations if a.instances or a.reviewed]

        def _negative_note(annotations) -> str:
            negatives = sum(1 for a in annotations if not a.instances)
            if not negatives:
                return ""
            return f"- 欠陥なしとして確定した画像 {negatives} 枚を負例として含みました。"

        def _export_guard(annotations) -> str | None:
            if not annotations:
                return "書き出せるアノテーションがありません。"
            if not class_names():
                return "クラスが登録されていません。"
            return None

        def export_coco_handler(target, segmentation_format):
            annotations = _target_annotations(target)
            problem = _export_guard(annotations)
            if problem:
                return problem

            dropped: list[str] = []
            path = session.config.exports_dir / f"coco_{segmentation_format}.json"
            export_coco(
                annotations, class_names(), path,
                segmentation_format=segmentation_format, dropped=dropped,
                image_root=session.config.images_dir,
            )
            lines = [f"✅ {path}", f"- 画像 {len(annotations)} 枚"]
            if note := _negative_note(annotations):
                lines.append(note)
            if dropped:
                lines.append(
                    f"- ⚠️ ポリゴン化できず落ちたインスタンス {len(dropped)} 件:"
                )
                lines.extend(f"  - {item}" for item in dropped[:10])
            return "\n".join(lines)

        def export_yolo_handler(target, ratio, task):
            annotations = _target_annotations(target)
            problem = _export_guard(annotations)
            if problem:
                return problem

            missing: list[str] = []
            dropped: list[str] = []
            output = session.config.exports_dir / f"yolo_{task}"
            exporter = export_yolo_seg if task == "seg" else export_yolo_det
            split = exporter(
                annotations, class_names(), output,
                val_ratio=float(ratio), missing_images=missing, dropped=dropped,
            )
            lines = [
                f"✅ {output}",
                f"- train {len(split.train)} 枚 / val {len(split.val)} 枚",
            ]
            if note := _negative_note(annotations):
                lines.append(note)
            if not split.val and float(ratio) > 0:
                lines.append("- ⚠️ val が 0 枚です。data.yaml の val は train を指しています。")
            if missing:
                lines.append(f"- ⚠️ 元画像が見つからず未コピー: {len(missing)} 枚")
            if dropped:
                lines.append(f"- ⚠️ 書き出せなかったインスタンス: {len(dropped)} 件")
            return "\n".join(lines)

        def export_png_handler(target):
            annotations = _target_annotations(target)
            problem = _export_guard(annotations)
            if problem:
                return problem
            output = session.config.exports_dir / "masks_png"
            written = export_png_masks(annotations, class_names(), output)
            return f"✅ {output}\n- {len(written)} 枚を書き出しました。"

        # --------------------------------------------------------------
        # 配線
        # --------------------------------------------------------------

        previous_button.click(go_previous, outputs=REFRESH_OUTPUTS)
        next_button.click(go_next, outputs=REFRESH_OUTPUTS)
        unreviewed_button.click(go_unreviewed, outputs=REFRESH_OUTPUTS)
        reviewed_button.click(confirm_and_next, outputs=REFRESH_OUTPUTS)

        reference_view.select(
            on_region_click, inputs=[click_mode, whole_cluster], outputs=REFRESH_OUTPUTS
        )
        clear_draft_button.click(clear_draft, outputs=REFRESH_OUTPUTS)
        load_current_button.click(load_current_into_editor, outputs=reference_editor)
        apply_brush_button.click(
            apply_brush, inputs=reference_editor, outputs=REFRESH_OUTPUTS
        )
        register_button.click(
            register_reference,
            inputs=[reference_class, annotate_too],
            outputs=REFRESH_OUTPUTS,
        )
        skip_reference_button.click(skip_reference, outputs=REFRESH_OUTPUTS)
        next_candidate_button.click(goto_next_candidate, outputs=REFRESH_OUTPUTS)
        delete_reference_button.click(
            delete_reference, inputs=reference_id, outputs=REFRESH_OUTPUTS
        )

        predict_button.click(run_predict, inputs=predict_classes, outputs=REFRESH_OUTPUTS)
        accept_button.click(accept_selected, inputs=candidate_select, outputs=REFRESH_OUTPUTS)
        discard_button.click(discard_candidates, outputs=REFRESH_OUTPUTS)
        delete_instance_button.click(
            delete_selected_instance, inputs=instance_select, outputs=REFRESH_OUTPUTS
        )
        promote_button.click(
            promote_selected_instance, inputs=instance_select, outputs=REFRESH_OUTPUTS
        )

        edit_load_button.click(load_instance_into_editor, inputs=edit_select, outputs=edit_editor)
        edit_load_blank_button.click(load_current_into_editor, outputs=edit_editor)
        edit_save_button.click(
            save_edited_instance, inputs=[edit_select, edit_editor], outputs=REFRESH_OUTPUTS
        )
        manual_save_button.click(
            save_manual_instance, inputs=[manual_class, edit_editor], outputs=REFRESH_OUTPUTS
        )

        switch_dir_button.click(
            switch_images_dir, inputs=images_dir_box, outputs=REFRESH_OUTPUTS
        )
        auto_button.click(
            run_autorun,
            inputs=[auto_classes, auto_threshold, auto_limit, auto_redo],
            outputs=[*REFRESH_OUTPUTS, auto_log],
        )

        review_refresh_button.click(refresh_review, outputs=review_table)
        review_open_button.click(open_review_image, inputs=review_index, outputs=REFRESH_OUTPUTS)

        add_class_button.click(add_class, inputs=new_class_name, outputs=REFRESH_OUTPUTS)
        rename_button.click(
            rename_class, inputs=[manage_class, rename_to], outputs=REFRESH_OUTPUTS
        )
        remove_class_button.click(remove_class, inputs=manage_class, outputs=REFRESH_OUTPUTS)
        apply_settings_button.click(
            apply_settings,
            inputs=[shots_slider, split_checkbox, min_area_number],
            outputs=REFRESH_OUTPUTS,
        )

        export_coco_button.click(
            lambda target: export_coco_handler(target, "polygon"),
            inputs=export_target, outputs=export_log,
        )
        export_coco_rle_button.click(
            lambda target: export_coco_handler(target, "rle"),
            inputs=export_target, outputs=export_log,
        )
        export_yolo_seg_button.click(
            lambda target, ratio: export_yolo_handler(target, ratio, "seg"),
            inputs=[export_target, val_ratio], outputs=export_log,
        )
        export_yolo_det_button.click(
            lambda target, ratio: export_yolo_handler(target, ratio, "det"),
            inputs=[export_target, val_ratio], outputs=export_log,
        )
        export_png_button.click(
            export_png_handler, inputs=export_target, outputs=export_log
        )

        # クラス選択系は同じ選択肢を共有するので、起動直後にも揃えておく。
        app.load(lambda: refresh(), outputs=REFRESH_OUTPUTS)

    return app


# ----------------------------------------------------------------------
# 小さなヘルパ
# ----------------------------------------------------------------------


def _candidate_label(index: int, candidate) -> str:
    return (
        f"{index}: {candidate.class_name} "
        f"(スコア {candidate.score:.2f} / {candidate.area()}px)"
    )


def _index_from_label(label: str | None) -> int | None:
    """"3: 傷 (…)" のようなラベルから先頭の添字を取り出す。"""
    if not label:
        return None
    head = str(label).split(":", 1)[0].strip()
    return int(head) if head.isdigit() else None


def _mask_from_editor(value) -> np.ndarray | None:
    """ImageEditor の値から、塗った領域の bool マスクを取り出す。

    **合成画像との差分ではなくレイヤのアルファを見る。** 差分方式は
    元画像とブラシ色がたまたま近いと塗り残しに見えるうえ、
    JPEG の再圧縮ノイズを拾って全面が前景になることがある。
    """
    if not isinstance(value, dict):
        return None

    layers = value.get("layers") or []
    background = value.get("background")
    if background is None:
        return None

    shape = np.asarray(background).shape[:2]
    mask = np.zeros(shape, dtype=bool)

    for layer in layers:
        array = np.asarray(layer)
        if array.ndim != 3 or array.shape[2] < 4:
            continue
        if array.shape[:2] != shape:
            array = np.asarray(
                Image.fromarray(array).resize((shape[1], shape[0]), Image.NEAREST)
            )
        mask |= array[:, :, 3] > 0

    if not mask.any():
        # レイヤが空でも合成画像に描き込まれている場合の保険。
        # Gradio のバージョンによってストロークがレイヤに載らない可能性が
        # あり、ここが唯一の取得経路だと「塗ったのに登録されない」になる。
        #
        # 汎用の差分ではなく **ブラシ色に完全一致する画素だけ** を拾う。
        # ブラシは color_mode="fixed" の 1 色なので、差分方式のように
        # JPEG の再圧縮ノイズを前景と誤認することがない。
        mask = _brush_colored_pixels(value.get("composite"), background, shape)

    return mask


# クリック領域の平均修正率がこれを超えたら警告を出す。半分以上を人が
# 描き直しているなら、クリック選択は補助として機能していない。
CLICK_CORRECTION_WARN = 0.5

# 参照づくり・形状編集のブラシ色（UI 側の gr.Brush と一致させること）。
BRUSH_RGB = (0, 255, 136)


def _brush_colored_pixels(composite, background, shape) -> np.ndarray:
    """合成画像のうち、ブラシ色ちょうどで塗られた画素を返す。"""
    empty = np.zeros(shape, dtype=bool)
    if composite is None:
        return empty

    array = np.asarray(composite)
    if array.ndim != 3 or array.shape[:2] != shape:
        return empty

    painted = np.all(array[:, :, :3] == np.array(BRUSH_RGB, dtype=array.dtype), axis=2)

    # 元画像にもともとその色がある場合は誤検出になるので、
    # 背景と変わっていない画素は除く。
    unchanged = np.all(
        array[:, :, :3] == np.asarray(background)[:, :, :3], axis=2
    )
    return painted & ~unchanged


def _mask_to_layer(mask: np.ndarray) -> np.ndarray:
    """bool マスクを ImageEditor のレイヤ（RGBA）に変換する。"""
    height, width = mask.shape
    layer = np.zeros((height, width, 4), dtype=np.uint8)
    layer[mask] = (0, 255, 136, 255)
    return layer


def _resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (width, height), Image.NEAREST
    )
    return np.array(resized) > 127


def _short_error(exc: Exception) -> str:
    """UI に出す用に例外を短く整える。"""
    text = str(exc).strip() or exc.__class__.__name__
    if len(text) > 1200:
        text = text[:1200] + " …"
    logger.debug("詳細:\n%s", traceback.format_exc())
    return text


__all__ = ["build_app"]
