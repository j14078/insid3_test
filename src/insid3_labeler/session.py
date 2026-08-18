"""ラベリングの状態と操作をまとめたセッション。

UI（Gradio）からロジックを切り離すための層。ここには Gradio の型が
一切出てこないので、テストから直接叩ける。
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .config import AppConfig
from .engines import build_engine
from .instances import plausibility_score, split_mask
from .refs import ACCEPTED, SEED, ReferenceBank
from .regions import RegionPicker
from .store.annotations import (
    SOURCE_AUTO,
    SOURCE_EDITED,
    SOURCE_INSID3,
    SOURCE_MANUAL,
    ImageAnnotation,
    Instance,
    instance_from_mask,
    is_auto_derived,
    is_human_added,
)
from .store import rle as rle_codec
from .store.project import Project

logger = logging.getLogger(__name__)

# メモリに保持する復号済み画像の枚数。
IMAGE_CACHE_SIZE = 4

# 一括処理で自動採用する既定のしきい値（plausibility_score）。
DEFAULT_AUTO_THRESHOLD = 0.5


@dataclass(slots=True)
class Candidate:
    """推論が出した採用前のマスク。"""

    class_name: str
    mask: np.ndarray
    score: float

    # 既定でチェックを入れておくか。スコアが高いものは事前に選択しておき、
    # 人は「外す」だけで済むようにする。
    preselected: bool = False

    def area(self) -> int:
        return int(self.mask.sum())


@dataclass(slots=True)
class AutoRunResult:
    """一括処理の結果サマリ。"""

    processed: int = 0
    accepted: int = 0
    skipped_no_reference: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


class LabelSession:
    """1 ユーザー分のラベリング状態。

    **単一ユーザー専用。** 現在の画像と候補をセッションが 1 組しか持たないため、
    複数タブから同時に操作すると互いの作業対象を上書きする。
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.project = Project(config)
        self.bank = ReferenceBank(config)
        self.engine = build_engine(config)

        self.picker = RegionPicker(self.engine, config)

        self.index: int = 0
        self.candidates: list[Candidate] = []

        # 参照づくりで組み立て中のマスクと、その元になったクリック。
        # 確定させるまでどこにも保存しない。
        self.draft_mask: np.ndarray | None = None
        self.draft_clicks: list[tuple[int, int, int]] = []

        # クリックだけで組み立てた場合のマスク（ブラシ修正を含まない）。
        # draft_mask との差が「人がどれだけ直したか」になる。
        self.draft_baseline: np.ndarray | None = None

        self._image_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    # ------------------------------------------------------------------
    # 画像
    # ------------------------------------------------------------------

    @property
    def image_count(self) -> int:
        return len(self.project.images)

    @property
    def current_path(self) -> Path | None:
        if not self.project.images:
            return None
        self.index = max(0, min(self.index, len(self.project.images) - 1))
        return self.project.images[self.index]

    def load_image(self, path: Path) -> np.ndarray:
        """RGB uint8 配列として読む（直近数枚をキャッシュ）。"""
        key = str(path)
        cached = self._image_cache.get(key)
        if cached is not None:
            self._image_cache.move_to_end(key)
            return cached

        array = np.array(Image.open(path).convert("RGB"))
        self._image_cache[key] = array
        while len(self._image_cache) > IMAGE_CACHE_SIZE:
            self._image_cache.popitem(last=False)
        return array

    def current_image(self) -> np.ndarray | None:
        path = self.current_path
        return None if path is None else self.load_image(path)

    def goto(self, index: int) -> None:
        """画像を切り替える。候補は持ち越さない。"""
        if not self.project.images:
            return
        self.index = max(0, min(index, len(self.project.images) - 1))
        # 前の画像の候補や描きかけが残ったまま「採用」「登録」を押せると、
        # 別画像のマスクが混入する。切り替え時に必ず捨てる。
        self.candidates = []
        self.clear_draft()

    def next_image(self) -> None:
        self.goto(self.index + 1)

    def previous_image(self) -> None:
        self.goto(self.index - 1)

    def goto_unreviewed(self) -> bool:
        """次の未確定画像へ移動する。見つからなければ False。

        末尾から先頭へ回り込むが、**回り込んだ結果いまの画像に戻った場合は
        False を返す。** True を返しておいて画面が動かないと、
        「ボタンが効いていない」のか「もう無い」のか区別が付かない。
        """
        found = self.project.next_unreviewed(self.index + 1)
        if found is None:
            found = self.project.next_unreviewed(0)
        if found is None or found == self.index:
            return False
        self.goto(found)
        return True

    # ------------------------------------------------------------------
    # 画像フォルダの切り替え
    # ------------------------------------------------------------------

    def switch_images_dir(self, directory: Path) -> int:
        """対象の画像フォルダを差し替えて再走査し、見つかった枚数を返す。

        **プロジェクト（クラス定義・参照バンク・既存アノテーション）はそのまま。**
        アノテーションはフルパスのハッシュで管理しているのでフォルダを跨いでも
        混ざらず、参照バンクは project 側にあるので「一度教えた指示」を
        別フォルダにそのまま適用できる。

        Raises:
            ValueError: ディレクトリが存在しない場合。
        """
        directory = Path(directory).expanduser()
        if not directory.is_dir():
            raise ValueError(f"フォルダがありません: {directory}")

        self.config.images_dir = directory.resolve()
        count = self.project.rescan_images()
        self.project.save()

        # 前のフォルダの状態を持ち越さない。とくに候補は別画像のマスクなので
        # 残すと「採用」で他フォルダのマスクが混入する。
        self.index = 0
        self.candidates = []
        self.clear_draft()
        self._image_cache.clear()
        self.picker.clear_cache()

        logger.info("画像フォルダを切り替えました: %s（%d 枚）", self.config.images_dir, count)
        return count

    # ------------------------------------------------------------------
    # クラス
    # ------------------------------------------------------------------

    def rename_class(self, old_name: str, new_name: str) -> tuple[int, int]:
        """クラス名を変更し、**参照バンクと保持中の候補も追従させる**。

        `Project.rename_class` はアノテーションしか書き換えない。参照バンクは
        `Project` からは見えないところにあるので、それだけで済ませると
        改名した瞬間にそのクラスの参照が旧名の下に取り残され、
        `bank.count(新名) == 0` になって推論に使えなくなる。旧名はもう
        クラス一覧に無いので UI からは触れず、**このツールの「学習」が
        まるごと迷子になる。** だから改名は必ずここを通す。

        Returns:
            (更新したインスタンス数, 付け替えた参照の件数)

        Raises:
            ValueError: 存在しないクラス名、または新しい名前が空・重複の場合。
        """
        new_name = new_name.strip()
        # 検証（存在確認・重複確認）は Project 側が行う。弾かれた場合は
        # 参照バンクにも候補にも触れないまま例外が抜ける。
        updated = self.project.rename_class(old_name, new_name)
        renamed = self.bank.rename_class(old_name, new_name)

        # 推論済みで採用前の候補も旧名を抱えている。放っておくと採用した瞬間に
        # クラス一覧に無い名前のインスタンスができ、エクスポートで黙って落ちる
        # （画面は「採用 1 件」と出るのに書き出しには入らない）。
        for candidate in self.candidates:
            if candidate.class_name == old_name:
                candidate.class_name = new_name

        return updated, renamed

    # ------------------------------------------------------------------
    # アノテーション
    # ------------------------------------------------------------------

    def annotation_for(self, path: Path, create: bool = False) -> ImageAnnotation | None:
        annotation = self.project.load_annotation(path)
        if annotation is not None or not create:
            return annotation

        image = self.load_image(path)
        annotation = ImageAnnotation(
            image_path=str(path),
            width=int(image.shape[1]),
            height=int(image.shape[0]),
        )
        return annotation

    def current_annotation(self, create: bool = False) -> ImageAnnotation | None:
        path = self.current_path
        return None if path is None else self.annotation_for(path, create=create)

    # ------------------------------------------------------------------
    # 参照づくり: クリックによる領域選択
    # ------------------------------------------------------------------

    def clear_draft(self) -> None:
        """描きかけの参照マスクとクリック履歴を捨てる。"""
        self.draft_mask = None
        self.draft_clicks = []
        self.draft_baseline = None

    def set_draft_mask(self, mask: np.ndarray | None) -> None:
        """ブラシで直した結果を描きかけマスクとして取り込む。

        **ベースラインには触らない。** ベースラインはクリックだけで作った形で、
        ここで入ってくるのは人がそれを直した結果。両者の差が修正率になるので、
        取り込むたびにベースラインを更新すると差が常に 0 になる。
        """
        if mask is None:
            self.draft_mask = None
            self.draft_baseline = None
            return
        mask = np.asarray(mask, dtype=bool)
        self.draft_mask = mask if mask.any() else None

    def click_draft(
        self,
        x: int,
        y: int,
        positive: bool = True,
        whole_cluster: bool = False,
    ) -> str:
        """クリック位置の領域を、描きかけマスクに足す / から引く。

        Returns:
            ユーザーに見せるメッセージ。空文字なら特に言うことなし。
        """
        path = self.current_path
        image = self.current_image()
        if path is None or image is None:
            return "対象の画像がありません。"

        if not self.picker.supported():
            return (
                f"{self.engine.name} はクリックによる領域選択に対応していません。"
                "ブラシで塗ってください。"
            )

        try:
            region = self.picker.region_at(
                str(path), image, int(x), int(y), whole_cluster=whole_cluster
            )
        except Exception as exc:
            logger.exception("領域選択に失敗")
            return f"領域を取れませんでした: {exc}"

        if not region.any():
            return "その位置からは領域を取れませんでした。"

        if self.draft_mask is None:
            self.draft_mask = np.zeros(image.shape[:2], dtype=bool)
        if self.draft_baseline is None or self.draft_baseline.shape != region.shape:
            self.draft_baseline = np.zeros(image.shape[:2], dtype=bool)

        if positive:
            self.draft_mask |= region
            self.draft_baseline |= region
        else:
            self.draft_mask &= ~region
            self.draft_baseline &= ~region

        self.draft_clicks.append((int(x), int(y), 1 if positive else 0))

        if not self.draft_mask.any():
            # 選択が消えたらやり直し。ベースラインだけ残すと、
            # 次に塗った内容が「全部が修正」に見える。
            self.clear_draft()
            return "選択が空になりました。"

        # 塊が画像全面に広がるのは、クラスタリングが対象と背景を
        # 分けられていないとき。黙って全面を選ぶと理由が分からないので伝える。
        if float(region.mean()) > 0.9:
            return (
                "画像のほぼ全体が 1 つの塊になっています。"
                "対象と背景の特徴が分かれていません。"
                "tau を下げるか、ブラシで塗ってください。"
            )
        return ""

    def draft_correction_rate(self) -> float | None:
        """クリックで取れた領域を、人がブラシでどれだけ直したか（0〜1）。

        クリック選択が実用に足るかを測る指標。**高い値が続くなら、
        INSID3 が対象を 1 つの塊として見えていない**ので、tau や解像度を
        変えるか、そのクラスはクリックでは指せないと判断することになる。

        分母は **クリックで取れた面積**。レビューの修正率
        （`_measure_correction`）と同じ考え方で、直した後の面積を分母にすると
        「消すほど率が上がる」という過大評価になる。

        Returns:
            0〜1 の修正率。クリックを使っていない場合（ブラシだけで描いた、
            外部の画像を持ち込んだ）は **None**。0.0 と None は意味が違う
            ―― 前者は「直す必要が無かった」、後者は「測れない」。
        """
        baseline = self.draft_baseline
        if baseline is None or not baseline.any():
            return None

        current = self.draft_mask
        if current is None:
            current = np.zeros_like(baseline)
        if current.shape != baseline.shape:
            return None

        changed = int(np.logical_xor(baseline, current).sum())
        return float(min(1.0, changed / int(baseline.sum())))

    # ------------------------------------------------------------------
    # 参照づくり
    # ------------------------------------------------------------------

    def register_reference(
        self,
        class_name: str,
        image: np.ndarray,
        mask: np.ndarray,
        also_annotate: bool = True,
    ) -> str:
        """手描きマスクを参照として登録する。

        Args:
            also_annotate: True なら **その画像の確定インスタンスとしても保存する**。
                手で描いたマスクは人間が作った正解なので、参照バンクに入れるだけで
                データセットから漏れるのは純粋な損失。合わせて画像を確定済みにし、
                一括処理が後からこの画像を上書きしないようにする。

        Returns:
            ユーザーに見せるメッセージ。

        Raises:
            ValueError: クラス名が空、またはマスクが不正な場合。
        """
        class_name = class_name.strip()
        if not class_name:
            raise ValueError("クラス名が空です")

        self.project.add_class(class_name)

        # 修正率は「いま画面で組み立てている選択」に対してだけ意味がある。
        # 別に用意したマスクを渡された場合は測らない（None のまま）。
        rate = None
        if self.draft_mask is not None and np.array_equal(mask, self.draft_mask):
            rate = self.draft_correction_rate()

        ref = self.bank.add(
            class_name,
            image,
            mask,
            source_image=str(self.current_path or ""),
            kind=SEED,
            click_correction_rate=rate,
        )

        count = self.bank.count(class_name)
        message = f"✅ {class_name} の参照を登録しました（計 {count} 件 / id={ref.id}）。"

        if not also_annotate:
            return message

        # 描いた画像がいま表示中の画像と同じでなければ、アノテーションは付けない。
        # 別画像（アップロードした手本など）のマスクを現在の画像に貼ると、
        # 存在しない場所に欠陥があることになる。
        current = self.current_image()
        if current is None or current.shape[:2] != mask.shape:
            return message + "（表示中の画像と大きさが違うため、アノテーションには追加していません）"

        annotation = self.current_annotation(create=True)
        assert annotation is not None
        annotation.instances.append(
            instance_from_mask(class_name, mask, score=1.0, source=SOURCE_MANUAL)
        )
        annotation.reference_skipped = False

        # 一括処理が置いた未確認のマスクが同じ画像に残っているなら、確定は立てない。
        # 「確定済み = 人がその画像の中身を全部見た」という区別が崩れると、
        # 誰も目を通していない auto マスクが人間確認済みとしてデータセットに入る。
        # auto_generated の画像はもともと一括処理の対象外なので、確定を立てなくても
        # あとから上書きされる心配は無い（レビュータブで確認してから確定させる）。
        unseen_auto = not annotation.reviewed and any(
            is_auto_derived(inst.source) for inst in annotation.instances
        )
        if not unseen_auto:
            annotation.reviewed = True

        self.project.save_annotation(annotation)

        # 登録できたら選択は用済み。残すと次の画像で「前の選択が乗っている」
        # 状態になり、別画像のマスクをそのまま登録してしまう。
        self.clear_draft()

        if unseen_auto:
            return message + " 一括処理の結果が残っているので、レビューで確認してください。"
        return message + " この画像は確定済みにしました。"

    def skip_for_reference(self) -> bool:
        """いまの画像を「参照にしない」と記録する。

        難しい形状で手が止まったときの逃げ道。**一括処理の対象からは外さない**ので、
        推論に任せてレビューで直す流れに乗る。
        """
        annotation = self.current_annotation(create=True)
        if annotation is None:
            return False
        annotation.reference_skipped = True
        self.project.save_annotation(annotation)
        return True

    def is_reference_candidate(self, path: Path) -> bool:
        """参照づくりでまだ手を付けていない画像か。"""
        annotation = self.project.load_annotation(path)
        if annotation is None:
            return True
        return not (
            annotation.reviewed
            or annotation.reference_skipped
            or annotation.instances
        )

    def next_reference_candidate(self, from_index: int = 0) -> int | None:
        """from_index 以降で最初の参照候補のインデックスを返す。"""
        for index in range(from_index, len(self.project.images)):
            if self.is_reference_candidate(self.project.images[index]):
                return index
        return None

    def goto_reference_candidate(self) -> bool:
        """次の参照候補へ移動する。見つからなければ False。"""
        found = self.next_reference_candidate(self.index + 1)
        if found is None:
            found = self.next_reference_candidate(0)
        if found is None or found == self.index:
            return False
        self.goto(found)
        return True

    def reference_progress(self) -> tuple[int, int]:
        """(残っている参照候補の枚数, 全画像数) を返す。"""
        remaining = sum(
            1 for path in self.project.images if self.is_reference_candidate(path)
        )
        return remaining, len(self.project.images)

    # ------------------------------------------------------------------
    # 推論
    # ------------------------------------------------------------------

    def predict(self, class_names: Iterable[str], path: Path | None = None) -> list[Candidate]:
        """指定クラスについて推論し、候補を作る。

        クラスごとに 1 回ずつ推論する（INSID3 は 1 回で 1 クラス分の
        二値マスクしか返さないため）。CPU では 1 クラス = 数十秒かかるので、
        UI 側は必要なクラスだけ選ばせること。
        """
        target_path = path or self.current_path
        if target_path is None:
            return []

        image = self.load_image(target_path)
        results: list[Candidate] = []

        for class_name in class_names:
            references = self.bank.select(class_name, self.config.shots)
            if not references:
                logger.info("参照が無いのでスキップ: %s", class_name)
                continue

            pairs = [
                (
                    np.array(Image.open(self.bank.image_path(ref)).convert("RGB")),
                    np.array(Image.open(self.bank.mask_path(ref)).convert("L")) > 127,
                )
                for ref in references
            ]

            mask = self.engine.predict(image, pairs)
            stats = self.bank.area_ratio_stats(class_name)

            for piece in split_mask(
                mask, min_area=self.config.min_area, split=self.config.split_instances
            ):
                score = plausibility_score(piece, stats)
                results.append(
                    Candidate(
                        class_name=class_name,
                        mask=piece,
                        score=score,
                        preselected=score >= DEFAULT_AUTO_THRESHOLD,
                    )
                )

        if target_path == self.current_path:
            self.candidates = results
        return results

    # ------------------------------------------------------------------
    # 採用・編集
    # ------------------------------------------------------------------

    def accept_candidates(self, indices: Iterable[int]) -> int:
        """候補を確定インスタンスとして保存し、採用件数を返す。"""
        path = self.current_path
        if path is None:
            return 0

        annotation = self.current_annotation(create=True)
        assert annotation is not None

        accepted = 0
        # 大きい添字から消していかないと、途中で候補リストの添字がずれる。
        for index in sorted(set(indices), reverse=True):
            if not 0 <= index < len(self.candidates):
                continue
            candidate = self.candidates[index]
            annotation.instances.append(
                instance_from_mask(
                    candidate.class_name,
                    candidate.mask,
                    score=candidate.score,
                    source=SOURCE_INSID3,
                )
            )
            del self.candidates[index]
            accepted += 1

        if accepted:
            self.project.save_annotation(annotation)
        return accepted

    def add_manual_instance(self, class_name: str, mask: np.ndarray) -> bool:
        """手描きマスクをインスタンスとして追加する。"""
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return False

        annotation = self.current_annotation(create=True)
        if annotation is None:
            return False

        annotation.instances.append(
            instance_from_mask(class_name, mask, score=1.0, source=SOURCE_MANUAL)
        )
        self.project.save_annotation(annotation)
        return True

    def replace_instance_mask(self, index: int, mask: np.ndarray) -> bool:
        """既存インスタンスのマスクを差し替える（形状編集）。

        空マスクにした場合は削除として扱う。編集で対象を全部消したのに
        面積 0 のインスタンスが残ると、エクスポート時に退化した箱になる。
        """
        annotation = self.current_annotation()
        if annotation is None or not 0 <= index < len(annotation.instances):
            return False

        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return self.delete_instance(index)

        old = annotation.instances[index]
        replacement = instance_from_mask(
            old.class_name,
            mask,
            score=old.score,
            # 手描きの編集結果は手描き扱いのまま。推論由来を人が直したものは
            # "edited"（自動処理の修正量の分母に残す）。
            source=SOURCE_MANUAL if old.source == SOURCE_MANUAL else SOURCE_EDITED,
        )
        annotation.instances[index] = replacement
        self.project.save_annotation(annotation)
        return True

    def delete_instance(self, index: int) -> bool:
        annotation = self.current_annotation()
        if annotation is None or not 0 <= index < len(annotation.instances):
            return False
        del annotation.instances[index]
        self.project.save_annotation(annotation)
        return True

    def promote_instance_to_reference(self, index: int) -> str:
        """確定インスタンスを参照バンクに昇格させる。

        これがこのツールの「学習」にあたる唯一の操作。重みは変わらないが、
        次回以降の推論に渡される参照が増える。

        Returns:
            ユーザーに見せるメッセージ。
        """
        annotation = self.current_annotation()
        path = self.current_path
        if annotation is None or path is None or not 0 <= index < len(annotation.instances):
            return "対象のインスタンスがありません。"

        instance = annotation.instances[index]
        image = self.load_image(path)

        try:
            ref = self.bank.add(
                instance.class_name,
                image,
                instance.mask(),
                source_image=str(path),
                kind=ACCEPTED,
            )
        except ValueError as exc:
            return f"参照に追加できません: {exc}"

        count = self.bank.count(instance.class_name)
        return (
            f"{instance.class_name} の参照に追加しました（計 {count} 件 / id={ref.id}）。"
        )

    def mark_reviewed(self) -> None:
        """現在の画像を確定済みにする。

        自動処理された画像なら、ここで修正量を確定させて保存する。
        あとから編集しても値がぶれないよう、再計算はしない。
        """
        annotation = self.current_annotation(create=True)
        if annotation is None:
            return

        if annotation.auto_generated and annotation.review_count == 0:
            annotation.correction_rate_value = self._measure_correction(annotation)
            annotation.correction_count = self._count_corrections(annotation)

        annotation.reviewed = True
        annotation.review_count += 1
        self.project.save_annotation(annotation)

    def _measure_correction(self, annotation: ImageAnnotation) -> float:
        """自動処理直後との面積ベースの食い違いを 0〜1 で返す。

        分母は **自動処理が出した面積**。レビュー後に残った面積を分母にすると、
        削除するほど率が上がる（全部消したら 100% ではなく無限大）ため。
        """
        if not annotation.auto_baseline:
            return 0.0

        shape = (annotation.height, annotation.width)
        baseline = np.zeros(shape, dtype=bool)
        for entry in annotation.auto_baseline:
            baseline |= rle_codec.decode(entry)

        current = np.zeros(shape, dtype=bool)
        for instance in annotation.instances:
            if is_auto_derived(instance.source):
                current |= instance.mask()

        baseline_area = int(baseline.sum())
        if baseline_area == 0:
            return 0.0

        changed = int(np.logical_xor(baseline, current).sum())
        return float(min(1.0, changed / baseline_area))

    def _count_corrections(self, annotation: ImageAnnotation) -> int:
        """自動処理の出力に対して増減した件数。"""
        remaining = sum(1 for i in annotation.instances if is_auto_derived(i.source))
        added = sum(1 for i in annotation.instances if is_human_added(i.source))
        return abs(len(annotation.auto_baseline) - remaining) + added

    # ------------------------------------------------------------------
    # 一括処理
    # ------------------------------------------------------------------

    def is_autorun_target(self, path: Path) -> bool:
        """一括処理をかけてよい画像か。

        一括処理は結果を **新しいアノテーションで置き換える**。つまりここで
        True を返した画像の既存の中身は消える。だから

        - 確定済み            … 人が終わらせた
        - 一括処理済み        … 二度手間
        - **インスタンスがある** … 確定を押していないだけで作業中

        のどれかに当たる画像は必ず外す。3 つ目が肝で、これが無いと
        「参照づくりで数枚ラベリング → 残りを一括処理」の途中で
        手描きしたマスクが黙って auto に置き換わる。
        """
        annotation = self.project.load_annotation(path)
        if annotation is None:
            return True
        return not (
            annotation.reviewed
            or annotation.auto_generated
            or annotation.instances
        )

    def autorun_pending(self) -> int:
        """一括処理の対象になる画像の枚数。"""
        return sum(1 for path in self.project.images if self.is_autorun_target(path))

    def autorun(
        self,
        class_names: list[str],
        threshold: float = DEFAULT_AUTO_THRESHOLD,
        limit: int | None = None,
        redo: bool = False,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> AutoRunResult:
        """未処理の画像に一括で推論をかけ、しきい値以上の候補を採用する。

        採用したものは source="auto" で保存され、reviewed は立てない。
        **人の目が入っていない状態を必ず区別できるようにしておく。**
        そうしないと、レビュー画面で「まだ見ていない画像」を選べなくなる。

        Args:
            redo: True にすると既存の結果ごと作り直す。**人の作業も消える**ので、
                しきい値を変えて全部やり直したいときだけ使う。
        """
        result = AutoRunResult()

        usable = [name for name in class_names if self.bank.count(name) > 0]
        result.skipped_no_reference = [
            name for name in class_names if self.bank.count(name) == 0
        ]
        if not usable:
            return result

        targets = [
            path for path in self.project.images
            if redo or self.is_autorun_target(path)
        ]
        if limit is not None:
            targets = targets[:limit]

        total = len(targets)
        for position, path in enumerate(targets, start=1):
            if progress is not None:
                progress(position, total, path.name)

            try:
                candidates = self.predict(usable, path=path)
            except Exception as exc:  # 1 枚の失敗で全体を止めない
                logger.exception("一括処理に失敗: %s", path)
                result.failed.append(f"{path.name}: {exc}")
                continue

            image = self.load_image(path)
            annotation = ImageAnnotation(
                image_path=str(path),
                width=int(image.shape[1]),
                height=int(image.shape[0]),
                auto_generated=True,
            )

            scores: list[float] = []
            for candidate in candidates:
                if candidate.score < threshold:
                    continue
                instance = instance_from_mask(
                    candidate.class_name,
                    candidate.mask,
                    score=candidate.score,
                    source=SOURCE_AUTO,
                )
                annotation.instances.append(instance)
                annotation.auto_baseline.append(instance.rle)
                scores.append(candidate.score)

            annotation.auto_min_score = min(scores) if scores else None
            self.project.save_annotation(annotation)

            result.processed += 1
            result.accepted += len(scores)

        # 一括処理は他画像を対象にするうえ、表示中の画像のアノテーションも
        # 作り替える。画面に出ている候補も描きかけの参照マスクも前提が変わるので
        # 両方捨てる（goto / switch_images_dir と揃える）。
        self.candidates = []
        self.clear_draft()
        return result

    # ------------------------------------------------------------------
    # レビュー
    # ------------------------------------------------------------------

    def review_queue(self) -> list[tuple[int, ImageAnnotation]]:
        """要確認の画像を「怪しい順」に返す。

        並べ替えの基準は自動処理時の最低スコア。低いほど参照から外れた
        マスクを含むので先に見るべき。**インスタンスが 0 件の画像も
        混ぜる**（スコア無しは最優先）。見落としは過検出より気づきにくい。
        """
        queue: list[tuple[int, ImageAnnotation]] = []
        for index, path in enumerate(self.project.images):
            annotation = self.project.load_annotation(path)
            if annotation is not None and annotation.needs_review():
                queue.append((index, annotation))

        queue.sort(key=lambda item: _review_priority(item[1]))
        return queue

    # ------------------------------------------------------------------
    # 統計
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, object]:
        annotations = self.project.all_annotations()
        instances = [i for a in annotations for i in a.instances]
        done, total = self.project.progress()

        per_class: dict[str, int] = {}
        for instance in instances:
            per_class[instance.class_name] = per_class.get(instance.class_name, 0) + 1

        reference_remaining, _ = self.reference_progress()

        return {
            "images_total": total,
            "images_reviewed": done,
            "images_pending_review": len(self.review_queue()),
            "images_reference_candidates": reference_remaining,
            "images_autorun_pending": self.autorun_pending(),
            "instances_total": len(instances),
            "instances_per_class": per_class,
            "references_per_class": {
                name: self.bank.count(name) for name in self.project.class_names()
            },
        }


def _review_priority(annotation: ImageAnnotation) -> tuple[int, float]:
    """レビュー順のキー。小さいほど先に見る。"""
    if not annotation.instances:
        # 何も見つからなかった画像。見落としの可能性があるので最優先。
        return (0, 0.0)
    return (1, annotation.auto_min_score if annotation.auto_min_score is not None else 0.0)


__all__ = ["AutoRunResult", "Candidate", "Instance", "LabelSession"]
