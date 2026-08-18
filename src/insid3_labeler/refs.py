"""参照バンク（クラスごとの「お手本」画像＋マスク）。

INSID3 は学習しない。代わりに **参照画像と参照マスクの組が、そのままモデルへの
指示**になる。つまりこのツールにおける「賢くなる」は重みの更新ではなく、
参照バンクの中身が良くなることそのものを指す。

ここが SAM3 系ラベラーとの決定的な違いで、設計上の帰結が 2 つある。

1. **参照は資産なので独立してコピーを持つ。** 元画像フォルダを整理しても
   ラベリングを続けられなければならない。
2. **参照は選抜される。** shots を増やすと推論時間が線形に伸びるため、
   バンクに 30 件貯まっても毎回全部を渡すわけにはいかない。
   どれを渡すかの方針は `select` に集約する。
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .config import AppConfig
from .store.project import safe_stem

logger = logging.getLogger(__name__)

# 参照の由来。
#   "seed"     … 人が最初に描いた種。選抜で必ず優先される。
#   "accepted" … 予測を人が採用し、参照に昇格させたもの。
SEED = "seed"
ACCEPTED = "accepted"


@dataclass(slots=True)
class Reference:
    """1 件の参照（画像とマスクの組）。"""

    id: str
    class_name: str
    image_file: str
    mask_file: str

    # 元画像のパス（表示と重複登録の判定用。ファイルが消えていても参照は生きる）。
    source_image: str

    # 画像全体に対する前景の割合。予測マスクの妥当性チェックに使う。
    area_ratio: float

    kind: str = SEED
    created_at: str = ""

    # 参照づくりで、クリックで取れた領域を人がブラシでどれだけ直したか（0〜1）。
    # None は「クリックを使っていない」= 直す対象が無かった場合（外部画像の
    # 持ち込み、最初から全部ブラシで描いた、予測からの昇格）。
    # **高い値が続くなら、INSID3 のクラスタリングが対象を塊として見えていない。**
    # tau や解像度を変えるか、そのクラスはクリック選択に向かないと判断する材料。
    click_correction_rate: float | None = None

    def is_seed(self) -> bool:
        return self.kind == SEED


class ReferenceBank:
    """クラスごとの参照を保存・選抜する。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self.references: list[Reference] = []
        self._load()

    # ------------------------------------------------------------------
    # 永続化
    # ------------------------------------------------------------------

    @property
    def _index_file(self) -> Path:
        return self.config.references_dir / "references.json"

    def _load(self) -> None:
        if not self._index_file.exists():
            self.references = []
            return
        data = json.loads(self._index_file.read_text(encoding="utf-8"))
        loaded = [Reference(**item) for item in data.get("references", [])]

        # 実体が消えている参照を落とす。参照ファイルを手で消したときに
        # 推論の直前まで気づけないと、原因の分かりにくい失敗になる。
        alive = []
        for ref in loaded:
            if self.image_path(ref).is_file() and self.mask_path(ref).is_file():
                alive.append(ref)
            else:
                logger.warning("参照の実体が見つからないため除外します: %s", ref.id)
        self.references = alive
        if len(alive) != len(loaded):
            self.save()

    def save(self) -> None:
        payload = {"references": [asdict(r) for r in self.references]}
        tmp = self._index_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._index_file)

    # ------------------------------------------------------------------
    # パス
    # ------------------------------------------------------------------

    def image_path(self, ref: Reference) -> Path:
        return self.config.references_dir / ref.image_file

    def mask_path(self, ref: Reference) -> Path:
        return self.config.references_dir / ref.mask_file

    # ------------------------------------------------------------------
    # 追加・削除
    # ------------------------------------------------------------------

    def add(
        self,
        class_name: str,
        image: np.ndarray,
        mask: np.ndarray,
        source_image: str = "",
        kind: str = SEED,
        click_correction_rate: float | None = None,
    ) -> Reference:
        """参照を追加して保存する。

        Args:
            image: RGB 画像 (H, W, 3) uint8。
            mask: bool マスク (H, W)。画像と同じ大きさである必要がある。
            source_image: 由来した元画像のパス（表示用）。
            kind: SEED（人が描いた）か ACCEPTED（予測を昇格させた）。
            click_correction_rate: クリックで取れた領域からのブラシ修正率。
                クリックを使っていない場合は None。

        Raises:
            ValueError: マスクが空、または画像と大きさが違う場合。
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != image.shape[:2]:
            raise ValueError(
                f"マスクと画像の大きさが違います: mask={mask.shape} image={image.shape[:2]}"
            )
        if not mask.any():
            # 空マスクを参照にすると INSID3 が前景プロトタイプを作れず、
            # 例外ではなく「全部背景」の予測が延々返ってくる。ここで止める。
            raise ValueError("参照マスクが空です。対象を塗ってから登録してください。")

        ref_id = uuid.uuid4().hex[:12]
        stem = f"{safe_stem(class_name)}-{ref_id}"

        image_file = f"{stem}.png"
        mask_file = f"{stem}_mask.png"

        Image.fromarray(image).save(self.config.references_dir / image_file)
        # INSID3 の load_mask は 0/255 の 8bit PNG を想定する。
        Image.fromarray((mask * 255).astype(np.uint8)).save(
            self.config.references_dir / mask_file
        )

        ref = Reference(
            id=ref_id,
            class_name=class_name,
            image_file=image_file,
            mask_file=mask_file,
            source_image=source_image,
            area_ratio=float(mask.sum()) / float(mask.size),
            kind=kind,
            created_at=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            click_correction_rate=click_correction_rate,
        )
        self.references.append(ref)
        self.save()
        logger.info("参照を追加: class=%s kind=%s id=%s", class_name, kind, ref_id)
        return ref

    def rename_class(self, old_name: str, new_name: str) -> int:
        """参照のクラス名を付け替え、更新した件数を返す。

        **実体ファイルの名前は変えない。** `image_file` / `mask_file` は索引に
        そのまま持っているのでファイル名から引く必要がなく、名前は登録時の
        クラス名の名残でよい。改名のたびに 2 ファイルずつ rename すると、
        途中で失敗したときに索引だけ進んで実体が見つからなくなり、
        `_load` が「ファイルの無い参照」として黙って捨ててしまう（＝参照の消失）。
        """
        renamed = 0
        for ref in self.references:
            if ref.class_name == old_name:
                ref.class_name = new_name
                renamed += 1
        if renamed:
            self.save()
            logger.info("参照のクラス名を変更: %s -> %s（%d 件）", old_name, new_name, renamed)
        return renamed

    def remove(self, ref_id: str) -> bool:
        """参照を削除する（実体ファイルも消す）。"""
        ref = self.get(ref_id)
        if ref is None:
            return False

        for path in (self.image_path(ref), self.mask_path(ref)):
            path.unlink(missing_ok=True)

        self.references.remove(ref)
        self.save()
        return True

    def get(self, ref_id: str) -> Reference | None:
        return next((r for r in self.references if r.id == ref_id), None)

    # ------------------------------------------------------------------
    # 参照
    # ------------------------------------------------------------------

    def for_class(self, class_name: str) -> list[Reference]:
        return [r for r in self.references if r.class_name == class_name]

    def count(self, class_name: str) -> int:
        return len(self.for_class(class_name))

    def click_correction_rates(self, class_name: str | None = None) -> list[float]:
        """クリック領域からの修正率を持つ参照の値を集める。

        クリックを使わずに作った参照（None）は含めない。0 件なら空リスト。
        """
        pool = self.references if class_name is None else self.for_class(class_name)
        return [
            r.click_correction_rate
            for r in pool
            if r.click_correction_rate is not None
        ]

    def mean_click_correction_rate(self, class_name: str | None = None) -> float | None:
        """クリック領域からの平均修正率。測れた参照が無ければ None。

        **1 件の値より平均を見ること。** 1 枚だけ手こずったのか、
        そもそもクリック選択が効いていないのかは、続けて見ないと分からない。
        """
        rates = self.click_correction_rates(class_name)
        return sum(rates) / len(rates) if rates else None

    def classes_with_references(self) -> set[str]:
        return {r.class_name for r in self.references}

    def select(self, class_name: str, shots: int) -> list[Reference]:
        """推論に渡す参照を選ぶ。

        **種（人が描いた参照）を必ず優先する。** バンクには採用した予測が
        積み上がっていくが、それらは種から派生した結果なので、
        古い誤りをそのまま増幅しうる。人が意図して描いた種を残しておくことで、
        参照集合が少しずつ本来の対象からずれていく（ドリフト）のを抑える。

        種で埋まらない残り枠は **新しい採用から** 詰める。直近に採用したものほど
        いま処理している画像に近い（撮影ロット・照明が揃っている）ためで、
        これが「使うほど当たるようになる」体感の実体。
        """
        if shots < 1:
            raise ValueError(f"shots は 1 以上にしてください: {shots}")

        # 新旧の判断は **登録順** で行う。created_at で並べ替えると、
        # 同じ画像から連続で昇格させたときに同一時刻が並んで順序が定まらない。
        # 索引ファイルは追加順を保つので、リスト上の位置が最も確実。
        candidates = [
            (position, ref)
            for position, ref in enumerate(self.references)
            if ref.class_name == class_name
        ]
        if not candidates:
            return []

        # 種は古い順（最初に描いた 1 枚がいちばん信頼できる）。
        seeds = [ref for position, ref in candidates if ref.is_seed()]
        # 採用は新しい順。
        accepted = [ref for position, ref in reversed(candidates) if not ref.is_seed()]

        return (seeds + accepted)[:shots]

    def area_ratio_stats(self, class_name: str) -> tuple[float, float] | None:
        """クラスの参照マスク面積比の (中央値, 標準偏差) を返す。

        予測マスクが「参照に比べて極端に大きい / 小さい」ときの検出に使う。
        参照が 1 件しかない場合は標準偏差 0 になるので、
        呼び出し側は下限を入れて割り算に使うこと。
        """
        ratios = [r.area_ratio for r in self.for_class(class_name)]
        if not ratios:
            return None
        return float(np.median(ratios)), float(np.std(ratios))
