"""アノテーションのデータモデルと JSON 入出力。

1 画像 = 1 JSON ファイル。マスクは RLE で埋め込むので、
アノテーションファイル単体で自己完結する。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import rle as rle_codec

# インスタンスの由来。
#   "insid3"  … 参照マスクからの推論を人が採用した
#   "auto"    … 一括処理が自動採用した（人の目はまだ入っていない）
#   "edited"  … auto / insid3 のマスクを人が形状編集した
#   "manual"  … 人がゼロから描いた
SOURCE_INSID3 = "insid3"
SOURCE_AUTO = "auto"
SOURCE_EDITED = "edited"
SOURCE_MANUAL = "manual"

# 自動処理由来とみなす source。
# "edited" は「自動処理の出力を人が形だけ直したもの」なので、
# 削除でも新規追加でもない。修正量の計算で auto として扱わないと、
# 1 件の形状修正が「削除 1 + 追加 1」に化けて修正率が二重に膨らむ。
AUTO_SOURCES = frozenset({SOURCE_AUTO, SOURCE_EDITED})


def is_auto_derived(source: str) -> bool:
    """自動処理に由来するインスタンスか（形状編集済みを含む）。"""
    return source in AUTO_SOURCES


# 人が足したとみなす source。ゼロから描いたもの（manual）だけでなく、
# レビュー中に推論候補を採用したもの（insid3）も含める。どちらも
# 「一括処理が出さなかったものを人が足した」操作であり、
# insid3 を落とすと修正量が実際より少なく見える（採用しても 0 件と出る）。
HUMAN_ADDED_SOURCES = frozenset({SOURCE_MANUAL, SOURCE_INSID3})


def is_human_added(source: str) -> bool:
    """人がレビュー中に足したインスタンスか。"""
    return source in HUMAN_ADDED_SOURCES


@dataclass(slots=True)
class Instance:
    """確定した 1 インスタンスのマスク。"""

    class_name: str
    rle: dict
    box_xyxy: list[float]

    # 推論時の確からしさ（0〜1）。INSID3 の segment() は二値マスクしか返さないため、
    # ここには「参照マスクとの面積比の妥当さ」から作った代理スコアが入る。
    # 手描きインスタンスは 1.0。レビューの並べ替えにだけ使う。
    score: float = 1.0

    source: str = SOURCE_INSID3

    def mask(self) -> np.ndarray:
        """bool マスクにデコードする。"""
        return rle_codec.decode(self.rle)

    def area(self) -> int:
        return rle_codec.area(self.rle)


@dataclass(slots=True)
class ImageAnnotation:
    """1 画像分のアノテーション。"""

    image_path: str
    width: int
    height: int
    instances: list[Instance] = field(default_factory=list)

    # 人がラベリングを確定させたか（未着手の画像と区別する）。
    reviewed: bool = False

    # 参照づくりで「この画像は参照にしない」と判断されたか。
    # 難しい形状の画像で手が止まらないようにするための記録で、
    # **一括処理の対象からは外さない**（推論に任せて、あとでレビューで直す）。
    reference_skipped: bool = False

    # 一括処理で生成されたか。True の画像は「要確認」として扱う。
    auto_generated: bool = False

    # 一括処理時の最低スコア。低いほど怪しく、優先的に見直すべき。
    auto_min_score: float | None = None

    # 人がレビューした際に何件修正したか（削除 + 追加）。
    correction_count: int = 0

    # 一括処理直後のマスク（RLE）。レビュー後の状態と比較して
    # 面積ベースの修正量を測るためのベースライン。
    # 削除されたインスタンスの情報もここに残るので、
    # 「削除したぶん分母から消える」という数え落としが起きない。
    auto_baseline: list[dict] = field(default_factory=list)

    # レビュー確定時に算出した修正率。再計算ではなく保存値を使うことで、
    # 確定後の編集で値がぶれない。
    correction_rate_value: float | None = None

    # レビューを確定した回数。二重確定による集計の重複を防ぐ。
    review_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "reviewed": self.reviewed,
            "reference_skipped": self.reference_skipped,
            "auto_generated": self.auto_generated,
            "auto_min_score": self.auto_min_score,
            "correction_count": self.correction_count,
            "auto_baseline": self.auto_baseline,
            "correction_rate_value": self.correction_rate_value,
            "review_count": self.review_count,
            "instances": [asdict(inst) for inst in self.instances],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImageAnnotation":
        return cls(
            image_path=data["image_path"],
            width=data["width"],
            height=data["height"],
            reviewed=data.get("reviewed", False),
            reference_skipped=data.get("reference_skipped", False),
            auto_generated=data.get("auto_generated", False),
            auto_min_score=data.get("auto_min_score"),
            correction_count=data.get("correction_count", 0),
            auto_baseline=data.get("auto_baseline", []),
            correction_rate_value=data.get("correction_rate_value"),
            review_count=data.get("review_count", 0),
            instances=[Instance(**inst) for inst in data.get("instances", [])],
        )

    def needs_review(self) -> bool:
        """人の確認待ちか。"""
        return self.auto_generated and not self.reviewed

    def correction_rate(self) -> float:
        """レビュー確定時に算出した修正率。確定前は 0。"""
        if self.correction_rate_value is not None:
            return self.correction_rate_value
        return 0.0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # 一旦テンポラリに書いてから置換し、途中で落ちてもファイルを壊さない。
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "ImageAnnotation":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def classes_used(self) -> set[str]:
        return {inst.class_name for inst in self.instances}


def instance_from_mask(
    class_name: str,
    mask: np.ndarray,
    score: float = 1.0,
    source: str = SOURCE_INSID3,
) -> Instance:
    """bool マスクから Instance を組み立てる。"""
    encoded = rle_codec.encode(mask)
    x, y, w, h = rle_codec.to_bbox(encoded)
    return Instance(
        class_name=class_name,
        rle=encoded,
        box_xyxy=[float(x), float(y), float(x + w), float(y + h)],
        score=float(score),
        source=source,
    )
