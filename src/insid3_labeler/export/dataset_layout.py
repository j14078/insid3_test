"""YOLO データセットの train/val 分割と画像配置。

YOLO-seg / YOLO-det の両方が使う共通処理。Ultralytics の標準レイアウト::

    <output_dir>/
      data.yaml
      images/train/<stem>.jpg
      images/val/<stem>.jpg
      labels/train/<stem>.txt
      labels/val/<stem>.txt

**分割は画像パスのハッシュで決める。** ランダムシャッフルだと再エクスポートの
たびに train と val が入れ替わり、前回の学習結果と比較できなくなる。さらに
val に入っていた画像が train に移ると、評価スコアが不当に上がる（リーク）。
ハッシュなら画像を追加しても既存画像の割り当ては変わらない。
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..store.annotations import ImageAnnotation
from ..store.project import safe_stem

logger = logging.getLogger(__name__)

# ハッシュを [0, 1) に写すための分母。blake2b 4 バイト = 32 bit。
_HASH_SPACE = 2**32

# サブセット名。ディレクトリ名・data.yaml のキー・コピー枚数の集計キーが
# 全部これなので、文字列リテラルを直接書かない。
#
# **ずれても例外にならないのが厄介。** 集計キーだけ綴りが違うと
# `copied.get(VAL)` が黙って 0 を返し、data.yaml が `val: images/train` に倒れる。
# 学習も評価も走るが、評価が学習データで回っていることに誰も気づかない。
TRAIN = "train"
VAL = "val"


def split_bucket(image_path: str) -> float:
    """画像パスから [0, 1) の決定的な値を返す。

    `safe_stem` と同様に、Windows で同一視される大文字小文字違いと
    セパレータ違いを正規化してからハッシュする。
    """
    normalized = str(Path(image_path)).replace("\\", "/").lower()
    digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") / _HASH_SPACE


@dataclass(slots=True)
class DatasetSplit:
    """train/val に振り分けたアノテーション。"""

    train: list[ImageAnnotation] = field(default_factory=list)
    val: list[ImageAnnotation] = field(default_factory=list)

    def subsets(self) -> list[tuple[str, list[ImageAnnotation]]]:
        """``[(TRAIN, [...]), (VAL, [...])]`` を返す。空でも省略しない。"""
        return [(TRAIN, self.train), (VAL, self.val)]


def split_annotations(
    annotations: list[ImageAnnotation],
    val_ratio: float = 0.2,
) -> DatasetSplit:
    """アノテーションを train/val に決定的に分割する。

    Args:
        val_ratio: val に回す割合。0.0 で分割しない（全件 train、val も train を指す）。

    分割の単位は **画像** であってインスタンスではない。同じ画像のインスタンスが
    train と val に分かれると、実質同じ画素を学習と評価の両方に使うことになる。
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio は 0.0 以上 1.0 未満にしてください: {val_ratio}")

    split = DatasetSplit()
    for annotation in annotations:
        if val_ratio > 0.0 and split_bucket(annotation.image_path) < val_ratio:
            split.val.append(annotation)
        else:
            split.train.append(annotation)

    # 画像が少ないと val が 0 件になりうる。学習自体は通るが評価が無意味になるので
    # 呼び出し側が警告を出せるようログに残す。
    if val_ratio > 0.0 and not split.val:
        logger.warning(
            "val が 0 件です（画像 %d 枚 / val_ratio %.2f）。評価が行えません。",
            len(annotations),
            val_ratio,
        )

    return split


def prepare_subset_dir(directory: Path) -> None:
    """出力先を空にしてから作り直す。

    **再エクスポート前に必ず呼ぶ。** 分割比率を変えて出し直すと、前回 val だった
    画像が train に移る。古いファイルを消さないと **val 側に前回のコピーが残り、
    同じ画像が train と val の両方に存在する**（＝リーク）状態になる。
    クラス名を変えた場合も、古いラベルが残ると消したはずのクラスで学習してしまう。
    """
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def copy_images(
    annotations: list[ImageAnnotation],
    dest_dir: Path,
    missing: list[str] | None = None,
) -> int:
    """元画像を dest_dir にコピーし、コピーできた枚数を返す。

    ファイル名はラベルファイルと同じ `safe_stem` に揃える。**拡張子は元のまま**
    残す（YOLO は stem でラベルと対応付けるので拡張子は問わない）。

    Args:
        missing: 元画像が見つからなかったパスを追記するリスト。
            アノテーションだけ残して画像を移動・削除した場合に起きる。
            黙って飛ばすと画像の無いラベルができ、学習時に無言で無視される。

    **dest_dir は空にしてから書く。** 前回のコピーが残っていると、分割比率を
    変えたときに同じ画像が train と val の両方に存在してしまう（リーク）。
    """
    prepare_subset_dir(dest_dir)

    copied = 0
    for annotation in annotations:
        source = Path(annotation.image_path)
        if not source.is_file():
            if missing is not None:
                missing.append(annotation.image_path)
            continue

        destination = dest_dir / f"{safe_stem(annotation.image_path)}{source.suffix}"
        shutil.copy2(source, destination)
        copied += 1

    return copied


def has_val_images(
    split: DatasetSplit,
    copied: dict[str, int],
    copy_source_images: bool,
) -> bool:
    """data.yaml の ``val`` が中身のあるディレクトリを指せるか。

    **アノテーション件数ではなく実際にコピーできた枚数で判定する。** 元画像を
    移動・削除していると val のアノテーションは残っていても ``images/val`` は
    空になり、Ultralytics は起動後に "No images found" で落ちる。

    画像をコピーしない設定のときはユーザーが後から置くので、
    アノテーションの振り分け結果で判断するしかない。
    """
    if not copy_source_images:
        return bool(split.val)
    return copied.get(VAL, 0) > 0


def write_data_yaml(
    output_dir: Path,
    class_names: list[str],
    task: str,
    has_val: bool,
) -> Path:
    """Ultralytics のデータセット定義を書き出す。

    Args:
        task: "segment" か "detect"。ファイル先頭のコメントに入れるだけで、
            Ultralytics 側はラベルの中身から判別する。
        has_val: val ディレクトリに画像があるか。無い場合は train を指す
            （存在しないパスを書くと Ultralytics が起動時に落ちる）。

    **`path:` は書かない。** 相対値を書くと Ultralytics は yaml の場所ではなく
    設定の `DATASETS_DIR`（既定 `~/datasets`）を基準に解決してしまい、
    `yolo train data=.../data.yaml` が images not found で落ちる。
    `path` 不在なら yaml の親ディレクトリが使われるので、
    出力フォルダごと移動しても追従する。絶対パスを書くとこれが崩れる。
    """
    lines = [
        f"# INSID3 Labeler が生成した YOLO データセット定義 (task={task})",
        "# path は書かない（Ultralytics が yaml の場所を基準に解決する）。",
        f"train: images/{TRAIN}",
        f"val: images/{VAL if has_val else TRAIN}",
    ]
    if not has_val:
        lines.append("# ⚠️ val が空のため train を指しています。評価値は信頼できません。")
    lines.extend(["", "names:"])
    # クラス名は UI の自由入力。`傷: 深いもの` のようにコロンを含むと YAML の
    # マッピングとして壊れ、`#` 始まりはコメント扱いで消え、`yes` は真偽値として
    # 読まれる。JSON 文字列は YAML のフロースカラーとして妥当なのでそのまま使える。
    lines.extend(
        f"  {index}: {json.dumps(name, ensure_ascii=False)}"
        for index, name in enumerate(class_names)
    )

    path = output_dir / "data.yaml"
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_dataset(
    annotations: list[ImageAnnotation],
    class_names: list[str],
    output_dir: Path,
    task: str,
    label_lines: Callable[[ImageAnnotation, dict[str, int]], list[str]],
    val_ratio: float = 0.2,
    copy_source_images: bool = True,
    missing_images: list[str] | None = None,
) -> DatasetSplit:
    """YOLO データセット一式（labels/・images/・data.yaml）を書き出す。

    **seg と det の違いは 1 インスタンスをどう 1 行に落とすかだけ。** 分割・
    ディレクトリ作り直し・画像コピー・data.yaml は完全に同じなので、違う部分を
    `label_lines` に切り出して残りをここで共有する。片方だけ直す事故を防ぐ。

    Args:
        task: "segment" か "detect"。data.yaml の先頭コメントに入る。
        label_lines: 1 画像分のラベル行を組み立てる関数。
            ``(annotation, class_indices) -> list[str]``。
            クラス一覧に無いインスタンスや書き出せないインスタンスを
            落とすかどうかは、この関数側の責任。

    Returns:
        train/val の振り分け結果。
    """
    split = split_annotations(annotations, val_ratio=val_ratio)
    # YOLO のクラスインデックスは 0 始まり。
    class_indices = {name: index for index, name in enumerate(class_names)}
    copied: dict[str, int] = {}

    for subset, subset_annotations in split.subsets():
        # 前回の出力を消してから書く。残すと分割変更時にリークする。
        labels_dir = output_dir / "labels" / subset
        prepare_subset_dir(labels_dir)

        for annotation in subset_annotations:
            lines = label_lines(annotation, class_indices)
            path = labels_dir / f"{safe_stem(annotation.image_path)}.txt"
            path.write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )

        if copy_source_images:
            copied[subset] = copy_images(
                subset_annotations, output_dir / "images" / subset, missing=missing_images
            )

    write_data_yaml(
        output_dir,
        class_names,
        task=task,
        has_val=has_val_images(split, copied, copy_source_images),
    )
    return split
