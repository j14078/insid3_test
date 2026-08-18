"""プロジェクト（画像リスト・クラス定義・進捗）の管理。"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..config import AppConfig
from .annotations import ImageAnnotation

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# クラス表示用の既定パレット（外観検査で見分けやすい高彩度色）。
DEFAULT_PALETTE: list[tuple[int, int, int]] = [
    (255, 59, 48),
    (52, 199, 89),
    (0, 122, 255),
    (255, 149, 0),
    (175, 82, 222),
    (255, 214, 10),
    (90, 200, 250),
    (255, 45, 85),
]


@dataclass(slots=True)
class ClassDef:
    """ラベリング対象クラスの定義。

    SAM3 系のツールと違い **テキスト語句を持たない**。INSID3 は言葉ではなく
    参照画像＋参照マスクで対象を指すため、クラスに紐づく「教え方」は
    ReferenceBank 側（project/references/）が保持する。
    """

    name: str
    color: list[int]


# ファイル名に使う可読部分の最大長。長すぎるパスで Windows の制限に当たらないよう切る。
_MAX_READABLE_LEN = 80


def safe_stem(image_path: str) -> str:
    """画像パスから、衝突しない OS 安全なファイル名を作る。

    **フルパスのハッシュを必ず付ける。** 画像ディレクトリは再帰走査するので、
    lineA/2026-01/img.png と lineB/2026-01/img.png が同じ名前に潰れると
    片方のラベルが上書きで消える。記号を "_" に置換するだけの方式も
    img-1.png と img_1.png を衝突させる。

    可読部分は目視でファイルを探すためのもので、一意性はハッシュが担保する。
    """
    path = Path(image_path)

    readable_source = f"{path.parent.name}__{path.stem}" if path.parent.name else path.stem
    readable = re.sub(r"[^A-Za-z0-9_.\-]", "_", readable_source)[:_MAX_READABLE_LEN]

    # 大文字小文字だけが違うパスも Windows では同一ファイルなので正規化する。
    normalized = str(path).replace("\\", "/").lower()
    digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=6).hexdigest()

    return f"{readable}-{digest}"


class Project:
    """画像リスト、クラス定義、アノテーションの読み書きを束ねる。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self.classes: list[ClassDef] = []
        self.images: list[Path] = []
        self._annotation_cache: dict[str, ImageAnnotation] = {}
        self._load_or_init()

    # ------------------------------------------------------------------
    # 永続化
    # ------------------------------------------------------------------

    @property
    def _project_file(self) -> Path:
        return self.config.project_dir / "project.json"

    def _load_or_init(self) -> None:
        self.images = self._scan_images()

        if self._project_file.exists():
            data = json.loads(self._project_file.read_text(encoding="utf-8"))
            self.classes = [ClassDef(**c) for c in data.get("classes", [])]
        else:
            self.classes = []
            self.save()

    def save(self) -> None:
        payload: dict[str, Any] = {
            "images_dir": str(self.config.images_dir),
            "classes": [asdict(c) for c in self.classes],
        }
        tmp = self._project_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._project_file)

    def _scan_images(self) -> list[Path]:
        """画像ディレクトリを再帰的に走査して、対象画像を名前順で返す。"""
        if not self.config.images_dir.exists():
            return []
        found = [
            p
            for p in self.config.images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]
        return sorted(found)

    def rescan_images(self) -> int:
        """画像を再走査し、見つかった枚数を返す。"""
        self.images = self._scan_images()
        return len(self.images)

    # ------------------------------------------------------------------
    # クラス管理
    # ------------------------------------------------------------------

    def add_class(self, name: str) -> ClassDef:
        """クラスを追加する。既存名ならそれを返す（重複作成しない）。"""
        name = name.strip()
        if not name:
            raise ValueError("クラス名が空です")

        existing = self.get_class(name)
        if existing is not None:
            return existing

        color = list(DEFAULT_PALETTE[len(self.classes) % len(DEFAULT_PALETTE)])
        cls = ClassDef(name=name, color=color)
        self.classes.append(cls)
        self.save()
        return cls

    def get_class(self, name: str) -> ClassDef | None:
        return next((c for c in self.classes if c.name == name), None)

    def class_names(self) -> list[str]:
        return [c.name for c in self.classes]

    def remove_class(self, name: str) -> int:
        """クラスを削除し、そのクラスのインスタンス数を返す。

        インスタンス自体はアノテーションに残るが、クラス一覧に無いものは
        エクスポートされない。誤って作ったクラスを消せないと、
        一括処理の準備判定が最弱クラス基準のため永久に開始できなくなる。
        """
        class_def = self.get_class(name)
        if class_def is None:
            raise ValueError(f"存在しないクラスです: {name}")

        affected = sum(
            1
            for annotation in self.all_annotations()
            for inst in annotation.instances
            if inst.class_name == name
        )

        self.classes.remove(class_def)
        self.save()
        logger.info("クラス %s を削除しました（該当インスタンス %d 件）", name, affected)
        return affected

    def rename_class(self, old_name: str, new_name: str) -> int:
        """クラス名を変更し、既存インスタンスも追従させる。

        Returns:
            更新したインスタンス数。
        """
        new_name = new_name.strip()
        if not new_name:
            raise ValueError("新しいクラス名が空です")

        class_def = self.get_class(old_name)
        if class_def is None:
            raise ValueError(f"存在しないクラスです: {old_name}")
        if self.get_class(new_name) is not None:
            raise ValueError(f"既に存在するクラス名です: {new_name}")

        class_def.name = new_name
        self.save()

        updated = 0
        for annotation in self.all_annotations():
            changed = False
            for inst in annotation.instances:
                if inst.class_name == old_name:
                    inst.class_name = new_name
                    changed = True
                    updated += 1
            if changed:
                self.save_annotation(annotation)

        logger.info("クラス %s -> %s に改名（%d 件更新）", old_name, new_name, updated)
        return updated

    # ------------------------------------------------------------------
    # アノテーション
    # ------------------------------------------------------------------

    def annotation_path(self, image_path: Path) -> Path:
        return self.config.annotations_dir / f"{safe_stem(str(image_path))}.json"

    def load_annotation(self, image_path: Path) -> ImageAnnotation | None:
        """保存済みアノテーションを読む。無ければ None。

        読み込み結果はキャッシュする。進捗表示やレビュー一覧は全画像分を
        何度も舐めるので、毎回 JSON を開くと数百枚で目に見えて遅くなる。
        """
        key = str(image_path)
        cached = self._annotation_cache.get(key)
        if cached is not None:
            return cached

        path = self.annotation_path(image_path)
        if not path.exists():
            return None

        annotation = ImageAnnotation.load(path)
        self._annotation_cache[key] = annotation
        return annotation

    def save_annotation(self, annotation: ImageAnnotation) -> None:
        annotation.save(self.annotation_path(Path(annotation.image_path)))
        self._annotation_cache[annotation.image_path] = annotation

    def all_annotations(self) -> list[ImageAnnotation]:
        """保存済みのアノテーションをすべて読み込む。"""
        results = []
        for image_path in self.images:
            annotation = self.load_annotation(image_path)
            if annotation is not None:
                results.append(annotation)
        return results

    # ------------------------------------------------------------------
    # 進捗
    # ------------------------------------------------------------------

    def progress(self) -> tuple[int, int]:
        """(確定済み画像数, 全画像数) を返す。"""
        done = sum(
            1
            for image_path in self.images
            if (ann := self.load_annotation(image_path)) is not None and ann.reviewed
        )
        return done, len(self.images)

    def next_unreviewed(self, from_index: int = 0) -> int | None:
        """from_index 以降で最初の未確定画像のインデックスを返す。"""
        for index in range(from_index, len(self.images)):
            annotation = self.load_annotation(self.images[index])
            if annotation is None or not annotation.reviewed:
                return index
        return None
