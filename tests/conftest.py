"""テスト用の共通フィクスチャ。

実画像も DINOv3 の重みも使わない。合成画像 + 簡易バックエンドで
ラベリングからエクスポートまでの経路を通す。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from insid3_labeler.config import AppConfig  # noqa: E402
from insid3_labeler.session import LabelSession  # noqa: E402

IMAGE_SIZE = 96


def synthetic_image(blob_center: tuple[int, int], radius: int = 12) -> np.ndarray:
    """灰色の背景に、はっきり色の違う円を 1 つ描いた画像を作る。

    簡易バックエンド（色類似）が確実に切れる素材にしておく。
    背景と前景の色が近いと、テストが「エンジンの精度」に依存してしまう。
    """
    image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 120, dtype=np.uint8)
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    circle = (yy - blob_center[0]) ** 2 + (xx - blob_center[1]) ** 2 <= radius**2
    image[circle] = (230, 40, 40)
    return image


def circle_mask(center: tuple[int, int], radius: int = 12) -> np.ndarray:
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius**2


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, Path]:
    """画像ディレクトリとプロジェクトディレクトリを作る。"""
    images = tmp_path / "images"
    images.mkdir()
    for index, center in enumerate([(30, 30), (60, 60), (30, 65)]):
        Image.fromarray(synthetic_image(center)).save(images / f"img{index}.png")
    return images, tmp_path / "project"


@pytest.fixture
def config(workspace) -> AppConfig:
    images, project = workspace
    return AppConfig(
        images_dir=images,
        project_dir=project,
        backend="mock",
        min_area=8,
    )


@pytest.fixture
def session(config) -> LabelSession:
    return LabelSession(config)


@pytest.fixture
def seeded_session(session) -> LabelSession:
    """クラスと参照を 1 件登録済みのセッション。"""
    session.project.add_class("blob")
    image = session.load_image(session.project.images[0])
    session.bank.add("blob", image, circle_mask((30, 30)), source_image="seed")
    return session
