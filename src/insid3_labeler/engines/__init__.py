"""推論バックエンド。"""

from __future__ import annotations

from ..config import AppConfig
from .base import SegmentationEngine
from .insid3_engine import Insid3Engine
from .mock_engine import MockEngine

BACKENDS = ("insid3", "mock")


def build_engine(config: AppConfig) -> SegmentationEngine:
    """設定に従ってバックエンドを作る。

    ここでは重みのロードまではしない。UI を先に立ち上げて、
    最初の推論のときにロードする（起動が数十秒固まるのを避ける）。
    """
    if config.backend == "mock":
        return MockEngine(config)
    if config.backend == "insid3":
        return Insid3Engine(config)
    raise ValueError(
        f"未知のバックエンドです: {config.backend}（指定できるのは {', '.join(BACKENDS)}）"
    )


__all__ = ["BACKENDS", "Insid3Engine", "MockEngine", "SegmentationEngine", "build_engine"]
