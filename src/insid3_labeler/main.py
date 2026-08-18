"""CLI エントリポイント。"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import (
    DEFAULT_MIN_AREA,
    DINOV3_SOURCES,
    MAX_SHOTS,
    MODEL_SIZES,
    PATCH_SIZE,
    RESIZE_MODES,
    AppConfig,
)
from .engines import BACKENDS
from .session import LabelSession
from .ui.app import build_app

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="insid3-labeler",
        description="INSID3（学習不要 in-context セグメンテーション）でデータセットを作る",
    )
    parser.add_argument("--images", required=True, type=Path, help="対象画像ディレクトリ（再帰）")
    parser.add_argument("--project", required=True, type=Path, help="アノテーション等の保存先")

    parser.add_argument(
        "--backend", default="insid3", choices=BACKENDS,
        help="推論バックエンド（既定: insid3）",
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="--backend mock の別名。DINOv3 の重みが無くても UI と出力を確認できる",
    )
    parser.add_argument(
        "--model-size", default="base", choices=MODEL_SIZES,
        help="DINOv3 のサイズ（既定: base。CPU では small も検討）",
    )
    parser.add_argument(
        "--image-size", type=int, default=768,
        help="エンコーダ解像度（既定: 768。upstream の既定は 1024 だが CPU には重い）",
    )
    parser.add_argument(
        "--resize-mode", default="aspect", choices=RESIZE_MODES,
        help=(
            "入力画像の合わせ方。"
            "aspect=縦横比を保って各辺を 16 の倍数に切り上げ（既定）、"
            "square=upstream と同じ正方形に潰す（論文の数値と比べるとき）"
        ),
    )
    parser.add_argument("--device", default="cpu", help="cpu または cuda（既定: cpu）")
    parser.add_argument(
        "--dinov3-source", default="hub", choices=DINOV3_SOURCES,
        help=(
            "DINOv3 の重みの読み込み元。"
            "hub=Meta 配布の pretrain/*.pth（既定・確実）、"
            "hf=HuggingFace の facebook/dinov3-*（申請メールを待たずに済むが未検証）"
        ),
    )
    parser.add_argument(
        "--shots", type=int, default=1,
        help=f"1 回の推論に渡す参照の枚数（1〜{MAX_SHOTS}、既定: 1）",
    )
    parser.add_argument(
        "--min-area", type=int, default=DEFAULT_MIN_AREA,
        help=f"インスタンスとして残す最小面積（画素、既定: {DEFAULT_MIN_AREA}）",
    )
    parser.add_argument(
        "--no-split", action="store_true",
        help="予測マスクを連結成分に分割せず、1 クラス 1 インスタンスとして扱う",
    )
    parser.add_argument(
        "--pretrain-dir", type=Path, default=None,
        help="DINOv3 の重みを置いたディレクトリ（既定: リポジトリ直下の pretrain/）",
    )
    parser.add_argument("--port", type=int, default=7861, help="UI のポート（既定: 7861）")
    parser.add_argument("--share", action="store_true", help="Gradio の共有リンクを作る")
    parser.add_argument(
        "--no-browser", action="store_true", help="起動時にブラウザを開かない"
    )
    parser.add_argument("--verbose", action="store_true", help="デバッグログを出す")
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    if not 1 <= args.shots <= MAX_SHOTS:
        raise SystemExit(f"--shots は 1〜{MAX_SHOTS} にしてください: {args.shots}")

    # ViT は画像をパッチに割るので、割り切れないと特徴マップの縦横が合わず
    # 推論の途中で落ちる。aspect では各辺を切り上げるので端数があっても
    # 問題ないが、square はこの値がそのまま入力サイズになるため弾く。
    if args.resize_mode == "square" and args.image_size % PATCH_SIZE != 0:
        raise SystemExit(
            f"--image-size は {PATCH_SIZE} の倍数にしてください: {args.image_size}"
        )

    repo_root = Path(__file__).resolve().parents[2]
    return AppConfig(
        images_dir=args.images.expanduser().resolve(),
        project_dir=args.project.expanduser().resolve(),
        backend="mock" if args.mock else args.backend,
        model_size=args.model_size,
        image_size=args.image_size,
        resize_mode=args.resize_mode,
        device=args.device,
        dinov3_source=args.dinov3_source,
        shots=args.shots,
        min_area=args.min_area,
        split_instances=not args.no_split,
        pretrain_dir=(
            args.pretrain_dir.expanduser().resolve()
            if args.pretrain_dir is not None
            else repo_root / "pretrain"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = config_from_args(args)

    if not config.images_dir.is_dir():
        logger.error("画像ディレクトリがありません: %s", config.images_dir)
        return 1

    session = LabelSession(config)
    logger.info(
        "画像 %d 枚 / クラス %d 個 / 参照 %d 件 — バックエンド %s",
        session.image_count,
        len(session.project.classes),
        len(session.bank.references),
        session.engine.name,
    )

    if config.backend == "mock":
        logger.warning(
            "簡易バックエンドで起動しています。色の類似だけで切るので、"
            "本番のラベリングには使わないでください。"
        )
    elif config.dinov3_source == "hf":
        logger.warning(
            "HuggingFace 経路で起動しています。upstream と数値が一致するかは未検証です。"
            "確実なのは Meta 配布の .pth（--dinov3-source hub）です。"
        )
    else:
        # 重みが無いことは推論の直前ではなく起動時に知りたい。
        # 30 分ラベリングした後で「重みがありません」は最悪の体験。
        weight_path = getattr(session.engine, "weight_path", None)
        if weight_path is not None and not weight_path().is_file():
            logger.warning(
                "DINOv3 の重みが見つかりません: %s\n"
                "推論を実行すると入手手順を表示します。UI の確認だけなら --mock を使ってください。",
                weight_path(),
            )

    app = build_app(session)
    app.launch(
        server_port=args.port,
        share=args.share,
        inbrowser=not (args.share or args.no_browser),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
