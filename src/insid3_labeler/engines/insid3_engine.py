"""INSID3（DINOv3 ベースの学習不要 in-context セグメンテーション）バックエンド。

upstream のリポジトリ本体（models/ と utils/）をそのまま呼ぶ。ラッパにしている
理由は 3 つある。

1. **torch.hub の対話プロンプトを避ける。** upstream の build_insid3 は
   trust_repo を渡さないため、初回だけ標準入力で y/n を聞かれる。
   Gradio から呼ぶと入力できず、ブラウザ側は永久に待つ。
2. **重み未取得を分かりやすく落とす。** DINOv3 の重みは申請が要るので、
   このツールで最も起きやすい失敗がここ。torch のスタックトレースではなく
   何をすればいいかを日本語で出す。
3. **モデルを使い回す。** 1 枚ごとに構築すると CPU では話にならない。
"""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import AppConfig, fit_to_patch_grid
from .base import SegmentationEngine

logger = logging.getLogger(__name__)

# upstream の torch.hub エントリ名と、対応する重みファイル名。
HUB_ENTRIES = {
    "small": "dinov3_vits16",
    "base": "dinov3_vitb16",
    "large": "dinov3_vitl16",
}

WEIGHT_FILES = {
    "small": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "base": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "large": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
}

_WEIGHTS_HELP = """DINOv3 の重みが見つかりません: {path}

INSID3 は DINOv3 の重みをそのまま使うため、これが無いと推論できません。
入手には Meta への利用申請が必要です。

  1. https://github.com/facebookresearch/dinov3 の "Pretrained models" から
     利用規約に同意して {filename} をダウンロード
     （HuggingFace の facebook/dinov3-{hub_entry} でも同じ重みが配布されています）
  2. {path} に置く

重みが手元に無い状態で UI と出力を確認したい場合は --mock を付けて起動してください。
"""


class Insid3Engine(SegmentationEngine):
    """upstream の INSID3 を 1 インスタンスだけ抱えて使い回す。"""

    name = "INSID3"
    needs_weights = True

    def __init__(self, config: AppConfig, repo_root: Path | None = None) -> None:
        self.config = config
        self.repo_root = repo_root or _default_repo_root()
        self._model = None
        # 位置デバイアスの基底を作った入力サイズ。画像ごとに縦横比が違うと
        # 格子の形が変わるので、変わったときだけ作り直す。
        self._basis_size: tuple[int, int] | None = None
        # Gradio はイベントを並行に捌く。INSID3 は set_reference で内部状態を
        # 溜めてから segment() で消費する設計なので、同時に呼ぶと
        # 別画像の参照が混ざる。ロックで 1 リクエストずつに直列化する。
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 構築
    # ------------------------------------------------------------------

    def weight_path(self) -> Path:
        return self.config.pretrain_dir / WEIGHT_FILES[self.config.model_size]

    def check_weights(self) -> None:
        """重みの有無を確認し、無ければ手順付きの例外を投げる。"""
        path = self.weight_path()
        if path.is_file():
            return
        raise FileNotFoundError(
            _WEIGHTS_HELP.format(
                path=path.resolve(),
                filename=path.name,
                hub_entry=HUB_ENTRIES[self.config.model_size].replace("_", "-"),
            )
        )

    def _build_encoder(self):
        """DINOv3 のエンコーダを作る。

        既定は upstream と同じ torch.hub（Meta 配布の .pth）。
        dinov3_source="hf" のときは HuggingFace の重みをアダプタ経由で使う。
        """
        if self.config.dinov3_source == "hf":
            from .dinov3_hf import HfDinov3Encoder

            return HfDinov3Encoder(self.config.model_size, device=self.config.device)

        self.check_weights()

        import torch

        logger.info(
            "DINOv3 (%s) をロードします: %s",
            self.config.model_size,
            self.weight_path(),
        )
        return torch.hub.load(
            "facebookresearch/dinov3",
            HUB_ENTRIES[self.config.model_size],
            weights=str(self.weight_path()),
            # 対話プロンプトを出さない。出ると Gradio 側が固まる。
            trust_repo=True,
            verbose=False,
        )

    def _build(self):
        """INSID3 本体を構築する（初回だけ）。"""
        # upstream は "from models import ..." / "from utils import ..." という
        # トップレベル import を前提にしているので、リポジトリ直下を通す。
        root = str(self.repo_root)
        if root not in sys.path:
            sys.path.insert(0, root)

        from models.insid3 import INSID3

        encoder = self._build_encoder()

        model = INSID3(
            encoder=encoder,
            image_size=self.config.image_size,
            svd_components=self.config.svd_components,
            tau=self.config.tau,
            merge_threshold=self.config.merge_threshold,
            # CRF は CUDA 拡張のビルドが要るので使わない。
            mask_refiner="bilinear",
            # 元のサイズへ戻すのは engine 側で行う。upstream の
            # resize_to_orig_size は set_target が記録したサイズに依存するが、
            # ここでは set_target を通さないのでその値が入らない。
            resize_to_orig_size=False,
            device=self.config.device,
        )
        model.to(self.config.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        return model

    def warmup(self) -> None:
        with self._lock:
            if self._model is None:
                self._model = self._build()

    # ------------------------------------------------------------------
    # 前処理（縦横比を保って 16 の倍数へ）
    # ------------------------------------------------------------------

    def input_size(self, image: np.ndarray) -> tuple[int, int]:
        """この画像をモデルに入れるときの (h, w)。"""
        height, width = image.shape[:2]
        return fit_to_patch_grid(
            height, width, self.config.image_size, self.config.resize_mode
        )

    def _transform_for(self, size: tuple[int, int]):
        """指定サイズ用の前処理。upstream の build_transform の長方形版。

        正規化の値まで upstream と同じにそろえる。ここがずれると
        エンコーダに渡る分布が変わり、特徴の意味が変わってしまう。
        """
        from torchvision import transforms

        return transforms.Compose([
            transforms.Resize(size=list(size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _image_tensor(self, image: np.ndarray, size: tuple[int, int]):
        transform = self._transform_for(size)
        tensor = transform(Image.fromarray(image)).unsqueeze(0)
        return tensor.to(self.config.device)

    def _mask_tensor(self, mask: np.ndarray, size: tuple[int, int]):
        """bool マスクを (1, h, w) に落とす。upstream の load_mask と同じ最近傍。"""
        import torch
        import torch.nn.functional as F

        tensor = torch.from_numpy(np.asarray(mask, dtype=bool)).float()
        tensor = tensor.unsqueeze(0).unsqueeze(0).to(self.config.device)
        return F.interpolate(tensor, size=list(size), mode="nearest").squeeze(0) > 0.5

    def _sync_positional_basis(self, model, size: tuple[int, int]) -> None:
        """入力サイズに合わせて位置デバイアスの基底を作り直す。

        **これを飛ばすと INSID3 の肝が効かなくなる。** upstream は基底を
        image_size の正方格子で 1 度だけ推定するが、位置由来の成分は
        格子の形に依存する。長方形で推論するなら、その格子で推定し直さないと
        「取り除きたい位置成分」とずれた方向を落とすことになる。

        upstream の _build_positional_basis と同じ手順（定数画像の特徴を
        中心化して SVD）を、長方形サイズで行う。
        """
        if self._basis_size == size:
            return

        import einops
        import torch
        import torch.nn.functional as F
        from torchvision.transforms.functional import normalize

        blank = normalize(
            torch.zeros(1, 3, size[0], size[1]),
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
        ).to(self.config.device)

        with torch.no_grad():
            fmaps = model.encoder.get_intermediate_layers(blank, n=1, reshape=True)[0]
            fmaps = F.normalize(fmaps, p=2, dim=1)

            matrix = einops.rearrange(fmaps, "b c h w -> c (b h w)")
            matrix = matrix - matrix.mean(dim=1, keepdim=True)
            basis, _, _ = torch.linalg.svd(matrix, full_matrices=False)

        model.positional_basis = basis[:, : self.config.svd_components].contiguous()
        self._basis_size = size
        logger.info("位置デバイアスの基底を %dx%d 用に作り直しました", *size)

    # ------------------------------------------------------------------
    # 推論
    # ------------------------------------------------------------------

    def predict(
        self,
        target: np.ndarray,
        references: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """対象画像を参照に従ってセグメントする。

        **upstream の set_reference / set_target は通さない。** あれらは
        コンストラクタで固定した正方形サイズに強制的に合わせるので、
        縦横比を保った入力を渡す口が無い。代わりに前処理を自前で行い、
        predict_mask を直接呼ぶ。

        参照と対象は **同じ大きさ**にそろえる必要がある（predict_mask が
        両者を torch.cat で束ねるため）。サイズは対象画像の縦横比から決め、
        参照はそれに合わせる。同じ工程・同じカメラなら比は揃うので、
        実運用で参照が歪むことはほとんど無い。
        """
        if not references:
            raise ValueError("参照が 1 件もありません。先に参照マスクを登録してください。")

        import torch

        size = self.input_size(target)

        with self._lock:
            if self._model is None:
                self._model = self._build()
            model = self._model
            self._sync_positional_basis(model, size)

            ref_images = torch.cat(
                [self._image_tensor(image, size) for image, _ in references], dim=0
            )
            ref_masks = torch.cat(
                [self._mask_tensor(mask, size) for _, mask in references], dim=0
            )
            target_tensor = self._image_tensor(target, size)

            with torch.no_grad():
                pred = model.predict_mask(ref_images, ref_masks, target_tensor)

        mask = pred.detach().to("cpu").numpy().astype(bool)

        # predict_mask が返すのは入力サイズのマスク。元画像の座標系に戻す。
        # RLE は画像サイズと厳密に一致していないと壊れる。
        expected = target.shape[:2]
        if mask.shape != expected:
            mask = _resize_mask(mask, expected)

        return mask

    def patch_features(self, image: np.ndarray) -> np.ndarray:
        """DINOv3 のパッチ特徴を (h, w, C) で返す。

        **INSID3 が内部で領域を割るときと同じ特徴を使う。** upstream の
        predict_mask はクラスタリングを「L2 正規化しただけ・位置デバイアス前」の
        特徴に対してかけているので、ここでも同じにする。デバイアス後の特徴で
        クラスタリングすると、モデルが実際に見ている領域の切れ方とずれる。
        """
        import torch
        import torch.nn.functional as F

        size = self.input_size(image)

        with self._lock:
            if self._model is None:
                self._model = self._build()
            model = self._model

            with torch.no_grad():
                fmaps = model.encoder.get_intermediate_layers(
                    self._image_tensor(image, size), n=1, reshape=True
                )[0]
                fmaps = F.normalize(fmaps, p=2, dim=1)

        return fmaps[0].permute(1, 2, 0).to("cpu").float().numpy()

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._basis_size = None


def _resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """bool マスクを最近傍で (H, W) に合わせる。"""
    height, width = size
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    resized = image.resize((width, height), resample=Image.NEAREST)
    return np.array(resized) > 127


def _default_repo_root() -> Path:
    """このパッケージから見た INSID3 リポジトリ直下を返す。

    src/insid3_labeler/engines/insid3_engine.py -> リポジトリ直下は 3 つ上。
    """
    return Path(__file__).resolve().parents[3]
