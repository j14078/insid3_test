"""HuggingFace 版 DINOv3 を INSID3 のエンコーダとして使うためのアダプタ。

**なぜ要るか。** upstream は torch.hub 経由で Meta 配布の .pth を読む。
その .pth は申請フォームに通ってメールで届く URL からしか取れず、
HuggingFace の facebook/dinov3-* には safetensors しか置かれていない
（.pth は含まれない）。つまり HF 側の承認だけ通っても upstream は動かない。

INSID3 がエンコーダに求めるのは **get_intermediate_layers の 1 メソッドだけ**
なので、HF のモデルにそれを生やせば同じように使える。

**注意: この経路は DINOv3 の重みが手元に無い状態で書いたため、実機検証が
できていない。** 数値が upstream と一致するかは、重みを入手したあとに
両方の経路で同じ画像を推論して確かめること。確実なのは .pth の経路。
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

HF_MODEL_IDS = {
    "small": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "base": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "large": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}

_HELP = """HuggingFace の DINOv3 を読み込めませんでした: {model_id}

このリポジトリは gated です。次の順で確認してください。

  1. https://huggingface.co/{model_id} でライセンスに同意する
  2. huggingface-cli login でトークンを保存する
  3. transformers を入れる: pip install "transformers>=4.56"

元のエラー: {error}
"""


class HfDinov3Encoder(nn.Module):
    """HF の DINOv3 に upstream 互換の get_intermediate_layers を付けたラッパ。"""

    def __init__(self, model_size: str, device: str = "cpu") -> None:
        super().__init__()
        model_id = HF_MODEL_IDS[model_size]

        try:
            from transformers import AutoModel
        except ImportError as exc:  # pragma: no cover - 環境依存
            raise ImportError(
                "HuggingFace 経路には transformers が必要です: "
                'pip install "transformers>=4.56"'
            ) from exc

        try:
            model = AutoModel.from_pretrained(model_id)
        except Exception as exc:
            raise RuntimeError(_HELP.format(model_id=model_id, error=exc)) from exc

        self.model = model.to(device).eval()
        config = self.model.config

        self.patch_size = int(getattr(config, "patch_size", 16))
        # DINOv3 は CLS 1 個 + レジスタトークン。パッチ以外の先頭トークンを
        # 落とし損ねると特徴マップが 1 列ずれ、位置デバイアスが丸ごと狂う。
        self.num_prefix_tokens = 1 + int(getattr(config, "num_register_tokens", 0))

        logger.info(
            "HF DINOv3 を読み込みました: %s (patch=%d, prefix tokens=%d)",
            model_id,
            self.patch_size,
            self.num_prefix_tokens,
        )

    @torch.no_grad()
    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: int = 1,
        reshape: bool = True,
        **_ignored,
    ) -> list[torch.Tensor]:
        """最終層のパッチトークンを (B, C, h, w) で返す。

        INSID3 は n=1, reshape=True でしか呼ばない。それ以外は
        黙って違う形を返すより落としたほうが安全なので拒否する。
        """
        if n != 1:
            raise NotImplementedError(
                f"このアダプタは n=1 のみ対応しています（要求: n={n}）"
            )

        outputs = self.model(pixel_values=x)
        tokens = outputs.last_hidden_state[:, self.num_prefix_tokens :, :]

        if not reshape:
            return [tokens]

        batch, _, channels = tokens.shape
        height = x.shape[-2] // self.patch_size
        width = x.shape[-1] // self.patch_size

        expected = height * width
        if tokens.shape[1] != expected:
            raise RuntimeError(
                "パッチトークン数が合いません "
                f"({tokens.shape[1]} != {expected})。"
                "prefix トークンの数か patch_size の想定が違います。"
            )

        return [tokens.permute(0, 2, 1).reshape(batch, channels, height, width)]
