# ここに DINOv3 の重みを置く

INSID3 は DINOv3 の重みをそのまま使う。入手には Meta への利用申請が必要。

1. https://github.com/facebookresearch/dinov3 の "Pretrained models" から利用申請
2. 承認メールの URL から wget でダウンロード（ブラウザ経由だと壊れることがある）
3. このディレクトリに置く

| --model-size | ファイル名 |
|---|---|
| small | dinov3_vits16_pretrain_lvd1689m-08c60483.pth |
| base  | dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth |
| large | dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth |

HuggingFace の facebook/dinov3-* には safetensors しか無く .pth は入っていない。
そちらを使う場合は `--dinov3-source hf`（未検証）。詳細は ../LABELER.md 第 2.2 節。
