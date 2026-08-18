"""重み無しで動く簡易バックエンド。

DINOv3 の重みは申請が要るため、手元に届くまで UI とエクスポート経路を
確認できないと困る。そのための代替が これ。

**色の類似だけで切る。** 参照マスクの前景と背景から Lab 色空間の代表色を取り、
対象画像の各画素をどちらに近いかで振り分ける。DINOv3 のような意味理解は
一切無いので、

- 背景と色が違う対象（錆・変色・異物）        … それなりに当たる
- 形や文脈で決まる対象（部品の一部・同色の傷） … まず当たらない

という差が出る。**本番のラベリングには使わないこと。** 動作確認と、
INSID3 の出力がどれだけマシかを比べる基準として置いてある。
"""

from __future__ import annotations

import numpy as np

from ..config import PATCH_SIZE, AppConfig, fit_to_patch_grid
from .base import SegmentationEngine

# 前景 / 背景を代表させるクラスタ数。背景のほうが多様なので多く取る。
FG_CLUSTERS = 3
BG_CLUSTERS = 6

# クラスタリングに使う画素の上限。全画素を渡すと大きい画像で待たされる。
MAX_SAMPLES = 20000

# 判定を前景側に寄せる係数。1.0 より小さいと前景が広がる。
# 背景クラスタのほうが数が多く、どうしても背景有利に傾くため補正する。
FG_BIAS = 0.9


class MockEngine(SegmentationEngine):
    """色の近さだけで参照を真似る、重み不要のエンジン。"""

    name = "簡易（色類似・重み不要）"
    needs_weights = False

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def predict(
        self,
        target: np.ndarray,
        references: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        if not references:
            raise ValueError("参照が 1 件もありません。先に参照マスクを登録してください。")

        import cv2

        # cv2.kmeans は乱数で初期化する。シードを固定しないと、
        # 同じ画像に同じ参照で 2 回推論して違う結果が出る。
        cv2.setRNGSeed(0)

        fg_samples: list[np.ndarray] = []
        bg_samples: list[np.ndarray] = []
        for ref_image, ref_mask in references:
            lab = cv2.cvtColor(ref_image, cv2.COLOR_RGB2LAB).reshape(-1, 3)
            mask = np.asarray(ref_mask, dtype=bool).reshape(-1)
            fg_samples.append(lab[mask])
            bg_samples.append(lab[~mask])

        foreground = _subsample(np.concatenate(fg_samples))
        background = _subsample(np.concatenate(bg_samples))

        if foreground.size == 0:
            raise ValueError("参照マスクが空です。対象を塗ってから登録してください。")

        fg_centers = _centers(foreground, FG_CLUSTERS)
        bg_centers = _centers(background, BG_CLUSTERS) if background.size else None

        target_lab = cv2.cvtColor(target, cv2.COLOR_RGB2LAB)
        # 画素単位の色は撮像ノイズで暴れる。軽くぼかしてから比べると
        # 出来上がるマスクの穴が減り、後段の連結成分分割が安定する。
        target_lab = cv2.GaussianBlur(target_lab, (5, 5), 0)
        flat = target_lab.reshape(-1, 3).astype(np.float32)

        fg_distance = _min_distance(flat, fg_centers) * FG_BIAS
        if bg_centers is None:
            # 背景サンプルが無い（マスクが画像全面）なら、前景距離の
            # 中央値を境にするしかない。
            threshold = float(np.median(fg_distance))
            decision = fg_distance <= threshold
        else:
            decision = fg_distance <= _min_distance(flat, bg_centers)

        mask = decision.reshape(target.shape[:2]).astype(np.uint8)

        # ごま塩を落として輪郭をなめらかにする。
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        return mask.astype(bool)

    def patch_features(self, image: np.ndarray) -> np.ndarray:
        """色だけの「特徴」を DINOv3 と同じ格子で返す。

        意味理解は無いので、クリックで選べるのは **色がひとかたまりの領域**だけ。
        本物の DINOv3 なら「同じ部品」「同じ傷」といった意味の塊が取れる。

        それでもこれを用意しているのは、重みが届く前に
        クリック → 領域選択 → 参照登録の操作経路を確かめられるようにするため。
        """
        import cv2

        height, width = _mock_patch_grid(image, self.config)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        # INTER_AREA は縮小時に領域平均を取るので、格子 1 マスの代表色になる。
        grid = cv2.resize(lab, (width, height), interpolation=cv2.INTER_AREA)
        features = grid.astype(np.float32)

        # **平均を引いてから正規化する。** OpenCV の 8bit Lab は a, b が
        # 128 中心なので、生の値を L2 正規化すると全画素がほぼ同じ向きの
        # ベクトルになり、コサイン距離では区別が付かない。結果として
        # 画像全体が 1 つの塊になり、どこをクリックしても全面が選ばれる。
        flat = features.reshape(-1, 3)
        spread = flat.std(axis=0)
        if float(spread.max()) < 1e-3:
            # 一様な画像。無理に正規化するとノイズを増幅して
            # 意味のない細切れになるので、全体を 1 つの塊として返す。
            return np.tile(
                np.array([1.0, 0.0, 0.0], dtype=np.float32), (height, width, 1)
            )

        features = (features - flat.mean(axis=0)) / np.maximum(spread, 1e-3)

        # L2 正規化して DINOv3 の特徴と同じ扱い（コサイン距離）にそろえる。
        norms = np.linalg.norm(features, axis=2, keepdims=True)
        return features / np.maximum(norms, 1e-6)


def _mock_patch_grid(image: np.ndarray, config: AppConfig) -> tuple[int, int]:
    """DINOv3 と同じ粗さの格子サイズ (h, w) を返す。

    リサイズ方針まで本物とそろえておくと、クリックで選んだ領域の粒度も
    縦横比の扱いも、バックエンドを切り替えて変わらない。
    """
    height, width = fit_to_patch_grid(
        *image.shape[:2], config.image_size, config.resize_mode
    )
    return max(1, height // PATCH_SIZE), max(1, width // PATCH_SIZE)


def _subsample(samples: np.ndarray) -> np.ndarray:
    """クラスタリング用に画素を間引く（決定的に等間隔で取る）。"""
    if len(samples) <= MAX_SAMPLES:
        return samples.astype(np.float32)
    step = len(samples) // MAX_SAMPLES
    return samples[::step][:MAX_SAMPLES].astype(np.float32)


def _centers(samples: np.ndarray, k: int) -> np.ndarray:
    """k-means の重心を返す。サンプルが少なければ平均 1 点で代用する。"""
    import cv2

    k = min(k, len(samples))
    if k <= 1:
        return samples.mean(axis=0, keepdims=True)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, _, centers = cv2.kmeans(
        samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    return centers


def _min_distance(pixels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """各画素から最も近い重心までのユークリッド距離。"""
    # (N, 1, 3) - (1, K, 3) を作ると N*K*3 の中間配列ができて、
    # 4K 画像 x 6 重心で 1GB を超える。重心ごとに回して最小を更新する。
    best = np.full(len(pixels), np.inf, dtype=np.float32)
    for center in centers:
        distance = np.linalg.norm(pixels - center, axis=1)
        np.minimum(best, distance, out=best)
    return best
