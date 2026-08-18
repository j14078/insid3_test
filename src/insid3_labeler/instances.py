"""予測マスク（1 枚の二値マスク）をインスタンスに割る処理。

INSID3 の segment() が返すのは **クラス 1 つ分の二値マスク**であって、
インスタンスの区別は付いていない。データセットとして使うには
「傷が 3 本ある」を 3 件に分ける必要があるので、ここで連結成分に割る。

分けるべきでない場合もある（途切れて見える 1 本の傷は 1 件であってほしい）ため、
分割は設定で切れるようにしてある。
"""

from __future__ import annotations

import numpy as np


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - 環境依存
        raise ImportError(
            "インスタンス分割には opencv-python が必要です。"
            "pip install opencv-python-headless を実行してください。"
        ) from exc
    return cv2


def split_mask(
    mask: np.ndarray,
    min_area: int = 32,
    split: bool = True,
) -> list[np.ndarray]:
    """二値マスクをインスタンスのリストに割る。

    Args:
        mask: bool マスク (H, W)。
        min_area: この画素数未満の島は捨てる。
        split: False なら分割せず、小さい島だけ除いた 1 枚を返す。

    Returns:
        bool マスクのリスト。前景が無ければ空リスト。
    """
    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return []

    cv2 = _require_cv2()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )

    # ラベル 0 は背景なので 1 から。
    kept = [
        index
        for index in range(1, count)
        if stats[index, cv2.CC_STAT_AREA] >= min_area
    ]
    if not kept:
        return []

    if not split:
        merged = np.isin(labels, kept)
        return [merged]

    # 面積の大きい順に返す。UI の候補一覧で目立つものが上に来るようにする。
    kept.sort(key=lambda index: int(stats[index, cv2.CC_STAT_AREA]), reverse=True)
    return [labels == index for index in kept]


def plausibility_score(
    mask: np.ndarray,
    reference_stats: tuple[float, float] | None,
) -> float:
    """予測マスクの「もっともらしさ」を 0〜1 で返す。

    INSID3 は確信度を出さない。二値マスクしか無いので、
    **参照マスクの面積比からどれだけ外れているか**を代理スコアにする。
    レビューで怪しい順に並べるための材料であって、確率ではない。

    参照が無い / 比較できない場合は中庸の 0.5 を返す。
    「スコアが無い」を 0 にすると、レビュー画面で全件が最優先になって
    優先順位付けが機能しなくなる。
    """
    if reference_stats is None:
        return 0.5

    median, std = reference_stats
    if median <= 0:
        return 0.5

    ratio = float(np.asarray(mask, dtype=bool).sum()) / float(mask.size)
    if ratio <= 0:
        return 0.0

    # 面積比は桁で振れる（0.001 と 0.01 は 10 倍違う）ので対数で比べる。
    # 線形差だと小さい対象のときに常に高得点になってしまう。
    log_gap = abs(np.log((ratio + 1e-9) / (median + 1e-9)))

    # 参照のばらつきが大きいクラスは、多少外れても不自然ではない。
    # std は面積比の絶対値なので、median で割って相対ばらつきに直す。
    relative_spread = std / median if median > 0 else 0.0
    tolerance = 0.7 + 2.0 * min(relative_spread, 1.0)

    return float(np.clip(1.0 - log_gap / tolerance, 0.0, 1.0))
