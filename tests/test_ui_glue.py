"""UI とロジックのつなぎ目のテスト。

Gradio の部品そのものは触らず、値の変換だけを見る。
ここがずれると「塗ったのに登録されない」「別の行を削除する」といった
再現しにくい不具合になる。
"""

from __future__ import annotations

import numpy as np

from insid3_labeler.ui.app import (
    BRUSH_RGB,
    _index_from_label,
    _mask_from_editor,
    _mask_to_layer,
    _resize_mask,
)


def _editor_value(shape=(20, 30), painted=None):
    background = np.full((*shape, 3), 100, dtype=np.uint8)
    layers = []
    if painted is not None:
        layer = np.zeros((*shape, 4), dtype=np.uint8)
        layer[painted] = (0, 255, 136, 255)
        layers.append(layer)
    return {"background": background, "layers": layers, "composite": background}


class TestMaskFromEditor:
    def test_reads_layer_alpha(self):
        painted = np.zeros((20, 30), dtype=bool)
        painted[5:10, 5:10] = True

        mask = _mask_from_editor(_editor_value(painted=painted))
        assert np.array_equal(mask, painted)

    def test_unpainted_returns_empty_mask(self):
        mask = _mask_from_editor(_editor_value())
        assert mask is not None
        assert not mask.any()

    def test_background_only_is_not_treated_as_painted(self):
        # 合成画像との差分でマスクを作ると、JPEG の再圧縮ノイズで
        # 全面が前景になることがある。アルファだけを見ていれば起きない。
        value = _editor_value()
        value["composite"] = value["background"] + 3
        assert not _mask_from_editor(value).any()

    def test_multiple_layers_are_merged(self):
        first = np.zeros((20, 30), dtype=bool)
        first[2:5, 2:5] = True
        second = np.zeros((20, 30), dtype=bool)
        second[10:12, 10:12] = True

        value = _editor_value(painted=first)
        value["layers"].append(_mask_to_layer(second))

        assert np.array_equal(_mask_from_editor(value), first | second)

    def test_layer_of_different_size_is_resized(self):
        value = _editor_value()
        small = np.zeros((10, 15, 4), dtype=np.uint8)
        small[0:5, 0:5] = (0, 255, 136, 255)
        value["layers"].append(small)

        mask = _mask_from_editor(value)
        # 背景と同じ形に揃わないと RLE がエンコードできない。
        assert mask.shape == (20, 30)
        assert mask.any()

    def test_non_dict_value(self):
        assert _mask_from_editor(None) is None
        assert _mask_from_editor(np.zeros((5, 5))) is None

    def test_missing_background(self):
        assert _mask_from_editor({"layers": []}) is None



class TestIndexFromLabel:
    def test_parses_leading_index(self):
        assert _index_from_label("3: 傷 (スコア 0.80 / 120px)") == 3

    def test_handles_missing_or_malformed(self):
        assert _index_from_label(None) is None
        assert _index_from_label("") is None
        assert _index_from_label("傷") is None


class TestMaskLayerRoundtrip:
    def test_layer_alpha_matches_mask(self):
        mask = np.zeros((8, 8), dtype=bool)
        mask[2:6, 2:6] = True
        layer = _mask_to_layer(mask)
        assert np.array_equal(layer[:, :, 3] > 0, mask)


class TestResizeMask:
    def test_preserves_boolean_and_shape(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:8, 2:8] = True
        resized = _resize_mask(mask, (20, 30))
        assert resized.shape == (20, 30)
        assert resized.dtype == bool
        assert resized.any()


class TestBrushColorFallback:
    """レイヤが空でも合成画像から拾える（Gradio 版差の保険）。"""

    def test_recovers_strokes_from_composite(self):
        value = _editor_value()
        composite = value["background"].copy()
        composite[3:8, 3:8] = BRUSH_RGB
        value["composite"] = composite

        mask = _mask_from_editor(value)
        assert mask[3:8, 3:8].all()
        assert mask.sum() == 25

    def test_background_noise_is_not_picked_up(self):
        # 差分方式だとここで全面が前景になる。色一致方式なら 0 のまま。
        value = _editor_value()
        value["composite"] = value["background"] + 3
        assert not _mask_from_editor(value).any()

    def test_layers_take_priority_over_composite(self):
        painted = np.zeros((20, 30), dtype=bool)
        painted[5:10, 5:10] = True
        value = _editor_value(painted=painted)
        # 合成画像側に別の塗りがあってもレイヤを優先する。
        composite = value["background"].copy()
        composite[15:18, 15:18] = BRUSH_RGB
        value["composite"] = composite

        assert np.array_equal(_mask_from_editor(value), painted)

    def test_image_that_already_contains_brush_color(self):
        # 元画像にブラシ色があっても、変化していない画素は拾わない。
        value = _editor_value()
        value["background"][0:4, 0:4] = BRUSH_RGB
        value["composite"] = value["background"].copy()
        assert not _mask_from_editor(value).any()
