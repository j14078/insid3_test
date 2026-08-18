"""入力画像のサイズ合わせ（16 の倍数へ切り上げ）のテスト。"""

from __future__ import annotations

import numpy as np
import pytest

from insid3_labeler.config import PATCH_SIZE, AppConfig, fit_to_patch_grid


class TestFitToPatchGrid:
    def test_sides_are_multiples_of_the_patch_size(self):
        for height, width in [(377, 500), (1080, 1920), (33, 17), (999, 1001)]:
            h, w = fit_to_patch_grid(height, width, budget=768)
            assert h % PATCH_SIZE == 0
            assert w % PATCH_SIZE == 0

    def test_rounds_up_never_down(self):
        # 切り下げると端の 1 行 1 列が消え、画像の縁にある欠陥が落ちる。
        h, w = fit_to_patch_grid(100, 100, budget=100)
        assert (h, w) == (112, 112)

    def test_keeps_aspect_ratio_within_one_patch(self):
        h, w = fit_to_patch_grid(377, 500, budget=768)
        assert w == 768  # 長辺が budget

        # 切り上げのぶんだけ比がずれるが、ずれは 1 パッチ未満。
        ideal = 377 * (768 / 500)
        assert 0 <= h - ideal < PATCH_SIZE

    def test_long_side_matches_budget(self):
        assert max(fit_to_patch_grid(1080, 1920, budget=768)) == 768
        assert max(fit_to_patch_grid(1920, 1080, budget=768)) == 768

    def test_square_mode_matches_upstream(self):
        # upstream は縦横比を無視して正方形に潰す。論文の数値と比べるとき用。
        assert fit_to_patch_grid(377, 500, budget=768, mode="square") == (768, 768)

    def test_small_images_are_scaled_up(self):
        # 小さい画像をそのまま入れると格子が粗すぎて、輪郭の粗いマスクしか作れない。
        h, w = fit_to_patch_grid(50, 40, budget=768)
        assert h == 768
        assert w >= 608

    def test_extreme_aspect_ratio(self):
        h, w = fit_to_patch_grid(40, 2000, budget=768)
        assert w == 768
        assert h == PATCH_SIZE  # 最低 1 パッチは残る

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError, match="画像サイズ"):
            fit_to_patch_grid(0, 100, budget=768)
        with pytest.raises(ValueError, match="リサイズ方式"):
            fit_to_patch_grid(10, 10, budget=768, mode="stretch")


class TestEngineUsesTheSizing:
    def _config(self, tmp_path, **kwargs) -> AppConfig:
        return AppConfig(
            images_dir=tmp_path, project_dir=tmp_path / "p", backend="mock", **kwargs
        )

    def test_mock_feature_grid_follows_aspect(self, tmp_path):
        from insid3_labeler.engines.mock_engine import MockEngine

        engine = MockEngine(self._config(tmp_path, image_size=768))
        image = np.random.default_rng(0).integers(
            0, 255, (300, 600, 3), dtype=np.uint8
        )
        features = engine.patch_features(image)

        # 600x300 は 2:1。長辺 768 -> 768x384 -> 格子 48x24。
        assert features.shape[:2] == (24, 48)

    def test_square_mode_gives_a_square_grid(self, tmp_path):
        from insid3_labeler.engines.mock_engine import MockEngine

        engine = MockEngine(self._config(tmp_path, image_size=768, resize_mode="square"))
        image = np.random.default_rng(0).integers(
            0, 255, (300, 600, 3), dtype=np.uint8
        )
        assert engine.patch_features(image).shape[:2] == (48, 48)

    def test_insid3_engine_reports_the_input_size(self, tmp_path):
        from insid3_labeler.engines.insid3_engine import Insid3Engine

        # 重みが無くてもサイズ計算だけは走る（モデルを作らない）。
        engine = Insid3Engine(self._config(tmp_path, image_size=768))
        image = np.zeros((377, 500, 3), dtype=np.uint8)
        height, width = engine.input_size(image)

        assert (height % PATCH_SIZE, width % PATCH_SIZE) == (0, 0)
        assert width == 768


class TestNonSquareImagesFlowThrough:
    def test_predict_returns_a_mask_of_the_original_shape(self, tmp_path):
        """縦横比が違う画像でも、マスクは元画像と同じ形で返る。"""
        from insid3_labeler.engines.mock_engine import MockEngine

        engine = MockEngine(
            AppConfig(images_dir=tmp_path, project_dir=tmp_path / "p", backend="mock")
        )
        image = np.full((200, 460, 3), 120, dtype=np.uint8)
        image[80:120, 200:260] = (230, 40, 40)
        mask = np.zeros((200, 460), dtype=bool)
        mask[80:120, 200:260] = True

        predicted = engine.predict(image, [(image, mask)])
        assert predicted.shape == (200, 460)
        assert predicted.dtype == bool

    def test_click_selection_maps_back_to_original_coordinates(self, tmp_path):
        """特徴格子が長方形でも、クリック座標が正しい位置に対応する。"""
        from insid3_labeler.engines.mock_engine import MockEngine
        from insid3_labeler.regions import RegionPicker

        config = AppConfig(
            images_dir=tmp_path, project_dir=tmp_path / "p", backend="mock"
        )
        picker = RegionPicker(MockEngine(config), config)

        # 横長の画像。右寄りに対象を置く。
        image = np.full((200, 460, 3), 120, dtype=np.uint8)
        image[80:120, 340:400] = (230, 40, 40)

        selected = picker.region_at("k", image, x=370, y=100)
        assert selected[100, 370]
        # 正方形に潰す実装だと座標がずれて左側を拾ってしまう。
        assert not selected[100, 60]


class TestRectangularInputThroughUpstream:
    """長方形入力が upstream の predict_mask を通ることを、ダミーの
    エンコーダで確かめる。

    DINOv3 の重みは無いが、**危ないのは upstream 側のテンソル形状の扱い**
    （参照と対象の cat、マスクのダウンサンプル、位置デバイアス、
    マスクの復元）なので、そこは重み無しでも押さえられる。
    """

    def _fake_encoder(self, channels: int = 32):
        import torch.nn as nn
        import torch.nn.functional as F
        from insid3_labeler.config import PATCH_SIZE

        class FakeEncoder(nn.Module):
            """画像をパッチ平均に潰しただけの「特徴」を返すエンコーダ。

            DINOv3 と同じ (B, C, H/16, W/16) の形を返すので、
            形状まわりの検証にはこれで足りる。
            """

            def get_intermediate_layers(self, x, n=1, reshape=True):
                pooled = F.avg_pool2d(x, PATCH_SIZE)
                repeats = channels // pooled.shape[1] + 1
                return [pooled.repeat(1, repeats, 1, 1)[:, :channels]]

        return FakeEncoder()

    def _engine(self, tmp_path, size, mode="aspect"):
        import sys

        sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
        from models.insid3 import INSID3
        from insid3_labeler.engines.insid3_engine import Insid3Engine

        config = AppConfig(
            images_dir=tmp_path,
            project_dir=tmp_path / "p",
            backend="insid3",
            image_size=size,
            resize_mode=mode,
            # チャンネル数 32 に対して基底を全部取ると、デバイアスで
            # 特徴が丸ごと消える。実運用の比率（768 中 500）に近づける。
            svd_components=8,
        )
        engine = Insid3Engine(config)
        engine._model = INSID3(
            encoder=self._fake_encoder(),
            image_size=size,
            svd_components=8,
            tau=config.tau,
            merge_threshold=config.merge_threshold,
            mask_refiner="bilinear",
            resize_to_orig_size=False,
            device="cpu",
        )
        return engine

    def _scene(self, height, width):
        image = np.full((height, width, 3), 110, dtype=np.uint8)
        top, bottom = height // 3, height // 3 * 2
        left, right = width // 2, width // 2 + width // 6
        image[top:bottom, left:right] = (235, 45, 45)

        mask = np.zeros((height, width), dtype=bool)
        mask[top:bottom, left:right] = True
        return image, mask

    def test_wide_image_round_trips(self, tmp_path):
        engine = self._engine(tmp_path, size=128)
        image, mask = self._scene(180, 420)

        predicted = engine.predict(image, [(image, mask)])

        # 元画像と同じ形で返る（RLE がここでずれると壊れる）。
        assert predicted.shape == (180, 420)
        assert predicted.dtype == bool

    def test_tall_image_round_trips(self, tmp_path):
        engine = self._engine(tmp_path, size=128)
        image, mask = self._scene(420, 180)
        assert engine.predict(image, [(image, mask)]).shape == (420, 180)

    def test_reference_of_a_different_size_is_accepted(self, tmp_path):
        # 参照と対象は predict_mask の中で cat されるので、
        # 大きさが違うと落ちる。engine 側でそろえていることの確認。
        engine = self._engine(tmp_path, size=128)
        target, _ = self._scene(180, 420)
        ref_image, ref_mask = self._scene(90, 210)

        assert engine.predict(target, [(ref_image, ref_mask)]).shape == (180, 420)

    def test_multi_shot(self, tmp_path):
        engine = self._engine(tmp_path, size=128)
        target, mask = self._scene(180, 420)
        other, other_mask = self._scene(200, 400)

        predicted = engine.predict(target, [(target, mask), (other, other_mask)])
        assert predicted.shape == (180, 420)

    def test_positional_basis_is_rebuilt_per_input_size(self, tmp_path):
        engine = self._engine(tmp_path, size=128)

        engine.predict(*self._basis_case(180, 420))
        first = engine._basis_size
        engine.predict(*self._basis_case(420, 180))
        second = engine._basis_size

        # 格子の形が変われば位置成分も変わる。使い回すと
        # 「取り除きたい方向」とずれたものを落とすことになる。
        assert first is not None and second is not None
        assert first != second

    def _basis_case(self, height, width):
        image, mask = self._scene(height, width)
        return image, [(image, mask)]
