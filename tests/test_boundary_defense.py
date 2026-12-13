import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from boundary_defense.localization import dynamic_selection, locate, relation_map, score_outputs
from boundary_defense.losses import LOSS_NAMES, LossConfig, block_labels, compute_losses
from boundary_defense.model import BoundaryEncoder, ModelConfig, load_model
from boundary_defense.train import EpochMetrics


class BoundaryDefenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_mask_labels(self):
        mask = torch.zeros(1, 1, 32, 32)
        mask[..., :16, :16] = 1
        mask[..., 16, 16] = 1
        torch.testing.assert_close(block_labels(mask), torch.tensor([[[2, 0], [0, 1]]]))

    def test_four_terms_and_gradient_directions(self):
        distances = torch.tensor([[[[0.4, 0.1, 0.3]]]], requires_grad=True)
        recon = torch.full((1, 3, 1, 3), 0.5, requires_grad=True)
        labels = torch.tensor([[[1, 2, 0]]])
        mask = torch.tensor([[[[True, True, False]]]])
        config = LossConfig()
        loss, stats = compute_losses({"clean_dist_grid": distances, "recon": recon},
                                     labels, torch.zeros_like(recon), mask, config)
        meter = EpochMetrics(config)
        meter.add(stats)
        terms = meter.result()
        for name, expected in zip(LOSS_NAMES, (1.6, 0.1, 0.3, 0.75)):
            self.assertAlmostEqual(terms[name], expected, places=6)
        self.assertAlmostEqual(loss.item(), 2.75, places=6)
        loss.backward()
        torch.testing.assert_close(distances.grad, torch.tensor([[[[-1., -1., 1.]]]]))
        self.assertTrue((recon.grad > 0).all())

    def test_absent_classes_and_regions_have_zero_gradient(self):
        for label, covered in ((0, False), (2, True)):
            with self.subTest(label=label):
                distances = torch.full((1, 1, 1, 1), 0.6, requires_grad=True)
                recon = torch.ones(1, 3, 16, 16, requires_grad=True)
                mask = torch.full((1, 1, 16, 16), covered)
                config = LossConfig()
                loss, stats = compute_losses({"clean_dist_grid": distances, "recon": recon},
                                             block_labels(mask), torch.zeros_like(recon), mask, config)
                meter = EpochMetrics(config)
                meter.add(stats)
                terms = meter.result()
                self.assertEqual(terms["boundary_reference"], 0)
                self.assertEqual(terms["patch_reference"], 0)
                self.assertEqual(terms["background_mse_pixels" if covered else "patch_l1_pixels"], 0)
                loss.backward()
                self.assertTrue(torch.isfinite(distances.grad).all())
                self.assertTrue(torch.isfinite(recon.grad).all())

    def test_epoch_reduction_uses_valid_images_and_actual_pixel_counts(self):
        distances = torch.tensor([[[[0.5, 0.1]]], [[[0.9, 0.3]]]])
        labels = torch.tensor([[[1, 2]], [[0, 1]]])
        clean = torch.zeros(2, 3, 2, 2)
        recon = torch.tensor([0.5, 0.2]).reshape(2, 1, 1, 1).expand_as(clean)
        mask = torch.tensor([[[[True, True], [True, False]]], [[[False, False], [False, False]]]])
        config = LossConfig()
        joint, _ = compute_losses({"clean_dist_grid": distances, "recon": recon}, labels, clean, mask, config)
        meter = EpochMetrics(config)
        for i in range(2):
            _, stats = compute_losses({"clean_dist_grid": distances[i:i+1], "recon": recon[i:i+1]},
                                      labels[i:i+1], clean[i:i+1], mask[i:i+1], config)
            meter.add(stats)
        self.assertAlmostEqual(meter.result()["loss"], joint.item(), places=6)

    def test_reconstruction_updates_shared_encoder_and_decoder(self):
        torch.manual_seed(17)
        model = BoundaryEncoder(ModelConfig(base_channels=2, token_dim=8)).eval()
        raw = torch.rand(2, 3, 32, 48)
        clean = torch.rand_like(raw)
        mask = torch.zeros(2, 1, 32, 48)
        mask[..., 8:26, 8:42] = 1
        outputs = model(raw, reconstruct=True)
        self.assertEqual(outputs["recon"].shape, raw.shape)
        loss, _ = compute_losses(outputs, block_labels(mask), clean, mask, LossConfig())
        loss.backward()
        for weight in (model.stem[0].conv.weight, model.out_head[0].weight, model.clean_reference):
            self.assertGreater(weight.grad.abs().sum().item(), 0)

    def test_dynamic_spacing_strict_count_and_grid_caps(self):
        scores = torch.zeros(1, 1, 16, 16)
        scores.flatten()[:8] = 1
        scores.flatten()[8] = 0.5
        self.assertEqual(dynamic_selection(scores)["offset"], 2)
        scores.flatten()[8] = 0.51
        self.assertEqual(dynamic_selection(scores)["offset"], 3)
        for h, w, expected in ((1, 400, 25), (400, 1, 25), (2, 30, 1), (1, 1, 1)):
            with self.subTest(h=h, w=w):
                self.assertEqual(dynamic_selection(torch.ones(1, 1, h, w))["offset"], expected)

    def test_fusion_uses_each_images_selected_offset(self):
        scores = torch.zeros(2, 1, 8, 8)
        scores[0, 0, :2] = 1
        scores[1, 0, :4] = 1
        tokens = torch.Generator().manual_seed(17)
        grid = torch.rand(2, 4, 8, 8, generator=tokens)
        maps, selections = score_outputs({"clean_dist_grid": scores, "token_grid": grid})
        self.assertEqual([selection["offset"] for selection in selections], [3, 5])
        torch.testing.assert_close(maps["dynamic_relation_raw"][0:1], relation_map(grid[0:1], 3))
        self.assertFalse(torch.equal(maps["dynamic_relation_raw"][0], maps["fixed_relation_raw"][0]))
        torch.testing.assert_close(maps["prediction"], maps["fused_normalized"] >= 0.5)

    def test_locate_skips_decoder_and_crops_original_resolution(self):
        model = BoundaryEncoder(ModelConfig(base_channels=2, token_dim=8)).eval()
        with patch.object(model, "forward", wraps=model.forward) as encode, patch.object(model, "decode") as decode:
            for height, width in ((1, 1), (1, 47), (33, 49)):
                result = locate(model, torch.rand(1, 3, height, width))
                self.assertEqual(tuple(result["pixel_mask"].shape), (1, 1, height, width))
            self.assertEqual(encode.call_count, 3)
            decode.assert_not_called()

    def test_old_checkpoint_gets_version_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.pt"
            torch.save({"model_config": {"model_version": "boundary_encoder_v1"}}, path)
            with self.assertRaisesRegex(ValueError, "Unsupported checkpoint version"):
                load_model(path)

    def test_cli_train_verify_and_localize(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(17)
            annotations = root / "clean/annotations"
            annotations.mkdir(parents=True)
            for split, count in (("train2017", 3), ("val2017", 2)):
                images = root / "clean/images" / split
                images.mkdir(parents=True)
                entries = []
                for index in range(count):
                    name = f"image-{index}.png"
                    entries.append({"file_name": name})
                    pixels = rng.integers(0, 256, (65, 67, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(images / name)
                (annotations / f"instances_{split}.json").write_text(json.dumps({"images": entries}))
            (root / "patches").mkdir()
            Image.fromarray(rng.integers(0, 256, (30, 30, 3), dtype=np.uint8)).save(root / "patches/patch.png")
            self.run_cli("train", "--clean-coco-root", "clean", "--patch-dir", "patches", "--output", "run",
                         "--epochs", "1", "--device", "cpu", "--workers", "0", "--img-size", "64",
                         "--base-channels", "2", "--token-dim", "8", "--batch-size", "2", cwd=root)
            self.run_cli("verify", "run", cwd=root)
            self.run_cli("localization", "--weights", "run/weights/best.pt", "--device", "cpu",
                         "--input", "clean/images/val2017/image-0.png", "--output", "masks", cwd=root)
            with Image.open(root / "masks/image-0.png/mask.png") as mask:
                self.assertEqual(mask.size, (67, 65))
            with np.load(root / "masks/image-0.png/scores.npz", allow_pickle=False) as saved:
                self.assertEqual(saved["pixel_mask"].shape, (65, 67))
                self.assertIn("offset", saved)

    def run_cli(self, module, *options, cwd):
        result = subprocess.run([sys.executable, "-m", "boundary_defense." + module, *options],
                                cwd=cwd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
