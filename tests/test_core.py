"""CPU checks of supervision eligibility, architecture, gradients and source-group isolation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
import torch
from ultralytics.cfg import get_cfg

from msmt.data import ManifestDataset, load_data_config
from msmt.loss import sobel_dice
from msmt.model import BaselineModel, MSMTModel
from msmt.validator import MixedValidator, greedy_box_matches
from prepare_data import parse_label


def write_fixture(root):
    """Artificial unit-test images; these are never manuscript experiments."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config = {"path": ".", "dataset": "synthetic_unit_test_fixture"}
    for split, count in (("train", 2), ("val", 1), ("test", 1)):
        rows = []
        for i in range(count):
            name = f"{split}_{i}"
            im = Image.new("RGB", (96, 80), (190, 190, 190))
            draw = ImageDraw.Draw(im)
            draw.rectangle((8, 6, 88, 74), fill=(225, 222, 214))
            draw.rectangle((28, 24, 46, 40), fill=(18, 18, 18))
            draw.rectangle((60, 44, 74, 58), fill=(35, 35, 35))
            im.save(root/f"{name}.png")
            objects = [{"semantic_class": "bullet_hole", "detection_valid": True, "mask_valid": True,
                        "bbox_xyxy_norm": [28/96, 24/80, 46/96, 40/80],
                        "polygon_xy_norm": [[28/96,24/80],[46/96,24/80],[46/96,40/80],[28/96,40/80]]},
                       {"semantic_class": "bullet_hole", "detection_valid": True, "mask_valid": False,
                        "bbox_xyxy_norm": [60/96, 44/80, 74/96, 58/80], "polygon_xy_norm": None}]
            if i == 0:
                objects.append({"semantic_class": "target", "detection_valid": False, "mask_valid": False,
                                "bbox_xyxy_norm": [8/96, 6/80, 88/96, 74/80],
                                "polygon_xy_norm": [[8/96,6/80],[88/96,6/80],[88/96,74/80],[8/96,74/80]]})
            rows.append({"image": f"{name}.png", "width": 96, "height": 80, "source_key": name, "objects": objects})
        path = root/f"{split}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows)+"\n", encoding="utf-8")
        config[split] = path.name
    (root/"dataset.json").write_text(json.dumps(config), encoding="utf-8")
    return root/"dataset.json"


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        write_fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def batch(self):
        ds = ManifestDataset(self.root/"train.jsonl", self.root, imgsz=64)
        batch = ds.collate_fn([ds[0], ds[1]])
        batch["img"] = batch["img"].float()/255
        return batch

    def test_boxes_are_not_masks_and_missing_targets_stay_missing(self):
        batch = self.batch()
        self.assertEqual(batch["mask_valid"].tolist(), [True, False, True, False])
        self.assertEqual(batch["target_valid"].tolist(), [True, False])
        self.assertEqual(int(batch["masks"][1].sum()), 0)
        self.assertEqual(int(batch["target_masks"][1].sum()), 0)
        self.assertEqual(len(batch["bboxes"]), 4)

    def test_geometry_and_annotations_move_together(self):
        hyp = get_cfg(overrides=dict(degrees=0., translate=0., scale=0., fliplr=1., hsv_h=0., hsv_s=0., hsv_v=0.))
        normal = ManifestDataset(self.root/"train.jsonl", self.root, 64)[0]
        flipped = ManifestDataset(self.root/"train.jsonl", self.root, 64, True, hyp)[0]
        torch.testing.assert_close(flipped["bboxes"][:, 0], 1-normal["bboxes"][:, 0])
        m = flipped["masks"][0]
        y, x = m.nonzero(as_tuple=True)
        # Dark hole should remain in the mask region after horizontal reflection.
        sampled = flipped["img"][:, y*4, x*4].float().mean()
        self.assertLess(float(sampled), 120.)

    def test_source_group_leakage_is_rejected(self):
        rows = (self.root/"val.jsonl").read_text()
        (self.root/"val.jsonl").write_text(rows.replace('"val_0"', '"train_0"'), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_data_config(self.root/"dataset.json", training=True)

    def test_complete_model_backward_and_strides(self):
        model = MSMTModel("n")
        model.args = get_cfg(overrides=dict(overlap_mask=False))
        batch = self.batch()
        loss, items = model(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(items[1]), 0)
        self.assertGreater(float(items[2]), 0)
        loss.backward()
        head = model.model[-1]
        self.assertEqual(head.stride.tolist(), [4., 8., 16., 32.])
        self.assertGreater(float(head.alpha_logit.grad.abs()), 0.)
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in head.target_head.parameters()))
        self.assertTrue(torch.isfinite(head.log_variances.grad).all())
        self.assertGreater(float(head.neck.ca2.reduce[0].weight.grad.abs().sum()), 0.)

    def test_baseline_target_is_supervised_but_does_not_gate_hole_outputs(self):
        model = BaselineModel("n")
        model.args = get_cfg(overrides=dict(overlap_mask=False))
        batch = self.batch()
        loss, items = model(batch)
        self.assertGreater(float(items[2]), 0.)
        loss.backward()
        head = model.model[-1]
        self.assertEqual(head.stride.tolist(), [8., 16., 32.])
        self.assertEqual(head.i, 23)
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in head.target_head.parameters()))
        self.assertFalse(hasattr(head, "alpha_logit"))
        model.eval()
        with torch.no_grad():
            before = model(batch["img"])
            head.target_head.output[-1].bias.add_(3.)
            after = model(batch["img"])
        torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)
        torch.testing.assert_close(before[1][2], after[1][2], rtol=0, atol=0)
        self.assertFalse(torch.equal(before[2], after[2]))

    def test_baseline_missing_target_labels_do_not_create_target_gradients(self):
        model = BaselineModel("n")
        model.args = get_cfg(overrides=dict(overlap_mask=False))
        batch = self.batch()
        batch["target_valid"].zero_()
        loss, items = model(batch)
        loss.backward()
        self.assertEqual(float(items[2]), 0.)
        for param in model.model[-1].target_head.parameters():
            self.assertTrue(param.grad is None or float(param.grad.abs().sum()) == 0.)

    def test_frozen_target_batchnorm_statistics_do_not_drift(self):
        for cls in (BaselineModel, MSMTModel):
            model = cls("n", settings={"freeze_target": True, "detach_target": True}).train()
            target = model.model[-1].target_head
            state = {k: v.clone() for k, v in target.state_dict().items()}
            with torch.no_grad():
                model(self.batch()["img"])
            for key, value in target.state_dict().items():
                torch.testing.assert_close(value, state[key], rtol=0, atol=0)

    def test_auxiliary_baseline_checkpoint_roundtrip(self):
        model = BaselineModel("n").eval()
        inputs = self.batch()["img"]
        path = self.root/"baseline.pt"
        with torch.no_grad():
            before = model(inputs)
            torch.save({"model": model}, path)
            restored = torch.load(path, map_location="cpu", weights_only=False)["model"]
            after = restored(inputs)
        torch.testing.assert_close(before[0], after[0])
        torch.testing.assert_close(before[2], after[2])

    def test_absent_supervision_excludes_regularizers_and_mask_gradients(self):
        model = MSMTModel("n")
        model.args = get_cfg(overrides=dict(overlap_mask=False))
        batch = self.batch()
        batch["mask_valid"].zero_()
        batch["target_valid"].zero_()
        loss, items = model(batch)
        loss.backward()
        self.assertEqual(float(items[1]), 0.)
        self.assertEqual(float(items[2]), 0.)
        head = model.model[-1]
        torch.testing.assert_close(head.log_variances.grad[1:], torch.zeros(2))
        self.assertEqual(float(head.proto[-1].weight.grad.abs().sum()), 0.)

    def test_sobel_distinguishes_shifted_edges(self):
        truth = torch.zeros(1, 24, 24)
        truth[:, 7:16, 7:16] = 1
        exact = sobel_dice(truth, truth)
        shifted = sobel_dice(torch.roll(truth, shifts=3, dims=2), truth)
        self.assertLess(float(exact), .001)
        self.assertGreater(float(shifted), float(exact)+.1)

    def test_ignore_matching_is_one_to_one(self):
        matches = greedy_box_matches(torch.tensor([[.9, .8, .1], [.1, .2, .9]]), torch.tensor([.9,.8,.7]))
        self.assertEqual(matches, {0: 0, 2: 1})

    def test_parser_preserves_box_only_eligibility(self):
        objects = parse_label("1 0.5 0.5 0.2 0.2\n11 0 0 1 0 1 1 0 1", "projectile")
        self.assertTrue(objects[0]["detection_valid"])
        self.assertFalse(objects[0]["mask_valid"])
        self.assertIsNotNone(objects[1]["polygon_xy_norm"])

    def test_valid_mask_ap_uses_its_own_denominator(self):
        from ultralytics.utils.ops import xywh2xyxy
        ds = ManifestDataset(self.root/"val.jsonl", self.root, 64, mask_ratio=1)
        batch = ds.collate_fn([ds[0]])
        boxes = xywh2xyxy(batch["bboxes"])*64
        predicted_masks = batch["masks"].clone()
        predicted_masks[1, 30:40, 40:50] = 1  # predicted mask, not a fabricated ground-truth mask
        pred = {"bboxes": boxes, "cls": torch.zeros(2), "conf": torch.tensor([.9, .8]), "masks": predicted_masks}
        class FixedNetwork(torch.nn.Module):
            def forward(self, images):
                return (None, None)
        validator = MixedValidator([batch], self.root, args=dict(device="cpu", imgsz=64, conf=.001,
                                   iou=.6, overlap_mask=False, plots=False))
        validator.postprocess = lambda raw: [pred]
        result = validator(model=FixedNetwork())
        self.assertEqual(validator.support["hole_boxes"], 2)
        self.assertEqual(validator.support["valid_masks"], 1)
        self.assertEqual(validator.support["mask_predictions_ignored"], 1)
        self.assertGreater(result["metrics/mAP50-95(B)"], .99)
        self.assertGreater(result["metrics/mAP50-95(M)"], .99)
        self.assertEqual(result["operating/count_mae"], 0.)
        self.assertEqual(result["operating/centroid_error_px"], 0.)

    def test_target_iou_uses_only_images_with_target_annotations(self):
        ds = ManifestDataset(self.root/"train.jsonl", self.root, 64, mask_ratio=1)
        batch = ds.collate_fn([ds[0], ds[1]])
        logits = batch["target_masks"].float()*20-10
        logits[1].fill_(10)  # no Target GT for this image; it must not affect IoU.
        class FixedNetwork(torch.nn.Module):
            def forward(self, images):
                return None, None, logits
        empty = {"bboxes": torch.zeros(0, 4), "cls": torch.zeros(0), "conf": torch.zeros(0),
                 "masks": torch.zeros(0, 64, 64)}
        validator = MixedValidator([batch], self.root, args=dict(device="cpu", imgsz=64, conf=.001,
                                   iou=.6, overlap_mask=False, plots=False))
        validator.postprocess = lambda raw: [empty, empty]
        result = validator(model=FixedNetwork())
        self.assertEqual(validator.support["target_labelled_images"], 1)
        self.assertEqual(result["auxiliary/target_iou"], 1.)

    def test_background_batch_has_finite_loss(self):
        model = MSMTModel("n")
        model.args = get_cfg(overrides=dict(overlap_mask=False))
        batch = self.batch()
        for key in ("cls", "bboxes", "mask_valid", "masks", "batch_idx"):
            batch[key] = batch[key][:0]
        batch["target_valid"].zero_()
        loss, items = model(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(items[1]), 0.)
        loss.backward()


if __name__ == "__main__":
    unittest.main()
