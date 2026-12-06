"""Separate box and valid-mask statistics for heterogeneous annotations."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER
from ultralytics.utils.metrics import DetMetrics, box_iou, mask_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.torch_utils import select_device


def greedy_box_matches(iou, scores, threshold=.5):
    """Confidence-ordered, one-to-one prediction -> ground truth assignment."""
    matched = {}
    used = set()
    for pred in scores.argsort(descending=True).tolist():
        for gt in iou[:, pred].argsort(descending=True).tolist():
            if iou[gt, pred] < threshold:
                break
            if gt not in used:
                matched[pred] = gt
                used.add(gt)
                break
    return matched


class CombinedMetrics:
    def __init__(self):
        self.box = DetMetrics(names={0: "bullet_hole"})
        self.mask = DetMetrics(names={0: "bullet_hole"})
        self.speed = {}
        self.results_dict = {}

    @property
    def keys(self):
        return self.box.keys + [k.replace("(B)", "(M)") for k in self.mask.keys]

    def process(self):
        for metric in (self.box, self.mask):
            metric.process(plot=False)
        result = {k: v for k, v in self.box.results_dict.items() if k != "fitness"}
        result.update({k.replace("(B)", "(M)"): v for k, v in self.mask.results_dict.items() if k != "fitness"})
        result["fitness"] = .5*(float(self.box.box.map) + float(self.mask.box.map))
        self.results_dict = result
        return result


class MixedValidator(SegmentationValidator):
    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None, data=None,
                 operating_confidence=.25):
        super().__init__(dataloader, save_dir, args, _callbacks)
        if not 0 <= operating_confidence <= 1:
            raise ValueError("Operating confidence must be in [0, 1].")
        self.operating_confidence = float(operating_confidence)
        self.metrics = CombinedMetrics()
        self.data = data

    @torch.inference_mode()
    def __call__(self, trainer=None, model=None):
        if trainer is not None:
            network = trainer.ema.ema if trainer.ema is not None else trainer.model
            self.device, self.data = trainer.device, trainer.data
            self.args.half = bool(trainer.amp and self.device.type == "cuda")
        else:
            if isinstance(model, (str, Path)):
                network, checkpoint = load_checkpoint(str(model), device="cpu")
                self.checkpoint_info = {
                    "seed": checkpoint.get("train_args", {}).get("seed"),
                    "kind": network.yaml.get("model_kind"),
                    "scale": network.yaml.get("msmt_scale"),
                    "auxiliary_target": hasattr(network.model[-1], "target_head"),
                }
            else:
                network = model
            self.device = select_device(self.args.device)
            self.args.half = bool(self.args.half and self.device.type == "cuda")
        if network is None or self.dataloader is None:
            raise ValueError("A model and manifest dataloader are required.")
        network = network.to(self.device).eval()
        network.half() if self.args.half else network.float()
        self.nc, self.end2end = 1, False
        from ultralytics.utils import ops
        self.process = ops.process_mask_native
        self.metrics = CombinedMetrics()
        loss_sum = torch.zeros(4, device=self.device)
        image_count = hole_count = hit_count = target_count = centroid_count = ignored_count = 0
        count_error = centroid_error = centroid_diagonal = target_iou = 0.
        start = perf_counter()
        for batch in self.dataloader:
            batch = self.preprocess(batch)
            raw = network(batch["img"])
            if trainer is not None:
                loss_sum += network.loss(batch, raw)[1]
            target_logits = raw[2] if len(raw) == 3 else None
            predictions = self.postprocess(raw)
            for i, pred in enumerate(predictions):
                image_count += 1
                index = batch["batch_idx"] == i
                gt_classes = batch["cls"][index, 0]
                gt_boxes = xywh2xyxy(batch["bboxes"][index])*batch["img"].shape[-1]
                gt_masks = batch["masks"][index].float()
                valid = batch["mask_valid"][index].bool()
                iou = box_iou(gt_boxes, pred["bboxes"])
                tp_box = self.match_predictions(pred["cls"], gt_classes, iou).cpu().numpy()
                self.add_stats(self.metrics.box, tp_box, pred["conf"], pred["cls"], gt_classes)
                matches = greedy_box_matches(iou, pred["conf"])
                # Exclude only predictions assigned to box-only GT; duplicate detections remain FP.
                keep = torch.ones(len(pred["conf"]), dtype=torch.bool, device=self.device)
                for prediction_id, gt_id in matches.items():
                    if not valid[gt_id]:
                        keep[prediction_id] = False
                ignored_count += int((~keep).sum())
                predicted_masks = pred["masks"]
                if gt_masks.shape[-2:] != predicted_masks.shape[-2:]:
                    gt_masks = F.interpolate(gt_masks[:, None], size=predicted_masks.shape[-2:], mode="nearest")[:, 0]
                valid_masks = gt_masks[valid]
                pm = predicted_masks[keep]
                miou = mask_iou(valid_masks.flatten(1), pm.flatten(1).float())
                tp_mask = self.match_predictions(pred["cls"][keep], gt_classes[valid], miou).cpu().numpy()
                self.add_stats(self.metrics.mask, tp_mask, pred["conf"][keep], pred["cls"][keep], gt_classes[valid])
                operating = pred["conf"] >= self.operating_confidence
                count_error += abs(int(operating.sum()) - len(gt_classes))
                hole_count += len(gt_classes)
                operating_ids = operating.nonzero(as_tuple=True)[0]
                op_matches = greedy_box_matches(iou[:, operating_ids], pred["conf"][operating_ids])
                hit_count += len(op_matches)
                for local_id, gt_id in op_matches.items():
                    prediction_id = int(operating_ids[local_id])
                    if not valid[gt_id]:
                        continue
                    py, px = predicted_masks[prediction_id].nonzero(as_tuple=True)
                    gy, gx = gt_masks[gt_id].nonzero(as_tuple=True)
                    if not len(px) or not len(gx):
                        continue
                    d = torch.sqrt((px.float().mean()-gx.float().mean()).square() +
                                   (py.float().mean()-gy.float().mean()).square()).item()
                    ratio = batch["ratio_pad"][i][0][0]
                    d /= ratio
                    oh, ow = batch["ori_shape"][i]
                    centroid_error += d
                    centroid_diagonal += 100*d/np.hypot(oh, ow)
                    centroid_count += 1
                if target_logits is not None and batch["target_valid"][i]:
                    truth = batch["target_masks"][i:i+1].bool()
                    predicted_target = F.interpolate(target_logits[i:i+1].float(), size=truth.shape[-2:],
                                                       mode="bilinear", align_corners=False).sigmoid() >= .5
                    union = (truth | predicted_target).sum().item()
                    target_iou += (truth & predicted_target).sum().item()/max(union, 1)
                    target_count += 1
        if not image_count:
            raise ValueError("No evaluation images.")
        result = self.metrics.process()
        result.update({"operating/count_mae": count_error/image_count,
                       f"operating/recall_at_{self.operating_confidence:g}": hit_count/max(hole_count, 1),
                       "operating/centroid_error_px": centroid_error/centroid_count if centroid_count else float("nan"),
                       "operating/centroid_error_diagonal_percent": centroid_diagonal/centroid_count if centroid_count else float("nan"),
                       "auxiliary/target_iou": target_iou/target_count if target_count else float("nan")})
        self.metrics.results_dict = result.copy()
        self.support = {"images": image_count, "hole_boxes": hole_count,
                        "valid_masks": int(self.metrics.mask.nt_per_class.sum()),
                        "mask_predictions_ignored": ignored_count, "target_labelled_images": target_count,
                        "matched_valid_centroids": centroid_count, "evaluation_seconds": perf_counter()-start}
        LOGGER.info(f"Images={image_count}; Box AP50-95={result['metrics/mAP50-95(B)']:.4f}; "
                    f"Mask AP50-95={result['metrics/mAP50-95(M)']:.4f}; Count MAE={count_error/image_count:.4f}")
        if trainer is not None:
            result.update(trainer.label_loss_items(loss_sum/max(len(self.dataloader), 1), prefix="val"))
            network.float()
        return result

    @staticmethod
    def add_stats(metric, tp, scores, predicted_classes, gt_classes):
        metric.update_stats({"tp": tp, "conf": scores.cpu().numpy(), "pred_cls": predicted_classes.cpu().numpy(),
                             "target_cls": gt_classes.cpu().numpy(), "target_img": gt_classes.unique().cpu().numpy()})
