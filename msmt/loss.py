"""Valid-instance losses using Ultralytics assignment, CIoU, BCE and DFL primitives."""
import torch
from torch.nn import functional as F
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import crop_mask
from ultralytics.utils.tal import make_anchors


def region_dice(probability, truth, eps=1e-6):
    p, t = probability.flatten(1), truth.flatten(1)
    return 1 - (2 * (p*t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)


def sobel_dice(probability, truth, band=1):
    """Dice distance between Sobel magnitudes, restricted to a GT-edge neighborhood."""
    kx = probability.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])[None, None]
    def edges(v):
        v = v[:, None]
        gx, gy = F.conv2d(v, kx, padding=1), F.conv2d(v, kx.transpose(2, 3), padding=1)
        return ((torch.sqrt(gx.square() + gy.square() + 1e-6) - 0.001) / 4).clamp(0, 1)[:, 0]
    pe, te = edges(probability), edges(truth)
    support = F.max_pool2d((te > 1e-6).float()[:, None], 2*band+1, stride=1, padding=band)[:, 0]
    pe, te = (pe*support).flatten(1), (te*support).flatten(1)
    # Sobel magnitudes are continuous; squared norms give zero distance for identical edges.
    return 1 - (2*(pe*te).sum(1) + 1e-6)/(pe.square().sum(1) + te.square().sum(1) + 1e-6)


class MixedSupervisionLoss(v8DetectionLoss):
    def __init__(self, model, method=True):
        super().__init__(model)
        self.method = method
        self.head = model.model[-1]
        self.settings = getattr(self.head, "settings", {})

    def __call__(self, predictions, batch):
        if isinstance(predictions[0], list):
            feats, coefficients, proto = predictions[:3]
            target_logits = predictions[3] if len(predictions) == 4 else None
        else:
            feats, coefficients, proto = predictions[1]
            target_logits = predictions[2] if len(predictions) == 3 else None
        bs = proto.shape[0]
        distributions, scores = torch.cat([f.view(bs, self.no, -1) for f in feats], 2).split(
            (self.reg_max*4, self.nc), 1)
        distributions, scores = distributions.permute(0, 2, 1).contiguous(), scores.permute(0, 2, 1).contiguous()
        coefficients = coefficients.permute(0, 2, 1).contiguous()
        size = torch.tensor(feats[0].shape[-2:], device=scores.device, dtype=scores.dtype) * self.stride[0]
        anchors, strides = make_anchors(feats, self.stride, 0.5)
        idx = batch["batch_idx"].view(-1, 1)
        targets = torch.cat((idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, bs, scale_tensor=size[[1, 0, 1, 0]])
        gt_classes, gt_boxes = targets.split((1, 4), 2)
        pred_boxes = self.bbox_decode(anchors, distributions)
        _, assigned_boxes, assigned_scores, foreground, gt_indices = self.assigner(
            scores.detach().sigmoid(), (pred_boxes.detach()*strides).to(gt_boxes.dtype), anchors*strides,
            gt_classes, gt_boxes, gt_boxes.sum(2, keepdim=True).gt(0))
        score_sum = assigned_scores.sum().clamp_min(1)
        cls_loss = self.bce(scores, assigned_scores.to(scores.dtype)).sum()/score_sum
        zero = distributions.sum()*0
        box_loss, dfl_loss = zero, zero
        if foreground.any():
            box_loss, dfl_loss = self.bbox_loss(distributions, pred_boxes, anchors, assigned_boxes/strides,
                                               assigned_scores, score_sum, foreground)
        det = self.hyp.box*box_loss + self.hyp.cls*cls_loss + self.hyp.dfl*dfl_loss
        mask, mask_active = self.mask_loss(proto, coefficients, foreground, gt_indices, assigned_boxes, batch, size)
        target_loss, target_active = self.target_loss(target_logits, batch)
        if self.method:
            s = self.head.log_variances.clamp(-self.settings.get("log_variance_limit", 4.),
                                              self.settings.get("log_variance_limit", 4.))
            tasks = (det, mask, self.settings.get("target_weight", 1.)*target_loss)
            active = (True, mask_active, target_active)
            total = sum(torch.exp(-s[i])*v + s[i] for i, v in enumerate(tasks) if active[i])
            # Keep an explicit zero path for an absent task without its uncertainty regularizer.
            total = total + mask*0 + target_loss*0
        else:
            total = det + self.hyp.box*mask + self.settings.get("target_weight", 1.)*target_loss
        return total*bs, torch.stack((det, mask, target_loss, total)).detach()

    def mask_loss(self, proto, coeff, fg, gt_idx, assigned_boxes, batch, image_size):
        # Never construct a rectangular mask for a box-only hole.
        masks = batch["masks"].float()
        if masks.shape[-2:] != proto.shape[-2:]:
            masks = F.interpolate(masks[:, None], size=proto.shape[-2:], mode="nearest")[:, 0]
        valid_flags = batch["mask_valid"].bool()
        if len(valid_flags):
            valid_flags = valid_flags & masks.flatten(1).any(1)
        zero = proto.sum()*0 + coeff.sum()*0
        instance_losses = []
        h, w = proto.shape[-2:]
        multiplier = proto.new_tensor([w, h, w, h]) / image_size[[1, 0, 1, 0]]
        chunk = int(self.settings.get("mask_chunk", 16))
        for i in range(proto.shape[0]):
            local = batch["batch_idx"] == i
            local_valid, local_masks = valid_flags[local], masks[local]
            selected = fg[i].nonzero(as_tuple=True)[0]
            if not len(selected):
                continue
            selected = selected[local_valid[gt_idx[i, selected]]]
            if not len(selected):
                continue
            all_values, all_indices = [], []
            for ids in selected.split(chunk):
                gi = gt_idx[i, ids]
                gt = local_masks[gi].float()
                logits = torch.einsum("in,nhw->ihw", coeff[i, ids].float(), proto[i].float())
                boxes = assigned_boxes[i, ids].float()*multiplier
                roi = crop_mask(torch.ones_like(gt), boxes)
                bce = (F.binary_cross_entropy_with_logits(logits, gt, reduction="none")*roi).sum((1, 2))
                values = bce/roi.sum((1, 2)).clamp_min(1)
                if self.method:
                    probability = logits.sigmoid()*roi
                    truth = gt*roi
                    values = values + self.settings.get("dice_weight", 1.)*region_dice(probability, truth)
                    values = values + self.settings.get("boundary_weight", .25)*sobel_dice(
                        probability, truth, int(self.settings.get("boundary_band", 1)))
                all_values.append(values)
                all_indices.append(gi)
            values, indices = torch.cat(all_values), torch.cat(all_indices)
            # One unit per matched valid instance, even if several anchors were assigned to it.
            for gi in indices.unique():
                instance_losses.append(values[indices == gi].mean())
        if not instance_losses:
            return zero, False
        return torch.stack(instance_losses).mean() + zero, True

    def target_loss(self, logits, batch):
        if logits is None:
            return batch["img"].float().sum()*0, False
        valid = batch["target_valid"].bool()
        if not valid.any():
            return logits.sum()*0, False
        truth = F.interpolate(batch["target_masks"].float(), size=logits.shape[-2:], mode="nearest")[valid]
        pred = logits[valid].float()
        bce = F.binary_cross_entropy_with_logits(pred, truth, reduction="none").flatten(1).mean(1)
        dice = region_dice(pred.sigmoid(), truth)
        return (bce + dice).mean(), True
