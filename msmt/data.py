"""Loss-aware JSONL data with synchronized image / box / polygon transforms."""
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from ultralytics.data.augment import RandomHSV

from .partitions import validate_counts


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_data_config(path, training=False):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    root = (path.parent / data.get("path", ".")).resolve()
    result = {**data, "path": str(root), "names": {0: "bullet_hole"}, "nc": 1, "channels": 3,
              "config_file": str(path)}
    for split in ("train", "val", "test"):
        value = data.get(split)
        result[split] = str((root/value).resolve()) if value else None
        if result[split] and not Path(result[split]).is_file():
            raise FileNotFoundError(f"Missing {split} manifest: {result[split]}")
    if training and (not result["train"] or not result["val"]):
        raise ValueError("Training requires explicit, separate train and val manifests; test is never a fallback.")
    groups, images, partitions = {}, {}, {}
    for split in ("train", "val", "test"):
        if not result[split]:
            continue
        rows = read_manifest(result[split])
        if not rows:
            raise ValueError(f"Empty {split} manifest")
        partitions[split] = rows
        groups[split] = {r["source_key"] for r in rows}
        images[split] = {str((root/r["image"]).resolve()).casefold() for r in rows}
        if len(images[split]) != len(rows):
            raise ValueError(f"Repeated image paths in {split} manifest.")
    for i, a in enumerate(groups):
        for b in list(groups)[i+1:]:
            if groups[a] & groups[b] or images[a] & images[b]:
                raise ValueError(f"Source groups/images overlap between {a} and {b}.")
    if data.get("expected_counts"):
        validate_counts(partitions, data["expected_counts"])
    return result


def transform_points(points, matrix):
    points = np.asarray(points, np.float32).reshape(-1, 2)
    return np.column_stack((points, np.ones(len(points), np.float32))) @ matrix[:2].T


class ManifestDataset(Dataset):
    rect, mosaic = False, False

    def __init__(self, manifest, root, imgsz=640, augment=False, hyp=None, mask_ratio=4):
        self.rows = read_manifest(manifest)
        self.root, self.imgsz = Path(root), int(imgsz)
        self.augment, self.hyp = augment, hyp
        self.mask_ratio = int(mask_ratio)
        self.labels = []
        for row in self.rows:
            holes = [o for o in row["objects"] if o["semantic_class"] == "bullet_hole" and o.get("detection_valid", True)]
            boxes = np.asarray([o["bbox_xyxy_norm"] for o in holes], np.float32).reshape(-1, 4)
            xywh = boxes.copy()
            xywh[:, :2] = (boxes[:, :2] + boxes[:, 2:])/2
            xywh[:, 2:] = boxes[:, 2:] - boxes[:, :2]
            self.labels.append({"cls": np.zeros((len(holes), 1), np.float32), "bboxes": xywh})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = (self.root/row["image"]).resolve()
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {image_path}")
        height, width = image.shape[:2]
        if (width, height) != (row["width"], row["height"]):
            raise ValueError(f"Image dimensions disagree with manifest: {image_path}")
        s = self.imgsz
        ratio = min(s/width, s/height)
        pad_x, pad_y = (s-width*ratio)/2, (s-height*ratio)/2
        matrix = np.array([[ratio, 0, pad_x], [0, ratio, pad_y], [0, 0, 1]], np.float32)
        if self.augment:
            hyp = self.hyp
            affine = np.eye(3, dtype=np.float32)
            affine[:2] = cv2.getRotationMatrix2D((s/2, s/2), random.uniform(-hyp.degrees, hyp.degrees),
                                               random.uniform(1-hyp.scale, 1+hyp.scale))
            affine[:2, 2] += [random.uniform(-hyp.translate, hyp.translate)*s for _ in range(2)]
            matrix = affine @ matrix
            if random.random() < hyp.fliplr:
                matrix = np.array([[-1, 0, s], [0, 1, 0], [0, 0, 1]], np.float32) @ matrix
        # One resampling of the image; polygons are transformed analytically then rasterized.
        image = cv2.warpAffine(image, matrix[:2], (s, s), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        if self.augment:
            image = RandomHSV(self.hyp.hsv_h, self.hyp.hsv_s, self.hyp.hsv_v)({"img": image})["img"]
        msize = s//self.mask_ratio
        target_mask = np.zeros((msize, msize), np.uint8)
        target_valid = False
        boxes, masks, valid = [], [], []
        for obj in row["objects"]:
            polygon = obj.get("polygon_xy_norm")
            p = transform_points(np.asarray(polygon)*[width, height], matrix) if polygon else None
            if obj["semantic_class"] == "target":
                if p is not None and len(p) >= 3:
                    target_valid = True
                    cv2.fillPoly(target_mask, [np.rint(p/self.mask_ratio).astype(np.int32)], 1)
                continue
            if obj["semantic_class"] != "bullet_hole" or not obj.get("detection_valid", True):
                continue
            x1, y1, x2, y2 = np.asarray(obj["bbox_xyxy_norm"])*[width, height, width, height]
            corners = transform_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], matrix)
            if p is not None and obj.get("mask_valid", False):
                corners = p
            bbox = np.concatenate((corners.min(0), corners.max(0))).clip(0, s)
            if np.any(bbox[2:] - bbox[:2] < 1):
                continue
            mask = np.zeros((msize, msize), np.uint8)
            is_valid = bool(obj.get("mask_valid", False) and p is not None)
            if is_valid:
                cv2.fillPoly(mask, [np.rint(p/self.mask_ratio).astype(np.int32)], 1)
                is_valid = bool(mask.any())
            boxes.append([*(.5*(bbox[:2]+bbox[2:])/s), *((bbox[2:]-bbox[:2])/s)])
            masks.append(mask)
            valid.append(is_valid)
        n = len(boxes)
        return {
            "img": torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))),
            "cls": torch.zeros(n, 1), "bboxes": torch.tensor(boxes, dtype=torch.float32).reshape(n, 4),
            "masks": torch.from_numpy(np.stack(masks) if masks else np.zeros((0, msize, msize), np.uint8)),
            "mask_valid": torch.tensor(valid, dtype=torch.bool), "batch_idx": torch.zeros(n, dtype=torch.long),
            "target_masks": torch.from_numpy(target_mask[None]), "target_valid": torch.tensor(target_valid),
            "im_file": str(image_path), "ori_shape": (height, width), "resized_shape": (s, s),
            "ratio_pad": ((ratio, ratio), (pad_x, pad_y)), "source_key": row["source_key"]
        }

    @staticmethod
    def collate_fn(items):
        result = {}
        for key in items[0]:
            values = [item[key] for item in items]
            if key in ("img", "target_masks", "target_valid"):
                result[key] = torch.stack(values)
            elif key == "batch_idx":
                result[key] = torch.cat([v+i for i, v in enumerate(values)])
            elif key in ("cls", "bboxes", "masks", "mask_valid"):
                result[key] = torch.cat(values)
            else:
                result[key] = values
        return result

    def close_mosaic(self, hyp=None):
        pass  # Mosaic is explicitly disabled in both configured stages.
