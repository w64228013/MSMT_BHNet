"""Image/folder/video inference with boxes, instance masks, counts and centroids."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", required=True, help="Image, directory, video, or camera index.")
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent/"predictions")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=.25)
    p.add_argument("--iou", type=float, default=.60)
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--save-masks", action="store_true", help="Save one lossless PNG per predicted instance.")
    p.add_argument("--save-target", action="store_true", help="Save the auxiliary Target probability map, when available.")
    p.add_argument("--no-visuals", action="store_true")
    args = p.parse_args()
    from msmt import check_version
    check_version()
    from msmt.model import MSMTModel  # make custom checkpoint classes importable
    from ultralytics import YOLO
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor

    if not args.weights.is_file():
        p.error(f"Checkpoint does not exist: {args.weights}")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Output directory is not empty; choose a new --output.")
    if not 0 <= args.conf <= 1 or not 0 < args.iou <= 1:
        p.error("Invalid confidence or IoU threshold.")
    args.output.mkdir(parents=True, exist_ok=True)

    class TargetPredictor(SegmentationPredictor):
        def postprocess(self, preds, img, orig_imgs):
            results = super().postprocess(preds, img, orig_imgs)
            if args.save_target and len(preds) == 3:
                maps = F.interpolate(preds[2].float(), size=img.shape[-2:], mode="bilinear", align_corners=False).sigmoid()
                ih, iw = img.shape[-2:]
                for j, result in enumerate(results):
                    oh, ow = result.orig_shape
                    r = min(ih/oh, iw/ow)
                    ph, pw = (ih-oh*r)/2, (iw-ow*r)/2
                    top, left = round(ph-.1), round(pw-.1)
                    bottom, right = ih-round(ph+.1), iw-round(pw+.1)
                    target = F.interpolate(maps[j:j+1, :, top:bottom, left:right], size=(oh, ow),
                                           mode="bilinear", align_corners=False)[0, 0]
                    result.target_probability = target.cpu().numpy()
            return results

    model = YOLO(str(args.weights.resolve()), task="segment")
    with (args.output/"predictions.jsonl").open("w", encoding="utf-8") as jf, \
         (args.output/"counts.csv").open("w", newline="", encoding="utf-8-sig") as cf:
        writer = csv.DictWriter(cf, fieldnames=("sample_id", "source", "sequence_index", "bullet_hole_count"))
        writer.writeheader()
        iterator = model.predict(source=int(args.source) if args.source.isdecimal() else args.source,
                                 stream=True, predictor=TargetPredictor, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                 max_det=args.max_det, retina_masks=True, device=args.device, batch=1,
                                 save=False, save_txt=False, verbose=False, augment=False)
        for index, result in enumerate(iterator):
            digest = hashlib.sha256(str(result.path).encode("utf-8")).hexdigest()[:8]
            sample_id = f"{index:07d}_{Path(result.path).stem}_{digest}"
            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.zeros((0, 4))
            classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else []
            scores = result.boxes.conf.cpu().tolist() if result.boxes is not None else []
            masks = result.masks.data.cpu().numpy() > .5 if result.masks is not None else None
            polygons = result.masks.xy if result.masks is not None else []
            instances = []
            for j, (box, cls, score) in enumerate(zip(boxes, classes, scores)):
                centroid, mask_file = None, None
                if masks is not None:
                    ys, xs = np.nonzero(masks[j])
                    if len(xs):
                        centroid = [float(xs.mean()), float(ys.mean())]
                    if args.save_masks:
                        dest = args.output/"masks"/f"{sample_id}_{j:04d}.png"
                        dest.parent.mkdir(exist_ok=True)
                        Image.fromarray(masks[j].astype(np.uint8)*255).save(dest)
                        mask_file = dest.relative_to(args.output).as_posix()
                instances.append({"class_id": int(cls), "class_name": result.names[int(cls)], "confidence": score,
                                  "bbox_xyxy": box.tolist(), "mask_centroid_xy": centroid,
                                  "mask_polygon_xy": polygons[j].tolist() if j < len(polygons) else None,
                                  "mask_png": mask_file})
            count = sum(int(c) == 0 for c in classes)
            row = {"sample_id": sample_id, "source": str(result.path), "sequence_index": index, "bullet_hole_count": count}
            writer.writerow(row)
            target_file = None
            if hasattr(result, "target_probability"):
                dest = args.output/"targets"/f"{sample_id}.png"
                dest.parent.mkdir(exist_ok=True)
                Image.fromarray(np.rint(result.target_probability*65535).astype(np.uint16)).save(dest)
                target_file = dest.relative_to(args.output).as_posix()
            jf.write(json.dumps({**row, "original_shape_hw": list(result.orig_shape), "instances": instances,
                                 "target_probability_png_16bit": target_file,
                                 "timing_ms": result.speed}, ensure_ascii=False)+"\n")
            if not args.no_visuals:
                dest = args.output/"visuals"/f"{sample_id}.jpg"
                dest.parent.mkdir(exist_ok=True)
                Image.fromarray(result.plot()[:, :, ::-1]).save(dest, quality=95)
            print(f"{sample_id}: {count} bullet holes")
    (args.output/"inference_settings.json").write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
