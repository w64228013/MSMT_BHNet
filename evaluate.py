"""Explicit validation/test evaluation; never invoked on test during model selection."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parent/"configs"/"training.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    from msmt import check_version
    check_version()
    from msmt.data import ManifestDataset, load_data_config
    from msmt.validator import MixedValidator
    from ultralytics.data.build import build_dataloader
    from train import finite_json
    if args.output.exists():
        raise FileExistsError(args.output)
    data = load_data_config(args.data)
    if not data.get(args.split):
        raise ValueError(f"No {args.split} partition in dataset config.")
    dataset = ManifestDataset(data[args.split], data["path"], args.imgsz, mask_ratio=1)
    loader = build_dataloader(dataset, batch=args.batch, workers=args.workers, shuffle=False, rank=-1)
    validator = MixedValidator(loader, args.output.parent, args=dict(task="segment", imgsz=args.imgsz,
                               device=args.device, conf=config["ap_conf"], iou=config["nms_iou"],
                               max_det=config["max_det"], plots=False, overlap_mask=False, half=False),
                               data=data, operating_confidence=config["inference_conf"])
    metrics = validator(model=str(args.weights.resolve()))
    record = {"weights": str(args.weights.resolve()), "dataset": data.get("dataset"), "split": args.split,
              "metrics": finite_json(metrics), "support": validator.support,
              "checkpoint": validator.checkpoint_info,
              "manifest_sha256": hashlib.sha256(Path(data[args.split]).read_bytes()).hexdigest(),
              "checkpoint_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
              "imgsz": args.imgsz, "max_det": config["max_det"],
              "ap_confidence_floor": config["ap_conf"], "operating_confidence": config["inference_conf"],
              "nms_iou": config["nms_iou"],
              "mask_policy": "valid polygons only; one-to-one box matches to box-only GT are ignored for Mask AP"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
