"""Single-seed or sequential five-seed, two-stage Ultralytics training."""
import argparse
from copy import deepcopy
import gc
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def finite_json(value):
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return finite_json(value.item())
    return value


def build_overrides(config, args, seed, stage, output, initialization=None):
    cfg = config[stage]
    batch = args.batch or config["batch"]
    epochs = (args.base_epochs if stage == "base" else args.converge_epochs)
    epochs = cfg["epochs"] if epochs is None else epochs
    override = dict(model=initialization or f"yolo11{args.scale or config['model_scale']}-seg.yaml",
                    data=str(args.data.resolve()), project=str(output.parent), name=output.name, exist_ok=False,
                    epochs=epochs, imgsz=args.imgsz or config["imgsz"], batch=batch, nbs=batch,
                    workers=config["workers"] if args.workers is None else args.workers,
                    device=args.device, optimizer=config["optimizer"], lr0=cfg["lr0"], lrf=cfg["lrf"],
                    cos_lr=True, momentum=config["momentum"], weight_decay=config["weight_decay"],
                    warmup_epochs=cfg["warmup_epochs"], warmup_bias_lr=0.0, patience=0,
                    seed=seed, deterministic=config["deterministic"], amp=config["amp"] and not args.no_amp,
                    conf=config["ap_conf"], iou=config["nms_iou"], max_det=config["max_det"],
                    save=True, save_period=-1, plots=False, val=True, cache=False, rect=False,
                    overlap_mask=False, mask_ratio=4, multi_scale=False,
                    mosaic=0.0, mixup=0.0, copy_paste=0.0, cutmix=0.0, close_mosaic=0,
                    flipud=0.0, shear=0.0, perspective=0.0, erasing=0.0, auto_augment=None,
                    freeze=["11.target_head" if args.kind == "msmt" else "23.target_head"]
                        if args.freeze_target else None,
                    **cfg["augmentation"])
    return override


def run(args):
    from msmt import check_version
    check_version()
    import torch
    from msmt.data import load_data_config
    from msmt.trainer import MSMTTrainer
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.resume:
        checkpoint = Path(args.resume).resolve()
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        recorded = payload["train_args"]
        seeds = args.seeds or [int(recorded["seed"])]
        if seeds != [int(recorded["seed"])]:
            raise ValueError("Resume requires the single seed recorded in the checkpoint.")
        source_model = payload.get("ema") or payload.get("model")
        kind = source_model.yaml.get("model_kind")
        if kind != args.kind:
            raise ValueError("Resume model kind differs from --kind.")
        load_data_config(recorded["data"], training=True)
        if args.dry_run:
            print(json.dumps({"resume": str(checkpoint), "recorded_arguments": recorded}, indent=2))
            return
        if args.device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; select --device cpu or install CUDA-enabled PyTorch.")
        trainer = MSMTTrainer({"model": str(checkpoint), "resume": str(checkpoint), "device": args.device},
                              source_model.yaml.get("msmt_settings", {}), kind,
                              source_model.yaml.get("msmt_scale", "s"))
        trainer.train()
        summary = {"resumed_from": str(checkpoint), "seed": seeds[0], "kind": kind,
                   "best": str(trainer.best), "last": str(trainer.last), "validation_metrics": trainer.metrics}
        (trainer.save_dir/"resume_summary.json").write_text(
            json.dumps(finite_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
        return
    load_data_config(args.data, training=True)
    if "," in args.device:
        raise ValueError("Use one GPU; seeds are trained sequentially.")
    settings = deepcopy(config["method"])
    settings["freeze_target"] = args.freeze_target
    settings["detach_target"] = args.freeze_target
    settings["operating_confidence"] = config["inference_conf"]
    seeds = args.seeds or config["seeds"]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seed list contains duplicates.")
    if args.stage == "converge" and not args.init:
        raise ValueError("--stage converge requires --init pointing to the corresponding base checkpoint.")
    if args.init and len(seeds) > 1:
        raise ValueError("An explicit fitted --init checkpoint must be paired with one --seeds value; run each seed separately.")
    if args.init and args.from_scratch:
        raise ValueError("Choose --init or --from-scratch, not both.")
    if args.freeze_target and not args.init:
        raise ValueError("--freeze-target requires a fitted --init checkpoint with the corresponding seed.")
    if args.init:
        payload = torch.load(Path(args.init).resolve(), map_location="cpu", weights_only=False)
        source_seed = payload.get("train_args", {}).get("seed")
        if source_seed is not None and int(source_seed) != seeds[0]:
            raise ValueError("--init was trained with a different seed; preserve paired seed identities.")
    root = args.output.resolve()
    stages = ["base", "converge"] if args.stage == "both" else [args.stage]
    plans = []
    for seed in seeds:
        for stage in stages:
            folder = root/f"{args.kind}_seed_{seed}"/stage
            if folder.exists() and not args.resume:
                raise FileExistsError(f"Run directory already exists: {folder}. Use a new --output or --resume.")
            plans.append((seed, stage, folder))
    if args.dry_run:
        runs = []
        for s, st, folder in plans:
            initial = args.init
            if st == "converge" and args.stage == "both":
                initial = str(folder.parent/"base"/"weights"/"best.pt")
            elif initial is None and not args.from_scratch:
                initial = f"yolo11{args.scale or config['model_scale']}-seg.pt"
            runs.append(build_overrides(config, args, s, st, folder, initial))
        print(json.dumps({"kind": args.kind, "seeds": seeds, "stages": stages, "method": settings,
                          "runs": runs}, indent=2))
        return
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for a smoke check, or install CUDA-enabled PyTorch.")
    for seed in seeds:
        initialization = args.init
        if initialization is None and not args.from_scratch:
            # Native pretrained weights initialize the backbone of MSMT, not its added modules.
            initialization = f"yolo11{args.scale or config['model_scale']}-seg.pt"
        reports = []
        for stage in stages:
            folder = root/f"{args.kind}_seed_{seed}"/stage
            overrides = build_overrides(config, args, seed, stage, folder, initialization)
            trainer = MSMTTrainer(overrides, settings, args.kind, args.scale or config["model_scale"])
            trainer.train()
            report = {"seed": seed, "stage": stage, "kind": args.kind, "epochs_requested": overrides["epochs"],
                      "initialization": initialization, "best": str(trainer.best), "last": str(trainer.last),
                      "validation_metrics": trainer.metrics, "settings": settings,
                      "resolved_training_arguments": vars(trainer.args),
                      "device": str(trainer.device),
                      "gpu": torch.cuda.get_device_name(trainer.device) if trainer.device.type == "cuda" else None,
                      "gpu_memory_gib": torch.cuda.get_device_properties(trainer.device).total_memory/2**30
                        if trainer.device.type == "cuda" else None}
            (folder/"run_summary.json").write_text(json.dumps(finite_json(report), ensure_ascii=False, indent=2), encoding="utf-8")
            reports.append(report)
            # An explicit new optimizer/schedule is started for convergence. Do not use resume=True here.
            initialization = str(trainer.best.resolve())
            del trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        (root/f"{args.kind}_seed_{seed}"/"stages.json").write_text(
            json.dumps(finite_json(reports), ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT/"configs"/"projectile_existing.json")
    p.add_argument("--config", type=Path, default=ROOT/"configs"/"training.json")
    p.add_argument("--kind", choices=("msmt", "baseline"), default="msmt")
    p.add_argument("--stage", choices=("both", "base", "converge"), default="both")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--device", default="0")
    p.add_argument("--output", type=Path, default=ROOT/"runs")
    p.add_argument("--init", help="Warm-start weights for one seed, including external fitting.")
    p.add_argument("--resume", help="Continue an interrupted last.pt with its stored optimizer/schedule.")
    p.add_argument("--freeze-target", action="store_true", help="Freeze the pretrained Target head and detach its gate map.")
    p.add_argument("--from-scratch", action="store_true")
    p.add_argument("--scale", choices=("n", "s"))
    p.add_argument("--base-epochs", type=int)
    p.add_argument("--converge-epochs", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.resume and (args.init or args.from_scratch):
        p.error("--resume cannot be combined with --init or --from-scratch")
    for key in ("base_epochs", "converge_epochs", "batch", "imgsz"):
        if getattr(args, key) is not None and getattr(args, key) <= 0:
            p.error(f"--{key.replace('_', '-')} must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
