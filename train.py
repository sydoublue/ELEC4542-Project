"""Train and evaluate SmallViT with one of the four optimizers."""
import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from dataset import ManifestDataset
from model import SmallViT
from optimizers import build_optimizers, method_config
from preprocessing import preprocess
from save_initial_state import EXPECTED_GPU, EXPECTED_HASH, EXPECTED_TORCH, parameter_hash

BASE_SEED = 42
TRAIN_BATCH = 128
EVAL_BATCH = 512
EPOCHS = 60
WARMUP_EPOCHS = 5
MIN_LR_RATIO = 0.01
CLIP_NORM = 1.0
LOG_EVERY = 25


def lr_scale(step, steps_per_epoch, epochs, warmup_epochs, min_lr_ratio):
    total = epochs * steps_per_epoch
    warmup = warmup_epochs * steps_per_epoch
    if step < 0 or step >= total:
        raise ValueError(f"step {step} is outside the {total}-step schedule")
    if step < warmup:
        return (step + 1) / warmup
    cosine_steps = total - warmup
    progress = 1.0 if cosine_steps == 1 else (step - warmup) / (cosine_steps - 1)
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def batch_metrics(logits, labels, loss):
    predictions = logits.argmax(dim=1)
    correct = (predictions == labels).sum().item()
    return loss.detach().float().item() * labels.shape[0], correct, labels.shape[0]


def evaluate(model, loader, device, max_batches):
    model.eval()
    totals = [0.0, 0, 0]
    synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        for index, (images, labels) in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            images = preprocess(images, training=False, generator=None)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss = nn.functional.cross_entropy(logits, labels)
            weighted_loss, correct, count = batch_metrics(logits, labels, loss)
            totals[0] += weighted_loss
            totals[1] += correct
            totals[2] += count
    synchronize()
    elapsed = time.perf_counter() - started
    loss_sum, correct, count = totals
    top1 = correct / count
    return {
        "loss": loss_sum / count,
        "top1": top1,
        "error": 1.0 - top1,
        "images": count,
        "seconds": elapsed,
    }


def run_epoch(model, loader, bundle, device, epoch, steps_per_epoch, global_offset, max_steps, step_log):
    model.train()
    generator = torch.Generator(device=device)
    generator.manual_seed(BASE_SEED + 2000 + epoch)
    totals = [0.0, 0, 0]
    completed = 0
    synchronize()
    started = time.perf_counter()
    for index, (images, labels) in enumerate(loader):
        if max_steps is not None and index >= max_steps:
            break
        if max_steps is not None:
            print(f"train step {index + 1}/{max_steps}", flush=True)
        step = global_offset + index
        scale = lr_scale(step, steps_per_epoch, EPOCHS, WARMUP_EPOCHS, MIN_LR_RATIO)
        bundle.apply_scale(scale)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        bundle.zero_grad()
        images = preprocess(images, training=True, generator=generator)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        bundle.step()
        weighted_loss, correct, count = batch_metrics(logits, labels, loss)
        totals[0] += weighted_loss
        totals[1] += correct
        totals[2] += count
        completed += 1
        step_number = index + 1
        if step_number % LOG_EVERY == 0:
            synchronize()
            step_log.write(json.dumps({
                "epoch": epoch,
                "step": step_number,
                "global_step": step + 1,
                "train_loss": loss.detach().float().item(),
                "grad_norm": float(grad_norm),
                **bundle.logged_lrs(),
                "seconds_from_epoch_start": time.perf_counter() - started,
            }) + "\n")
            step_log.flush()
    synchronize()
    elapsed = time.perf_counter() - started
    loss_sum, correct, count = totals
    return {
        "loss": loss_sum / count,
        "top1": correct / count,
        "images": count,
        "steps": completed,
        "seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--method", choices=("sgd_momentum", "adam", "adamw", "muon_aux_adamw"), default="sgd_momentum")
    parser.add_argument("--ns-steps", type=int, default=5)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    if args.ns_steps < 1:
        raise SystemExit("Newton-Schulz 次数必须至少为 1。没有开始训练。")
    if args.ns_steps != 5 and args.method != "muon_aux_adamw":
        raise SystemExit("只有 Muon 实验可以改 Newton-Schulz 次数。没有开始训练。")
    if not torch.cuda.is_available():
        raise SystemExit("没有 CUDA。没有开始训练。")
    if torch.__version__ != EXPECTED_TORCH or torch.cuda.get_device_name(0) != EXPECTED_GPU:
        raise SystemExit(
            f"运行时是 torch {torch.__version__} / {torch.cuda.get_device_name(0)}，"
            f"需要 {EXPECTED_TORCH} / {EXPECTED_GPU}。没有开始训练。"
        )
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("这台 GPU 不支持 BF16。没有开始训练。")

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(2)

    model = SmallViT()
    state = torch.load(args.init, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    named = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    digest = parameter_hash(named)
    if digest != EXPECTED_HASH:
        raise SystemExit(f"加载后的 hash {digest} 与共享初始化 {EXPECTED_HASH} 不同。没有开始训练。")

    device = torch.device("cuda")
    model.to(device)
    bundle = build_optimizers(args.method, model, ns_steps=args.ns_steps)
    train_set = ManifestDataset(args.data, args.train_jsonl)
    val_set = ManifestDataset(args.data, args.val_jsonl)
    steps_per_epoch = math.ceil(len(train_set) / TRAIN_BATCH)
    code_check = args.max_steps is not None or args.max_eval_batches is not None
    formal = not code_check
    args.output.mkdir(parents=True, exist_ok=True)
    last_path = args.output / "last.pt"
    start_epoch = 0
    resume_payload = None
    if formal and last_path.exists():
        resume_payload = torch.load(last_path, map_location=device, weights_only=False)
        if resume_payload.get("method") != args.method:
            raise SystemExit("last.pt 的优化器和这次指定的方法不同。没有继续训练。")
        if resume_payload.get("ns_steps", 5) != args.ns_steps:
            raise SystemExit("last.pt 的 Newton-Schulz 次数和这次不同。没有继续训练。")
        if resume_payload.get("finished"):
            print((args.output / "selection.json").read_text())
            return
        start_epoch = int(resume_payload["epoch"]) + 1

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    config = {
        "method": args.method,
        **method_config(args.method, ns_steps=args.ns_steps),
        "code_check": code_check,
        "baseline": formal and not args.extra,
        "extra": args.extra,
        "development": False,
        "init": str(args.init),
        "initial_weights_sha256": digest,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_dtype": "float32",
        "autocast": "bf16",
        "seed": BASE_SEED,
        "order_seed": "42+1000+epoch",
        "augmentation_seed": "42+2000+epoch",
        "epochs_scheduled": EPOCHS,
        "warmup_epochs": WARMUP_EPOCHS,
        "min_lr_ratio": MIN_LR_RATIO,
        "train_batch": TRAIN_BATCH,
        "eval_batch": EVAL_BATCH,
        "steps_per_epoch": steps_per_epoch,
        "max_steps": args.max_steps,
        "max_eval_batches": args.max_eval_batches,
        "drop_last": False,
        "num_workers": 0,
        "clip_norm": CLIP_NORM,
        "loss": "cross-entropy, no label smoothing",
        "decay_rule": "ndim>=2 uses weight decay; vectors and scalars use 0",
        "tf32_matmul": False,
        "tf32_cudnn": True,
        "cudnn_benchmark": False,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "commit": commit,
    }
    if resume_payload is None:
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    else:
        model.load_state_dict(resume_payload["model"])
        bundle.load_state_dict(resume_payload["optimizers"])

    best_top1 = None if resume_payload is None else resume_payload["best_top1"]
    best_epoch = None if resume_payload is None else resume_payload["best_epoch"]
    cumulative = 0.0 if resume_payload is None else resume_payload["cumulative_seconds"]
    epochs_to_run = 1 if args.max_steps is not None else EPOCHS
    log_mode = "a" if resume_payload is not None else "w"
    if resume_payload is not None:
        finished_epochs = sum(1 for line in (args.output / "metrics.jsonl").read_text().splitlines() if line.strip())
        if finished_epochs != start_epoch:
            raise SystemExit(f"metrics.jsonl 有 {finished_epochs} 行，但 last.pt 要从 epoch {start_epoch} 继续。没有续跑。")
    with (args.output / "steps.jsonl").open(log_mode) as step_log, (args.output / "metrics.jsonl").open(log_mode) as metric_log:
        for epoch in range(start_epoch, epochs_to_run):
            order = torch.Generator()
            order.manual_seed(BASE_SEED + 1000 + epoch)
            train_loader = DataLoader(
                train_set,
                batch_size=TRAIN_BATCH,
                sampler=RandomSampler(train_set, generator=order),
                num_workers=0,
                pin_memory=True,
                drop_last=False,
            )
            train_result = run_epoch(
                model, train_loader, bundle, device, epoch, steps_per_epoch,
                epoch * steps_per_epoch, args.max_steps, step_log,
            )
            val_loader = DataLoader(
                val_set,
                batch_size=EVAL_BATCH,
                shuffle=False,
                num_workers=0,
                pin_memory=True,
                drop_last=False,
            )
            val_result = evaluate(model, val_loader, device, args.max_eval_batches)
            cumulative += train_result["seconds"] + val_result["seconds"]
            record = {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "train_top1": train_result["top1"],
                "train_images": train_result["images"],
                "train_steps": train_result["steps"],
                "val_loss": val_result["loss"],
                "val_top1": val_result["top1"],
                "val_error": val_result["error"],
                "val_images": val_result["images"],
                "train_seconds": train_result["seconds"],
                "val_seconds": val_result["seconds"],
                "cumulative_seconds": cumulative,
                "code_check": code_check,
            }
            metric_log.write(json.dumps(record) + "\n")
            metric_log.flush()
            if best_top1 is None or val_result["top1"] > best_top1:
                best_top1 = val_result["top1"]
                best_epoch = epoch
                torch.save({
                    "epoch": epoch,
                    "val_top1": val_result["top1"],
                    "model": model.state_dict(),
                    "code_check": code_check,
                    "baseline": formal and not args.extra,
                    "extra": args.extra,
                }, args.output / "best.pt")
            if formal:
                torch.save({
                    "method": args.method,
                    "ns_steps": args.ns_steps,
                    "epoch": epoch,
                    "finished": epoch + 1 == EPOCHS,
                    "model": model.state_dict(),
                    "optimizers": bundle.state_dict(),
                    "best_top1": best_top1,
                    "best_epoch": best_epoch,
                    "cumulative_seconds": cumulative,
                }, last_path)
            print(
                f"{args.method} epoch {epoch} val_top1 {val_result['top1']:.6f} "
                f"val_error {val_result['error']:.6f} cumulative_seconds {cumulative:.1f}",
                flush=True,
            )
            if formal:
                (args.output / "selection.json").write_text(json.dumps({
                    "rule": "highest validation top-1; keep the earliest epoch on a tie",
                    "best_epoch": best_epoch,
                    "best_val_top1": best_top1,
                    "code_check": False,
                    "baseline": formal and not args.extra,
                    "extra": args.extra,
                    "ns_steps": args.ns_steps,
                }, indent=2) + "\n")
    selection = {
        "rule": "highest validation top-1; keep the earliest epoch on a tie",
        "best_epoch": best_epoch,
        "best_val_top1": best_top1,
        "code_check": code_check,
        "baseline": formal and not args.extra,
        "extra": args.extra,
        "ns_steps": args.ns_steps,
    }
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps({"config": config, "selection": selection, "last_epoch": record}, indent=2))


if __name__ == "__main__":
    main()
