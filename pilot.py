"""Short development run. Measures cost. Does not produce a baseline checkpoint."""
import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from dataset import ManifestDataset
from model import SmallViT
from optimizers import build_optimizers
from preprocessing import preprocess
from save_initial_state import EXPECTED_GPU, EXPECTED_HASH, EXPECTED_TORCH, parameter_hash
from train import (
    BASE_SEED,
    CLIP_NORM,
    EPOCHS,
    EVAL_BATCH,
    MIN_LR_RATIO,
    TRAIN_BATCH,
    WARMUP_EPOCHS,
    evaluate,
    lr_scale,
    synchronize,
)

METHODS = ("sgd_momentum", "adam", "adamw", "muon_aux_adamw")
PILOT_STEPS = 40
WARMUP_STEPS = 10
DEADLINE = datetime(2026, 12, 23, 23, 59, tzinfo=ZoneInfo("Asia/Hong_Kong"))


def load_model(init_path, device):
    model = SmallViT()
    state = torch.load(init_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    named = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    digest = parameter_hash(named)
    if digest != EXPECTED_HASH:
        raise SystemExit(f"加载后的 hash {digest} 与共享初始化 {EXPECTED_HASH} 不同。没有开始试点。")
    model.to(device)
    return model


def check_one_batch(model, loader, device):
    model.train()
    images, labels = next(iter(loader))
    images = images.to(device)
    labels = labels.to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(BASE_SEED + 2000)
    images = preprocess(images, training=True, generator=generator)
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    bad = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            bad.append(name)
    if bad or not torch.isfinite(loss):
        raise SystemExit("一个 batch 的梯度或损失不是有限值: " + ", ".join(bad))
    model.zero_grad(set_to_none=True)
    return {
        "batch_images": int(labels.shape[0]),
        "loss": float(loss.detach().float()),
        "parameters_with_finite_gradients": sum(1 for _ in model.parameters()),
        "all_gradients_finite": True,
    }


def directory_bytes(path):
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def run_method(method, init_path, train_set, val_set, device, output):
    model = load_model(init_path, device)
    bundle = build_optimizers(method, model)
    steps_per_epoch = math.ceil(len(train_set) / TRAIN_BATCH)
    order = torch.Generator()
    order.manual_seed(BASE_SEED + 1000)
    loader = DataLoader(
        train_set,
        batch_size=TRAIN_BATCH,
        sampler=RandomSampler(train_set, generator=order),
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(BASE_SEED + 2000)
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    step_seconds = []
    for index, (images, labels) in enumerate(loader):
        if index >= PILOT_STEPS:
            break
        print(f"{method} step {index + 1}/{PILOT_STEPS}", flush=True)
        scale = lr_scale(index, steps_per_epoch, EPOCHS, WARMUP_EPOCHS, MIN_LR_RATIO)
        bundle.apply_scale(scale)
        synchronize()
        started = time.perf_counter()
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        bundle.zero_grad()
        images = preprocess(images, training=True, generator=generator)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        bundle.step()
        synchronize()
        step_seconds.append(time.perf_counter() - started)
    val_loader = DataLoader(
        val_set,
        batch_size=EVAL_BATCH,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    val_result = evaluate(model, val_loader, device, None)
    method_dir = output / method
    method_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = method_dir / "development.pt"
    torch.save({"model": model.state_dict(), "development": True, "baseline": False}, checkpoint)
    steady = step_seconds[WARMUP_STEPS:]
    steady_step = sum(steady) / len(steady)
    record = {
        "method": method,
        "development": True,
        "baseline": False,
        "pilot_steps": len(step_seconds),
        "warmup_steps_excluded": WARMUP_STEPS,
        "steady_step_seconds": steady_step,
        "first_step_seconds": step_seconds[0],
        "val_seconds": val_result["seconds"],
        "val_images": val_result["images"],
        "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "steps_per_epoch": steps_per_epoch,
    }
    (method_dir / "pilot.json").write_text(json.dumps(record, indent=2) + "\n")
    del model, bundle
    torch.cuda.empty_cache()
    return record


def estimate(records, epochs):
    rows = []
    total = 0.0
    for record in records:
        epoch_seconds = record["steady_step_seconds"] * record["steps_per_epoch"] + record["val_seconds"]
        method_seconds = epoch_seconds * epochs
        total += method_seconds
        rows.append({
            "method": record["method"],
            "epochs": epochs,
            "estimated_seconds": method_seconds,
            "estimated_hours": method_seconds / 3600,
        })
    return {"epochs": epochs, "methods": rows, "four_methods_hours": total / 3600}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("没有 CUDA。没有开始试点。")
    if torch.__version__ != EXPECTED_TORCH or torch.cuda.get_device_name(0) != EXPECTED_GPU:
        raise SystemExit(
            f"运行时是 torch {torch.__version__} / {torch.cuda.get_device_name(0)}，"
            f"需要 {EXPECTED_TORCH} / {EXPECTED_GPU}。没有开始试点。"
        )
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("这台 GPU 不支持 BF16。没有开始试点。")

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    train_set = ManifestDataset(args.data, args.train_jsonl)
    val_set = ManifestDataset(args.data, args.val_jsonl)
    args.output.mkdir(parents=True, exist_ok=True)

    probe = load_model(args.init, device)
    order = torch.Generator()
    order.manual_seed(BASE_SEED + 1000)
    probe_loader = DataLoader(
        train_set,
        batch_size=TRAIN_BATCH,
        sampler=RandomSampler(train_set, generator=order),
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    gradient_check = check_one_batch(probe, probe_loader, device)
    del probe
    torch.cuda.empty_cache()

    records = [run_method(method, args.init, train_set, val_set, device, args.output) for method in METHODS]
    now = datetime.now(ZoneInfo("Asia/Hong_Kong"))
    remaining_hours = (DEADLINE - now).total_seconds() / 3600
    summary = {
        "development": True,
        "baseline": False,
        "gradient_check": gradient_check,
        "methods": records,
        "pilot_storage_bytes": directory_bytes(args.output),
        "hours_until_deadline": remaining_hours,
        "deadline": DEADLINE.isoformat(),
        "estimates": [estimate(records, epochs) for epochs in (10, 20, 30, 40, 60)],
    }
    (args.output / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
