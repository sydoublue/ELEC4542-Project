"""Evaluate one validation-selected checkpoint on the held-out test set once."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import ManifestDataset
from model import SmallViT
from save_initial_state import EXPECTED_GPU, EXPECTED_TORCH
from train import EVAL_BATCH, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result_path = args.run / "heldout.json"
    if result_path.exists():
        raise SystemExit(f"{result_path} 已存在。held-out test 只评估一次。")
    if not torch.cuda.is_available():
        raise SystemExit("没有 CUDA。没有评估 held-out test。")
    if torch.__version__ != EXPECTED_TORCH or torch.cuda.get_device_name(0) != EXPECTED_GPU:
        raise SystemExit(
            f"运行时是 torch {torch.__version__} / {torch.cuda.get_device_name(0)}，"
            f"需要 {EXPECTED_TORCH} / {EXPECTED_GPU}。没有评估 held-out test。"
        )

    selection = json.loads((args.run / "selection.json").read_text())
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=False)
    if checkpoint.get("baseline") is not True or checkpoint.get("code_check") is not False:
        raise SystemExit("这个 checkpoint 不是正式主实验。没有评估 held-out test。")
    if checkpoint["epoch"] != selection["best_epoch"]:
        raise SystemExit("checkpoint 的 epoch 和验证集选择结果不一致。没有评估 held-out test。")

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    model = SmallViT()
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    loader = DataLoader(
        ManifestDataset(args.data, args.test_jsonl),
        batch_size=EVAL_BATCH,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    metrics = evaluate(model, loader, device, None)
    if metrics["images"] != 10000:
        raise SystemExit(f"held-out test 评估了 {metrics['images']} 张，预期 10000。")

    rows = [json.loads(line) for line in (args.run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    train_seconds = sum(row["train_seconds"] for row in rows)
    train_steps = sum(row["train_steps"] for row in rows)
    later = rows[1:]
    result = {
        "method_dir": str(args.run),
        "selected_epoch": selection["best_epoch"],
        "selected_val_top1": selection["best_val_top1"],
        "heldout_top1": metrics["top1"],
        "heldout_error": metrics["error"],
        "heldout_loss": metrics["loss"],
        "heldout_images": metrics["images"],
        "heldout_seconds": metrics["seconds"],
        "training_cumulative_seconds": rows[-1]["cumulative_seconds"],
        "mean_train_step_seconds": train_seconds / train_steps,
        "mean_train_step_seconds_excluding_epoch0": (
            sum(row["train_seconds"] for row in later) / sum(row["train_steps"] for row in later)
        ),
        "evaluated_once": True,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
