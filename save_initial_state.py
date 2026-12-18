"""Save the shared FP32 SmallViT initialization. Does not train."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch
from model import SmallViT

EXPECTED_HASH = "58555bc08c717d61d910ad4e01f7afd19e0e2942b470cb84b02f2d0c8d88ff46"
EXPECTED_TORCH = "2.14.1+cu130"
EXPECTED_GPU = "Tesla T4"
EXPECTED_PARAMETERS = 2757896


def parameter_hash(named):
    digest = hashlib.sha256()
    for name, tensor in named.items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("没有 CUDA。请换成和第 1 步相同的 T4 GPU 运行时。没有保存权重。")
    if torch.__version__ != EXPECTED_TORCH:
        raise SystemExit(
            f"torch {torch.__version__} 与第 1 步的 {EXPECTED_TORCH} 不同。没有保存权重。"
        )
    gpu = torch.cuda.get_device_name(0)
    if gpu != EXPECTED_GPU:
        raise SystemExit(f"GPU 是 {gpu}，第 1 步是 {EXPECTED_GPU}。没有保存权重。")

    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = SmallViT()
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    torch.manual_seed(42)
    replica = SmallViT()
    if not all(torch.equal(initial[name], parameter) for name, parameter in replica.named_parameters()):
        raise SystemExit("两次初始化不一致。没有保存权重。")
    if any(parameter.dtype != torch.float32 for parameter in initial.values()):
        raise SystemExit("参数不是 FP32。没有保存权重。")

    digest = parameter_hash(initial)
    count = sum(parameter.numel() for parameter in initial.values())
    if digest != EXPECTED_HASH or count != EXPECTED_PARAMETERS:
        raise SystemExit(
            f"初始化 hash {digest}，参数量 {count}。"
            f"第 1 步是 {EXPECTED_HASH}，{EXPECTED_PARAMETERS}。没有保存权重。"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    weight_path = args.output / "smallvit_seed42.pt"
    environment_path = args.output / "environment.json"
    state = {name: parameter.detach().cpu().contiguous() for name, parameter in initial.items()}
    torch.save(state, weight_path)
    loaded = torch.load(weight_path, map_location="cpu", weights_only=True)
    if list(loaded) != list(initial) or parameter_hash(loaded) != digest:
        raise SystemExit("重新读回的权重与刚创建的初始化不一致。")

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": gpu,
        "capability": list(torch.cuda.get_device_capability(0)),
        "parameter_dtype": "float32",
        "precision": "fp32 parameters; this step does not use autocast",
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "threads": torch.get_num_threads(),
        "seed": 42,
        "parameters": count,
        "initial_weights_sha256": digest,
        "weight_file": weight_path.name,
        "hash_matches_step1_check_model": True,
    }
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        )
        environment["driver"] = driver.strip().splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError):
        environment["driver"] = None
    environment_path.write_text(json.dumps(environment, indent=2) + "\n")
    print(json.dumps(environment, indent=2))


if __name__ == "__main__":
    main()
