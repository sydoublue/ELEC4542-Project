"""Tiny-ImageNet rows from the prepared JSONL manifests."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class ManifestDataset(torch.utils.data.Dataset):
    def __init__(self, root, manifest_path):
        self.root = Path(root)
        self.rows = []
        with Path(manifest_path).open() as handle:
            for line in handle:
                if line.strip():
                    self.rows.append(json.loads(line))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.root / row["path"]
        with Image.open(path) as image:
            array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        if tensor.shape != (3, 64, 64) or tensor.dtype != torch.uint8:
            raise RuntimeError(f"{path} 不是 3x64x64 uint8，实际是 {tuple(tensor.shape)} {tensor.dtype}")
        return tensor, int(row["label"])
