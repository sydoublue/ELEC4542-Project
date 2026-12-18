"""Check that the four optimizers can be built and that Muon routing is exact."""
import json

import torch

from model import SmallViT
from optimizers import MUON_COMMIT, MUON_REVISION, build_optimizers, check_muon_partition

METHODS = ("sgd_momentum", "adam", "adamw", "muon_aux_adamw")


def main():
    torch.manual_seed(42)
    model = SmallViT()
    report = check_muon_partition(model)
    for method in METHODS:
        bundle = build_optimizers(method, model)
        owned = [parameter for optimizer in bundle.optimizers for group in optimizer.param_groups for parameter in group["params"]]
        owned_ids = [id(parameter) for parameter in owned]
        trainable_ids = [id(parameter) for parameter in model.parameters() if parameter.requires_grad]
        if len(owned_ids) != len(set(owned_ids)) or set(owned_ids) != set(trainable_ids):
            raise SystemExit(f"{method} 的参数分组有重叠或遗漏")
        report[method] = {
            "optimizers": len(bundle.optimizers),
            "groups": [
                {"count": len(group["params"]), "weight_decay": group["weight_decay"], "base_lr": group["base_lr"]}
                for optimizer in bundle.optimizers
                for group in optimizer.param_groups
            ],
        }
    report["muon_commit"] = MUON_COMMIT
    report["muon_revision"] = MUON_REVISION
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
