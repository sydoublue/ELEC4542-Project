"""SGD, Adam, AdamW, and single-device Muon with auxiliary AdamW.

Muon follows KellerJordan/Muon muon.py blob aafa9d7e4064740e2f6a59424614553136a787c9.
That blob was last changed in commit 64560829f70a216f8263ea8ae0fefeac8b451d36 and is the
copy present at repository revision f98f1cacc0263b04290753e32be8d498c1efc806.
The distributed optimizer is not used. This file uses the single-device step.
"""
import torch

MUON_REPOSITORY = "https://github.com/KellerJordan/Muon"
MUON_COMMIT = "64560829f70a216f8263ea8ae0fefeac8b451d36"
MUON_REVISION = "f98f1cacc0263b04290753e32be8d498c1efc806"
MUON_BLOB = "aafa9d7e4064740e2f6a59424614553136a787c9"

SGD_LR = 0.1
SGD_WEIGHT_DECAY = 0.0001
SGD_MOMENTUM = 0.9
ADAM_LR = 0.0003
ADAM_WEIGHT_DECAY = 0.0001
ADAMW_LR = 0.0003
ADAMW_WEIGHT_DECAY = 0.05
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
MUON_LR = 0.02
MUON_AUX_LR = 0.0003
MUON_WEIGHT_DECAY = 0.05
MUON_MOMENTUM = 0.95
MUON_NS_STEPS = 5


def zeropower_via_newtonschulz5(matrix, steps):
    """Quintic Newton-Schulz orthogonalization from the recorded Muon commit."""
    if matrix.ndim < 2:
        raise ValueError("Newton-Schulz expects a matrix")
    a, b, c = (3.4445, -4.7750, 2.0315)
    update = matrix.bfloat16()
    transposed = matrix.size(-2) > matrix.size(-1)
    if transposed:
        update = update.mT
    update = update / (update.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = update @ update.mT
        polynomial = b * gram + c * gram @ gram
        update = a * update + polynomial @ update
    if transposed:
        update = update.mT
    return update


def muon_update(grad, momentum, beta=0.95, ns_steps=5, nesterov=True):
    """Single-device Muon update. Nesterov overwrites grad, matching the source."""
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4:
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
    return update


class SingleDeviceMuon(torch.optim.Optimizer):
    """Non-distributed Muon from the recorded commit, with explicit Newton-Schulz steps."""

    def __init__(self, params, lr=0.02, weight_decay=0.05, momentum=0.95, ns_steps=5, nesterov=True):
        super().__init__(params, dict(lr=lr, base_lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps, nesterov=nesterov))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
                state = self.state[parameter]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                update = muon_update(
                    parameter.grad,
                    state["momentum_buffer"],
                    beta=group["momentum"],
                    ns_steps=group["ns_steps"],
                    nesterov=group["nesterov"],
                )
                parameter.mul_(1 - group["lr"] * group["weight_decay"])
                parameter.add_(update.reshape(parameter.shape), alpha=-group["lr"])
        return loss


class OptimizerBundle:
    def __init__(self, optimizers):
        self.optimizers = optimizers

    def zero_grad(self):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)

    def step(self):
        for optimizer in self.optimizers:
            optimizer.step()

    def apply_scale(self, scale):
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale

    def state_dict(self):
        return [optimizer.state_dict() for optimizer in self.optimizers]

    def load_state_dict(self, states):
        if len(states) != len(self.optimizers):
            raise ValueError("optimizer state count does not match this method")
        for optimizer, state in zip(self.optimizers, states):
            optimizer.load_state_dict(state)

    def logged_lrs(self):
        rates = {}
        for index, optimizer in enumerate(self.optimizers):
            key = "lr" if index == 0 else "aux_lr"
            rates[key] = optimizer.param_groups[0]["lr"]
        return rates


def decay_groups(parameters, weight_decay, base_lr):
    decay, plain = [], []
    for parameter in parameters:
        (decay if parameter.ndim >= 2 else plain).append(parameter)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay, "base_lr": base_lr})
    if plain:
        groups.append({"params": plain, "weight_decay": 0.0, "base_lr": base_lr})
    return groups


def muon_partition(model):
    muon, auxiliary = [], []
    muon_names, auxiliary_names = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("blocks.") and parameter.ndim == 2:
            muon.append(parameter)
            muon_names.append(name)
        else:
            auxiliary.append(parameter)
            auxiliary_names.append(name)
    return muon, auxiliary, muon_names, auxiliary_names


def check_muon_partition(model):
    muon, auxiliary, muon_names, auxiliary_names = muon_partition(model)
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    muon_ids = {id(parameter) for parameter in muon}
    auxiliary_ids = {id(parameter) for parameter in auxiliary}
    trainable_ids = {id(parameter) for _, parameter in trainable}
    if muon_ids & auxiliary_ids:
        raise RuntimeError("Muon 和辅助 AdamW 有重叠参数")
    if muon_ids | auxiliary_ids != trainable_ids:
        raise RuntimeError("Muon 和辅助 AdamW 没有覆盖全部可训练参数")
    if len(muon_names) != 24:
        raise RuntimeError(f"Muon 矩阵数量是 {len(muon_names)}，课程检查要求 24")
    if any(not name.startswith("blocks.") or parameter.ndim != 2 for name, parameter in trainable if id(parameter) in muon_ids):
        raise RuntimeError("Muon 组含有不符合规则的参数")
    return {
        "muon_count": len(muon_names),
        "auxiliary_count": len(auxiliary_names),
        "trainable_count": len(trainable),
        "disjoint": True,
        "covers_all_trainable": True,
        "muon_names": muon_names,
        "auxiliary_names": auxiliary_names,
    }


def build_optimizers(method, model, ns_steps=MUON_NS_STEPS):
    if method == "sgd_momentum":
        return OptimizerBundle([torch.optim.SGD(
            decay_groups(model.parameters(), SGD_WEIGHT_DECAY, SGD_LR),
            lr=SGD_LR,
            momentum=SGD_MOMENTUM,
            nesterov=True,
        )])
    if method == "adam":
        return OptimizerBundle([torch.optim.Adam(
            decay_groups(model.parameters(), ADAM_WEIGHT_DECAY, ADAM_LR),
            lr=ADAM_LR,
            betas=ADAM_BETAS,
            eps=ADAM_EPS,
        )])
    if method == "adamw":
        return OptimizerBundle([torch.optim.AdamW(
            decay_groups(model.parameters(), ADAMW_WEIGHT_DECAY, ADAMW_LR),
            lr=ADAMW_LR,
            betas=ADAM_BETAS,
            eps=ADAM_EPS,
        )])
    if method == "muon_aux_adamw":
        muon, auxiliary, _, _ = muon_partition(model)
        check_muon_partition(model)
        muon_optimizer = SingleDeviceMuon(
            [{"params": muon, "weight_decay": MUON_WEIGHT_DECAY, "base_lr": MUON_LR}],
            lr=MUON_LR,
            weight_decay=MUON_WEIGHT_DECAY,
            momentum=MUON_MOMENTUM,
            ns_steps=ns_steps,
            nesterov=True,
        )
        auxiliary_optimizer = torch.optim.AdamW(
            decay_groups(auxiliary, MUON_WEIGHT_DECAY, MUON_AUX_LR),
            lr=MUON_AUX_LR,
            betas=ADAM_BETAS,
            eps=ADAM_EPS,
        )
        return OptimizerBundle([muon_optimizer, auxiliary_optimizer])
    raise ValueError(f"未知优化器 {method}")


def method_config(method, ns_steps=MUON_NS_STEPS):
    if method == "sgd_momentum":
        return {"lr": SGD_LR, "weight_decay": SGD_WEIGHT_DECAY, "momentum": SGD_MOMENTUM, "nesterov": True, "decay": "coupled L2"}
    if method == "adam":
        return {"lr": ADAM_LR, "weight_decay": ADAM_WEIGHT_DECAY, "betas": ADAM_BETAS, "eps": ADAM_EPS, "decay": "coupled L2"}
    if method == "adamw":
        return {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY, "betas": ADAM_BETAS, "eps": ADAM_EPS, "decay": "decoupled"}
    if method == "muon_aux_adamw":
        return {
            "lr": MUON_LR,
            "aux_lr": MUON_AUX_LR,
            "weight_decay": MUON_WEIGHT_DECAY,
            "betas": ADAM_BETAS,
            "eps": ADAM_EPS,
            "momentum": MUON_MOMENTUM,
            "nesterov": True,
            "ns_steps": ns_steps,
            "ns_coefficients": [3.4445, -4.7750, 2.0315],
            "orthogonalization": "bfloat16",
            "normalization_eps": 1e-7,
            "update_scale": "sqrt(max(1, rows/columns))",
            "decay": "decoupled on Muon and auxiliary AdamW",
            "muon_repository": MUON_REPOSITORY,
            "muon_commit": MUON_COMMIT,
            "muon_revision": MUON_REVISION,
            "muon_blob": MUON_BLOB,
        }
    raise ValueError(method)
