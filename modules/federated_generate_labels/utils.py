from modules.base_utils.util import DEFAULT_SGD_KWARGS
import numpy as np
import torch
from modules.base_utils.aggregator.trmean import aggr_trmean
from modules.base_utils.aggregator.multikrum import aggregate as aggr_multikrum
from modules.base_utils import robust_agg

DEFAULT_ATTACK_ITERATIONS = 20
DEFAULT_EXPERT_CONFIG = {
    "experts": 1,
    "min": 0,
    "max": 20,
    "trajectories": [50, 100, 150, 200],
}
DEFAULT_SGD_LABELS_KWARGS = {"lr": 150, "momentum": 0.5}
DEFAULT_ATTACK_CONFIG = {
    "iterations": 15,
    "one_hot_temp": 5.0,
    "delta": 1.0,
    "expert_kwargs": DEFAULT_SGD_KWARGS,
    "label_kwargs": DEFAULT_SGD_LABELS_KWARGS,
    "d_loss": False,
    "d_alpha": 0.5,
    "d_temp": 1.0,
}


def extract_experts(expert_config, expert_path, iterations=None, expert_opt_path=None):
    """Extracts a list of expert checkpoints for the attack"""
    config = {**DEFAULT_EXPERT_CONFIG, **expert_config}
    expert_starts = []
    expert_opt_starts = []

    for _ in range(iterations or DEFAULT_ATTACK_ITERATIONS):
        for s in config["trajectories"]:
            expert = np.random.randint(config["experts"])
            trajectory = np.random.randint(config["min"], config["max"]) + 1
            expert_starts.append(expert_path.format(expert, trajectory, str(s)))
            if expert_path:
                expert_opt_starts.append(expert_opt_path.format(expert, trajectory, str(s)))
    return expert_starts, expert_opt_starts


def sgd_step(params, grad, opt_state, opt_params):
    """Performs a standard step of SGD that is differentiable in the labels"""
    weight_decay = opt_params["weight_decay"]
    momentum = opt_params["momentum"]
    dampening = opt_params["dampening"]
    nesterov = opt_params["nesterov"]

    d_p = grad
    if weight_decay != 0:
        d_p = d_p.add(params, alpha=weight_decay)
    if momentum != 0:
        if "momentum_buffer" not in opt_state:
            buf = opt_state["momentum_buffer"] = torch.zeros_like(params.data)
            buf = buf.mul(momentum).add(d_p)
        else:
            buf = opt_state["momentum_buffer"]
            buf = buf.mul(momentum).add(d_p, alpha=1 - dampening)
        if nesterov:
            d_p = d_p.add(buf, alpha=momentum)
        else:
            d_p = buf

    return params.add(d_p, alpha=-opt_params["lr"])


def adamw_step(params, grad, opt_state, opt_params):
    """One AdamW step (torch.optim.AdamW semantics) differentiable in grad. Reads exp_avg/exp_avg_sq/step
    from opt_state WITHOUT modifying it (like sgd_step on an existing momentum buffer)."""
    lr = opt_params["lr"]
    beta1, beta2 = opt_params["betas"]
    eps = opt_params["eps"]
    weight_decay = opt_params["weight_decay"]
    step = opt_state.get("step", 0)
    step = float(step.item() if torch.is_tensor(step) else step) + 1.0
    exp_avg = opt_state.get("exp_avg", torch.zeros_like(params.data))
    exp_avg_sq = opt_state.get("exp_avg_sq", torch.zeros_like(params.data))
    m = exp_avg.mul(beta1).add(grad, alpha=1 - beta1)
    v = exp_avg_sq.mul(beta2).addcmul(grad, grad, value=1 - beta2)
    bc1 = 1 - beta1 ** step
    bc2 = 1 - beta2 ** step
    denom = (v.sqrt() / (bc2 ** 0.5)).add(eps)
    p = params.mul(1 - lr * weight_decay)
    return p.addcdiv(m, denom, value=-lr / bc1)


def mtt_step(params, grad, opt_state, opt_params):
    """Dispatch on the expert optimizer that produced the checkpoint (AdamW has "betas")."""
    if "betas" in opt_params:
        return adamw_step(params, grad, opt_state, opt_params)
    return sgd_step(params, grad, opt_state, opt_params)


def extract_labels(dataset, label_temp, n_classes=10):
    """Extracts the labels from a dataset"""
    labels = []
    for _, y in dataset:
        base = np.zeros(n_classes)
        base[y] = label_temp
        labels.append(torch.FloatTensor(base))
    return labels


def coalesce_attack_config(attack_config):
    """Coalesces the attack config with the default config"""
    expert_kwargs = attack_config.get("expert_kwargs", {})
    labels_kwargs = attack_config.get("labels_kwargs", {})
    attack_config["expert_kwargs"] = {**DEFAULT_SGD_KWARGS, **expert_kwargs}
    attack_config["labels_kwargs"] = {**DEFAULT_SGD_LABELS_KWARGS, **labels_kwargs}
    return {**DEFAULT_ATTACK_CONFIG, **attack_config}


def agg(params, grad_buf, method, f=1, n=1, pre_agg=None):
    if robust_agg.uses_full_path(method, pre_agg):
        agg_grads, _ = robust_agg.aggregate(grad_buf, method, f, pre_agg=pre_agg)
        for p, g in zip(params, agg_grads):
            p.grad = g
        return agg_grads
    agg_grads = []
    for i, p in enumerate(params):
        grads = torch.stack(grad_buf[i], dim=0)

        if method == "mean":
            g = grads.mean(dim=0)
        elif method == "median":
            g = grads.median(dim=0).values
        elif method == "trmean":
            g = aggr_trmean(grads, f=f)
        elif method == "multikrum":
            g = aggr_multikrum(grads, f=f)
        elif method == "krum":
            g = aggr_multikrum(grads, f=f, m=1)
        else:
            raise ValueError(method)
        p.grad = g
        agg_grads.append(g)
    return agg_grads
