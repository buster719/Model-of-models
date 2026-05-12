from __future__ import annotations

import torch


def temporal_smoothness(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] < 2:
        return torch.zeros((), device=x.device)
    return (x[1:] - x[:-1]).pow(2).mean()


def entropy_sparse_boundary(b: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    entropy = -(b * torch.log(b + eps) + (1.0 - b) * torch.log(1.0 - b + eps))
    return entropy.mean()


def body_residual(
    pred: torch.Tensor,
    target: torch.Tensor,
    body_sensor_mask: torch.Tensor,
) -> torch.Tensor:
    squared_error = (pred - target).pow(2)
    mask = body_sensor_mask.to(pred.device)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return torch.sqrt((squared_error @ mask.T) / counts + 1e-8)


def rolling_surprise(
    residual: torch.Tensor,
    window: int = 25,
    margin: float = 0.05,
) -> torch.Tensor:
    rows = []
    for idx in range(residual.shape[0]):
        start = max(0, idx - window)
        if start == idx:
            baseline = residual[idx : idx + 1]
        else:
            baseline = residual[start:idx].mean(dim=0, keepdim=True)
        rows.append(torch.relu(residual[idx : idx + 1] - baseline - margin))
    return torch.cat(rows, dim=0)


def structured_boundary(
    outputs: dict[str, torch.Tensor],
    residual: torch.Tensor,
    external_mask: torch.Tensor | None,
    beta_e: float,
    beta_u: float,
    u_mode: str,
    u_window: int,
    u_margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if u_mode == "oracle" and external_mask is not None:
        unexplained = residual * external_mask.to(residual.device)
    elif u_mode == "rolling":
        unexplained = rolling_surprise(residual, window=u_window, margin=u_margin)
    else:
        unexplained = torch.zeros_like(residual)
    logits = outputs.get("B_logits")
    if logits is None:
        logits = torch.logit(outputs["B"].clamp(1e-5, 1.0 - 1e-5))
    b = torch.sigmoid(logits - beta_e * residual - beta_u * unexplained)
    return b, unexplained


def total_loss(
    outputs: dict[str, torch.Tensor],
    target: torch.Tensor,
    config: dict,
    body_sensor_mask: torch.Tensor | None = None,
    external_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    pred_loss = torch.nn.functional.mse_loss(outputs["pred_s"], target)
    b_for_loss = outputs["B"]
    e_align = torch.zeros((), device=target.device)
    residual_mean = torch.zeros((), device=target.device)
    unexplained_mean = torch.zeros((), device=target.device)
    if body_sensor_mask is not None:
        residual = body_residual(outputs["pred_s"], target, body_sensor_mask)
        residual_mean = residual.mean()
        e_align = torch.nn.functional.mse_loss(outputs["E"], residual.detach())
        b_structured, unexplained = structured_boundary(
            outputs=outputs,
            residual=residual.detach(),
            external_mask=external_mask,
            beta_e=float(config.get("beta_e", 0.35)),
            beta_u=float(config.get("beta_u", 1.5)),
            u_mode=str(config.get("u_mode", "rolling")),
            u_window=int(config.get("u_window", 25)),
            u_margin=float(config.get("u_margin", 0.05)),
        )
        outputs["E_residual"] = residual
        outputs["U"] = unexplained
        outputs["B_structured"] = b_structured
        outputs["B"] = b_structured
        b_for_loss = b_structured
        unexplained_mean = unexplained.mean()

    smooth = temporal_smoothness(outputs["H"]) + temporal_smoothness(b_for_loss)
    sparse = entropy_sparse_boundary(b_for_loss)
    lambda_smooth = float(config.get("lambda_smooth", 0.02))
    lambda_sparse = float(config.get("lambda_sparse", 0.005))
    lambda_e_align = float(config.get("lambda_e_align", 0.05))
    loss = pred_loss + lambda_smooth * smooth + lambda_sparse * sparse + lambda_e_align * e_align
    return loss, {
        "prediction_loss": float(pred_loss.detach().cpu()),
        "e_align_loss": float(e_align.detach().cpu()),
        "residual_e_mean": float(residual_mean.detach().cpu()),
        "unexplained_u_mean": float(unexplained_mean.detach().cpu()),
        "smooth_loss": float(smooth.detach().cpu()),
        "sparse_loss": float(sparse.detach().cpu()),
        "loss": float(loss.detach().cpu()),
    }
