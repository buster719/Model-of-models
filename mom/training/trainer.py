from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from mom.data.dataset import WormTrajectoryDataset
from mom.models.gru_model import GRUBodyStateModel
from mom.models.lnn_model import LNNBodyStateModel
from mom.models.neural_ode_model import NeuralODEBodyStateModel
from mom.models.ncps_model import CfCBodyStateModel, LTCBodyStateModel, NCPCfCBodyStateModel, NCPLTCBodyStateModel
from mom.models.topological_ncp_model import TopologicalNCPCfCBodyStateModel
from mom.models.transformer_model import TransformerBodyStateModel
from mom.training.losses import total_loss
from mom.viz.plot_boundary import plot_boundary, plot_prediction_error


def build_model(model_name: str, metadata: dict, input_dim: int, hidden_dim: int) -> torch.nn.Module:
    kwargs = {
        "input_dim": input_dim,
        "sensor_dim": int(metadata["sensor_dim"]),
        "action_dim": int(metadata["action_dim"]),
        "body_parts": int(metadata["segments"]),
        "hidden_dim": hidden_dim,
    }
    if model_name == "gru":
        return GRUBodyStateModel(**kwargs)
    if model_name == "transformer":
        return TransformerBodyStateModel(**kwargs)
    if model_name == "lnn":
        return LNNBodyStateModel(**kwargs)
    if model_name == "lnn_placeholder":
        return LNNBodyStateModel(**kwargs)
    if model_name == "cfc":
        return CfCBodyStateModel(**kwargs)
    if model_name == "ltc":
        return LTCBodyStateModel(**kwargs)
    if model_name == "ncp_cfc":
        return NCPCfCBodyStateModel(**kwargs)
    if model_name == "ncp_ltc":
        return NCPLTCBodyStateModel(**kwargs)
    if model_name == "topo_ncp_cfc":
        return TopologicalNCPCfCBodyStateModel(**kwargs, metadata=metadata)
    if model_name == "neural_ode":
        return NeuralODEBodyStateModel(**kwargs)
    raise ValueError(f"Unknown model: {model_name}")


def train_model(model_name: str, config: dict) -> dict[str, float]:
    if "seed" in config.get("training", {}):
        seed = int(config["training"]["seed"])
        np.random.seed(seed)
        torch.manual_seed(seed)
    dataset = WormTrajectoryDataset(
        config["data"]["events_path"],
        config["data"]["metadata_path"],
        config["data"]["trajectory_path"],
    )
    sample = dataset[0]
    output_dir = Path(config["training"].get("output_dir", f"outputs/runs/{model_name}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    features = sample["features"]
    query_times = sample["query_times"]
    target = sample["target"]
    action_future = sample["action_future"]
    body_sensor_mask = sample["body_sensor_mask"]
    external_mask = sample["external_mask"]

    model = build_model(model_name, dataset.metadata, features.shape[1], int(config["training"].get("hidden_dim", 96)))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"].get("lr", 1e-3)))
    epochs = int(config["training"].get("epochs", 8))
    last_metrics: dict[str, float] = {}

    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        outputs = model.predict(features, query_times, action_future)
        loss, metrics = total_loss(
            outputs,
            target,
            config.get("loss", {}),
            body_sensor_mask=body_sensor_mask,
            external_mask=external_mask,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_metrics = {"epoch": epoch + 1, **metrics}
        print(f"epoch={epoch + 1} prediction_loss={metrics['prediction_loss']:.6f} loss={metrics['loss']:.6f}")

    with torch.no_grad():
        outputs = model.predict(features, query_times, action_future)
        _, final_metrics = total_loss(
            outputs,
            target,
            config.get("loss", {}),
            body_sensor_mask=body_sensor_mask,
            external_mask=external_mask,
        )
        last_metrics.update({f"final_{key}": value for key, value in final_metrics.items()})
        error = (outputs["pred_s"] - target).pow(2).mean(dim=1).sqrt().cpu().numpy()
        boundary = outputs["B"].cpu().numpy()
        e_residual = outputs.get("E_residual", outputs["E"]).cpu().numpy()
        unexplained = outputs.get("U", torch.zeros_like(outputs["E"])).cpu().numpy()

    torch.save({"model": model.state_dict(), "metadata": dataset.metadata, "model_name": model_name}, output_dir / "checkpoint.pt")
    np.save(output_dir / "prediction_error.npy", error)
    np.save(output_dir / "boundary.npy", boundary)
    np.save(output_dir / "body_residual_e.npy", e_residual)
    np.save(output_dir / "unexplained_u.npy", unexplained)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(last_metrics, handle, indent=2)
    plot_prediction_error(query_times.numpy(), error, output_dir / "prediction_error.png")
    plot_boundary(query_times.numpy(), boundary, output_dir / "boundary.png")
    return last_metrics
