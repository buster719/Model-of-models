from __future__ import annotations

import numpy as np


def _safe_mean(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else 0.0


def _global_mask_attribution(
    boundary: np.ndarray,
    error: np.ndarray | None,
    external_mask: np.ndarray,
    debug: bool,
) -> dict[str, float | list[dict[str, float | int]]]:
    local_boundary = boundary[:, : external_mask.shape[1]]
    active = external_mask > 0
    inactive = ~active
    active_boundary_mean = _safe_mean(local_boundary[active])
    inactive_boundary_mean = _safe_mean(local_boundary[inactive])
    drop = inactive_boundary_mean - active_boundary_mean

    lift = 0.0
    active_t = external_mask.max(axis=1) > 0
    if error is not None:
        err = error.reshape(-1)
        lift = _safe_mean(err[active_t]) - _safe_mean(err[~active_t]) if (~active_t).any() and active_t.any() else 0.0

    result: dict[str, float | list[dict[str, float | int]]] = {
        "disturbance_attribution": float(drop),
        "error_lift": float(lift),
    }
    if not debug:
        return result

    breakdown: list[dict[str, float | int]] = []
    for body_part_id in range(external_mask.shape[1]):
        part_active = external_mask[:, body_part_id] > 0
        active_steps = int(part_active.sum())
        if active_steps == 0:
            continue
        part_active_mean = _safe_mean(local_boundary[part_active, body_part_id])
        part_inactive_mean = _safe_mean(local_boundary[~part_active, body_part_id])
        breakdown.append(
            {
                "body_part_id": body_part_id,
                "active_steps": active_steps,
                "active_ratio": float(active_steps / external_mask.shape[0]),
                "active_boundary_mean": part_active_mean,
                "inactive_boundary_mean": part_inactive_mean,
                "boundary_drop": float(part_inactive_mean - part_active_mean),
            }
        )

    result.update(
        {
            "attribution_method": "global_mask",
            "external_active_elements": float(external_mask.sum()),
            "external_active_ratio": float(external_mask.sum() / external_mask.size),
            "external_active_timesteps": float(active_t.sum()),
            "external_active_timestep_ratio": float(active_t.sum() / len(active_t)),
            "active_boundary_mean": active_boundary_mean,
            "inactive_boundary_mean": inactive_boundary_mean,
            "body_part_breakdown": breakdown,
        }
    )
    return result


def _event_local_attribution(
    boundary: np.ndarray,
    error: np.ndarray | None,
    query_times: np.ndarray,
    perturbation_log: list[dict],
    debug: bool,
    pre_steps: int,
    post_steps: int,
    control_body: int | None,
) -> dict[str, float | list[dict[str, float | int]]]:
    body_count = boundary.shape[1]
    event_rows: list[dict[str, float | int]] = []
    drops: list[float] = []
    target_drops: list[float] = []
    control_drops: list[float] = []
    error_lifts: list[float] = []

    for event_index, event in enumerate(perturbation_log):
        target_body = int(event["body_part_id"])
        if target_body < 0 or target_body >= body_count:
            continue
        center_idx = int(np.argmin(np.abs(query_times - float(event["start"]))))
        start_idx = max(0, center_idx - pre_steps)
        end_idx = min(boundary.shape[0], center_idx + post_steps + 1)
        if end_idx - start_idx < 3:
            continue

        idx = np.arange(start_idx, end_idx)
        pre_mask = idx < center_idx
        event_mask = idx >= center_idx
        if not pre_mask.any() or not event_mask.any():
            continue

        control = control_body
        if control is None:
            control = 0 if target_body != 0 else min(1, body_count - 1)
        if control < 0 or control >= body_count:
            continue

        target_series = boundary[start_idx:end_idx, target_body]
        control_series = boundary[start_idx:end_idx, control]
        target_pre = _safe_mean(target_series[pre_mask])
        control_pre = _safe_mean(control_series[pre_mask])
        target_min = float(target_series[event_mask].min())
        control_min = float(control_series[event_mask].min())
        target_drop = target_pre - target_min
        control_drop = control_pre - control_min
        contrast_drop = target_drop - control_drop

        event_error_lift = 0.0
        if error is not None:
            err = error.reshape(-1)[start_idx:end_idx]
            event_error_lift = _safe_mean(err[event_mask]) - _safe_mean(err[pre_mask])

        drops.append(float(contrast_drop))
        target_drops.append(float(target_drop))
        control_drops.append(float(control_drop))
        error_lifts.append(float(event_error_lift))
        event_rows.append(
            {
                "event_index": event_index,
                "body_part_id": target_body,
                "control_body_id": int(control),
                "center_index": center_idx,
                "window_start_index": start_idx,
                "window_end_index": end_idx - 1,
                "target_pre_mean": float(target_pre),
                "target_min_from_event": float(target_min),
                "target_drop": float(target_drop),
                "control_pre_mean": float(control_pre),
                "control_min_from_event": float(control_min),
                "control_drop": float(control_drop),
                "local_contrast_drop": float(contrast_drop),
                "error_lift": float(event_error_lift),
            }
        )

    if not drops:
        return {"disturbance_attribution": 0.0, "error_lift": 0.0}

    result: dict[str, float | list[dict[str, float | int]]] = {
        "disturbance_attribution": float(np.mean(drops)),
        "error_lift": float(np.mean(error_lifts)) if error_lifts else 0.0,
        "target_boundary_drop_mean": float(np.mean(target_drops)),
        "control_boundary_drop_mean": float(np.mean(control_drops)),
        "event_count": float(len(drops)),
        "positive_event_ratio": float(np.mean(np.asarray(drops) > 0.0)),
    }
    if debug:
        result.update(
            {
                "attribution_method": "event_local_pre_post",
                "pre_steps": float(pre_steps),
                "post_steps": float(post_steps),
                "event_breakdown": event_rows,
            }
        )
    return result


def disturbance_attribution(
    boundary: np.ndarray,
    error: np.ndarray | None = None,
    external_mask: np.ndarray | None = None,
    query_times: np.ndarray | None = None,
    perturbation_log: list[dict] | None = None,
    debug: bool = False,
    pre_steps: int = 10,
    post_steps: int = 10,
    control_body: int | None = None,
    **_: object,
) -> dict[str, float | list[dict[str, float | int]]]:
    if perturbation_log and query_times is not None:
        return _event_local_attribution(
            boundary=boundary,
            error=error,
            query_times=query_times,
            perturbation_log=perturbation_log,
            debug=debug,
            pre_steps=pre_steps,
            post_steps=post_steps,
            control_body=control_body,
        )

    if external_mask is None or external_mask.sum() == 0:
        result: dict[str, float | list[dict[str, float | int]]] = {
            "disturbance_attribution": 0.0,
            "error_lift": 0.0,
        }
        if debug:
            result.update(
                {
                    "external_active_elements": 0.0,
                    "external_active_ratio": 0.0,
                    "external_active_timesteps": 0.0,
                    "external_active_timestep_ratio": 0.0,
                    "active_boundary_mean": 0.0,
                    "inactive_boundary_mean": 0.0,
                    "body_part_breakdown": [],
                }
        )
        return result

    return _global_mask_attribution(boundary, error, external_mask, debug)
