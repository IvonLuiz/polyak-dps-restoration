"""Score restorations of the shared ImageNet observations and calibrate the Wiener window."""

from dataclasses import replace
import json
import time

import numpy as np

from data_preparation.prepare_imagenet_noisy import seeds
from denoising import image_metrics
from evaluation.imagenet_measurement import Restoration
from optimization_consistency import project_identity_ball


PROJECTION_C = 1.0              # ball radius sigma * sqrt(PROJECTION_C * n)
PROJECTED_METHODS = ("dps",)    # methods also scored after the final ball projection


def calibrate_wiener(connection, prepared, names, sigma8, runner):
    """Select the local Wiener window by mean PSNR on held-out calibration images."""
    sigma = sigma8 / 255
    candidates = runner.candidates
    scores = dict.fromkeys(candidates, 0.0)
    for index, name in enumerate(names, 1):
        previous = connection.execute(
            "SELECT payload FROM calibration WHERE image = ? AND sigma = ? AND family = 'wiener'",
            (name, sigma8),
        ).fetchone()
        if previous:
            trial_scores = json.loads(previous[0])
        else:
            clean, observed = prepared.load(name), prepared.load(name, sigma8)
            trial_scores = [image_metrics(clean, runner.trial(observed, sigma, window))["psnr_db"]
                            for window in candidates]
            with connection:
                connection.execute("INSERT INTO calibration VALUES (?, ?, ?, ?)",
                                   (name, sigma8, "wiener", json.dumps(trial_scores)))
        for window, score in zip(candidates, trial_scores):
            scores[window] += score
        if index % 10 == 0 or index == len(names):
            print(f"wiener calibration sigma {sigma8}: {index}/{len(names)}", flush=True)
    return {
        "window": max(candidates, key=scores.get),
        "window_mean_psnr": {window: score / len(names) for window, score in scores.items()},
    }


def evaluate(name, sigma8, clean, observed, runner, parameter):
    """Score the observation and every restoration the runner returns.

    @return Rows of metrics and costs, and the estimates keyed by method name.
    """
    sigma = sigma8 / 255
    noise_seed, sampler_seed = seeds(name, sigma8)
    rows, estimates = [], {}

    def record(method, result):
        estimate = result.estimate
        rows.append(dict(
            image=name, sigma_8bit=sigma8, method=method,
            observation_seed=noise_seed, sampler_seed=sampler_seed,
            **image_metrics(clean, estimate),
            discrepancy=float(np.mean((estimate - observed) ** 2) / sigma**2),
            projection_active=result.projection_active, projection_seconds=result.projection_seconds,
            total_seconds=result.seconds, network_calls=result.network_calls,
            input_backwards=result.input_backwards, sampling_steps=result.steps,
            armijo_trials=result.armijo_trials, peak_cuda_mib=result.peak_cuda_mib,
        ))
        estimates[method] = estimate

    record("noisy", Restoration(observed))
    for method, result in runner.restore(observed, sigma, sampler_seed, parameter):
        record(method, result)
        if method in PROJECTED_METHODS:
            started = time.perf_counter()
            radius = sigma * np.sqrt(PROJECTION_C * observed.size)
            projected, active = project_identity_ball(result.estimate, observed, radius)
            projection_time = time.perf_counter() - started
            record(method + "_projection", replace(
                result, estimate=projected, seconds=result.seconds + projection_time,
                projection_active=active, projection_seconds=projection_time,
            ))
    return rows, estimates
