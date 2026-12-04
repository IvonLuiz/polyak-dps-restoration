"""Load shared ImageNet cases, calibrate runners, and score their restorations."""

from dataclasses import replace
import json
import time

import numpy as np

from data_preparation.prepare_imagenet_noisy import load_clean, make_observation, seeds
from denoising import image_metrics
from evaluation.imagenet_measurement import Restoration
from optimization_consistency import project_identity_ball


PROJECTION_C = 1.0


def load_case(images, prepared, name, sigma8):
    """Read the prepared pair or use the original deterministic generation."""
    if prepared is not None:
        return prepared.load(name), prepared.load(name, sigma8)
    clean = load_clean(images / name)
    return clean, make_observation(clean, name, sigma8)


def calibrate_wiener(connection, images, names, sigma8, runner, *, prepared=None):
    """Select the local Wiener window by mean PSNR on held-out images."""
    sigma = sigma8 / 255
    candidates = runner.candidates
    scores = dict.fromkeys(candidates, 0.0)
    for index, name in enumerate(names, 1):
        previous = connection.execute(
            "SELECT payload FROM calibration WHERE image = ? AND sigma = ? AND family = 'wiener'",
            (name, sigma8),
        ).fetchone()
        if previous:
            trial_scores, _ = json.loads(previous[0])
        else:
            clean, observed = load_case(images, prepared, name, sigma8)
            _, sampler_seed = seeds(name, sigma8)
            trial_scores = [
                image_metrics(clean, runner.trial(observed, sigma, sampler_seed, candidate))["psnr_db"]
                for candidate in candidates
            ]
            # Keep the original SQLite payload format for completed Wiener calibration.
            with connection:
                connection.execute("INSERT INTO calibration VALUES (?, ?, ?, ?)",
                                   (name, sigma8, "wiener", json.dumps([trial_scores, []])))
        for candidate, score in zip(candidates, trial_scores):
            scores[candidate] += score
        if index % 10 == 0 or index == len(names):
            print(f"wiener calibration sigma {sigma8}: {index}/{len(names)}", flush=True)
    return {
        "window": max(candidates, key=scores.get),
        "window_mean_psnr": {candidate: score / len(names) for candidate, score in scores.items()},
    }


def evaluate(name, sigma8, clean, observed, runner, parameter, *, projection_methods=None):
    """Score the shared observation and the restorations returned by one runner."""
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
        if runner.project and (projection_methods is None or method in projection_methods):
            started = time.perf_counter()
            radius = sigma * np.sqrt(PROJECTION_C * observed.size)
            projected, active = project_identity_ball(result.estimate, observed, radius)
            projection_time = time.perf_counter() - started
            record(method + "_projection", replace(
                result, estimate=projected, seconds=result.seconds + projection_time,
                projection_active=active, projection_seconds=projection_time,
            ))
    return rows, estimates
