"""DPS runners (fixed scale and Armijo) for the ImageNet benchmark."""

from evaluation.imagenet_measurement import Restoration, measure_cuda


DPS_SCALE = 2.0   # chosen on the calibration split: outputs/dps_scale_calibration_sigma_25_steps_1000
ARMIJO_CONTRACTION = 0.5
ARMIJO_SUFFICIENT_DECREASE = 1e-4
ARMIJO_MAX_TRIALS = 8
VARIANTS = (("dps", False), ("dps_armijo", True))   # (method name, use_armijo)


def measure_dps(torch, sample, steps):
    """Time one DPS run and count network evaluations and input gradients.

    @param torch PyTorch module used for CUDA timing.
    @param sample Zero-argument callable returning a DPS estimate and its trace.
    @param steps Number of scheduled reverse diffusion steps.
    @return The restoration with its measured cost, and the per-step trace.
    """
    (estimate, trace), seconds, memory = measure_cuda(torch, sample)
    trials = sum(row.get("armijo_trials", 0) for row in trace)
    backwards = len(trace)
    return Restoration(estimate, seconds, steps=steps, network_calls=backwards + trials,
                       input_backwards=backwards, armijo_trials=trials, peak_cuda_mib=memory), trace


class DPSRunner:
    """Sample fixed-scale DPS and Armijo DPS with the same seed and measure their cost."""

    def __init__(self, model, torch, steps):
        self.model = model
        self.torch = torch
        self.steps = steps

    def _sample(self, observed, sigma, seed, *, steps, use_armijo):
        from dps_baseline import denoise_dps

        return denoise_dps(
            observed, sigma, self.model, steps=steps, seed=seed, scale=DPS_SCALE,
            use_armijo=use_armijo, initial_scale=DPS_SCALE, progress=False,
            contraction=ARMIJO_CONTRACTION, sufficient_decrease=ARMIJO_SUFFICIENT_DECREASE,
            max_trials=ARMIJO_MAX_TRIALS,
        )

    def warmup(self, observed, sigma, seed, _parameter):
        for _, use_armijo in VARIANTS:
            self._sample(observed, sigma, seed, steps=2, use_armijo=use_armijo)
        self.torch.cuda.synchronize()

    def restore(self, observed, sigma, seed, _parameter):
        for name, use_armijo in VARIANTS:
            def sample():
                return self._sample(observed, sigma, seed, steps=self.steps, use_armijo=use_armijo)

            result, _ = measure_dps(self.torch, sample, self.steps)
            yield name, result
