"""Evaluate fixed-scale DPS and the Armijo variant on ImageNet."""

from evaluation.imagenet_measurement import Restoration, measure_cuda


DPS_SCALE = 0.4
ARMIJO_CONTRACTION = 0.5
ARMIJO_SUFFICIENT_DECREASE = 1e-4
ARMIJO_MAX_TRIALS = 8


def measure_dps(torch, sample, steps):
    """Time one DPS run and count network evaluations and input gradients.

    @param torch PyTorch module used for CUDA timing.
    @param sample Zero-argument callable returning a DPS estimate and its trace.
    @param steps Number of scheduled reverse diffusion steps.
    @return The restoration with its measured cost and the per-step trace.
    """
    (estimate, trace), seconds, memory = measure_cuda(torch, sample)
    trials = sum(row.get("armijo_trials", 0) for row in trace)
    backwards = len(trace)
    return Restoration(estimate, seconds, steps=steps, network_calls=backwards + trials,
                       input_backwards=backwards, armijo_trials=trials, peak_cuda_mib=memory), trace


class DPSRunner:
    """Sample and measure DPS with a shared fixed scale and Armijo start."""

    def __init__(self, model, torch, steps, *, reference=False):
        self.model = model
        self.torch = torch
        self.steps = steps
        self.reference = reference
        self.project = not reference

    def _sample(self, observed, sigma, seed, *, steps, use_armijo=False):
        from dps_baseline import denoise_dps

        return denoise_dps(
            observed, sigma, self.model, steps=steps, seed=seed, scale=DPS_SCALE,
            use_armijo=use_armijo, initial_scale=DPS_SCALE, progress=False,
            contraction=ARMIJO_CONTRACTION, sufficient_decrease=ARMIJO_SUFFICIENT_DECREASE,
            max_trials=ARMIJO_MAX_TRIALS,
        )

    def _variants(self):
        if self.reference:
            return (("dps_1000", False),)
        return (("dps", False), ("dps_armijo", True))

    def warmup(self, observed, sigma, seed, _parameter):
        for _, use_armijo in self._variants():
            self._sample(observed, sigma, seed, steps=2, use_armijo=use_armijo)
        self.torch.cuda.synchronize()

    def restore(self, observed, sigma, seed, _parameter):
        for name, use_armijo in self._variants():
            def sample():
                return self._sample(observed, sigma, seed, steps=self.steps,
                                    use_armijo=use_armijo)

            result, _ = measure_dps(self.torch, sample, self.steps)
            yield name, result
