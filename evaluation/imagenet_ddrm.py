"""Evaluate DDRM on ImageNet."""

from evaluation.imagenet_measurement import Restoration, measure_cuda


DDRM_STEPS = 20
DDRM_ETA = 0.85
DDRM_ETA_B = 1.0


class DDRMRunner:
    """Sample and measure the unconditional DDRM restoration."""

    candidates = ()
    project = True

    def __init__(self, model, torch):
        self.model = model
        self.torch = torch

    def _sample(self, observed, sigma, seed):
        from ddrm_baseline import denoise_ddrm

        return denoise_ddrm(observed, sigma, self.model, steps=DDRM_STEPS, seed=seed,
                            eta=DDRM_ETA, eta_b=DDRM_ETA_B)

    def warmup(self, observed, sigma, seed, parameter):
        self._sample(observed, sigma, seed)
        self.torch.cuda.synchronize()

    def restore(self, observed, sigma, seed, parameter):
        estimate, seconds, memory = measure_cuda(
            self.torch, lambda: self._sample(observed, sigma, seed))
        yield "ddrm", Restoration(estimate, seconds, steps=DDRM_STEPS,
                                  network_calls=DDRM_STEPS, peak_cuda_mib=memory)
