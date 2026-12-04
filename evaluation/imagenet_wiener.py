"""Evaluate local and spectral Wiener filters on ImageNet."""

import time

import numpy as np

from data_preparation.prepare_imagenet_noisy import load_clean
from denoising import SpectralPrior, wiener_local, wiener_spectral
from evaluation.imagenet_measurement import Restoration


WINDOW_CANDIDATES = (3, 5, 7, 9)


def streaming_prior(images, names):
    """Fit the per-channel mean and centered spectrum with bounded memory.

    @param images Directory containing the ImageNet JPEGs.
    @param names Filenames selected for prior estimation.
    @return The spectral Wiener prior for RGB256 images.
    """
    power = np.zeros((256, 256, 3))
    mean = np.zeros(3)
    for name in names:
        image = load_clean(images / name)
        mean += image.mean(axis=(0, 1))
        power += np.abs(np.fft.fft2(image, axes=(0, 1), norm="ortho")) ** 2
    mean /= len(names)
    power /= len(names)
    # Centering by a constant affects only the DC coefficient.
    power[0, 0] -= (256 * mean) ** 2
    return SpectralPrior(mean=mean, power=np.maximum(power, 1e-6))


class WienerRunner:
    """Calibrate the local window and apply both Wiener filters."""

    parameter = "window"
    candidates = WINDOW_CANDIDATES
    project = False

    def __init__(self, prior):
        self.prior = prior

    def trial(self, observed, sigma, seed, window):
        return wiener_local(observed, sigma, window)

    def warmup(self, observed, sigma, seed, window):
        wiener_local(observed, sigma, window)
        wiener_spectral(observed, sigma, self.prior)

    def restore(self, observed, sigma, seed, window):
        started = time.perf_counter()
        local = wiener_local(observed, sigma, window)
        yield "wiener_local", Restoration(local, time.perf_counter() - started)

        started = time.perf_counter()
        spectral = wiener_spectral(observed, sigma, self.prior)
        yield "wiener_spectral", Restoration(spectral, time.perf_counter() - started)
