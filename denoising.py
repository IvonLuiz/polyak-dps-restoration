"""Wiener baselines for y = x + n, n ~ N(0, sigma² I), with images in [0, 1]."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_image(path: Path, mode: str = "L", image_size: int | None = None) -> np.ndarray:
    """Convert and optionally resize the clean reference before adding noise.

    image_size is the square side in pixels; None preserves the native resolution.
    """
    if mode not in ("L", "RGB"):
        raise ValueError("Use mode='L' ou mode='RGB'.")

    with Image.open(path) as image:
        image = image.convert(mode)
        if image_size is not None:
            image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
        return np.asarray(image, dtype=np.float64) / 255.0


def load_rgb_reference(path, image_size=256):
    """Resize the clean RGB reference before adding noise; this is a pilot transform."""
    return load_image(path, mode="RGB", image_size=image_size)


def _image(image):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 1 or not np.isfinite(image).all():
        raise ValueError("Esperada imagem finita H×W ou H×W×C.")
    if image.ndim == 3 and image.shape[-1] != 3:
        raise ValueError("A imagem colorida deve ter três canais RGB.")
    return image


def _sigma(sigma):
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma deve ser finito e não negativo, na escala [0, 1].")


def add_gaussian_noise(clean, sigma, rng):
    """Avoid clipping to preserve the additive Gaussian noise model exactly."""
    _sigma(sigma)
    clean = _image(clean)

    return clean + rng.normal(0.0, sigma, clean.shape)


def wiener_local(noisy, sigma, window=5):
    """Local adaptive Wiener filter with reflected boundaries and known noise variance.

    x_hat = mu_y + max(var_y - sigma², 0) / var_y * (y - mu_y).
    Since it estimates moments from the observation, this filter is not globally linear.
    """
    noisy = _image(noisy)
    _sigma(sigma)

    if not isinstance(window, (int, np.integer)) or window < 1 or window % 2 != 1:
        raise ValueError("window deve ser um inteiro positivo ímpar.")
    if sigma == 0:
        return noisy.copy()

    size = (window, window) if noisy.ndim == 2 else (window, window, 1)

    mean = uniform_filter(noisy, size=size, mode="reflect")
    variance = np.maximum(uniform_filter(noisy**2, size=size, mode="reflect") - mean**2, 0)
    
    signal_variance = np.maximum(variance - sigma**2, 0)
    gain = np.divide(signal_variance, variance, out=np.zeros_like(variance), where=variance > 0)

    return mean + gain * (noisy - mean)


@dataclass(frozen=True)
class SpectralPrior:
    mean: np.ndarray
    power: np.ndarray


def fit_spectral_prior(clean_training_images, power_floor=1e-6):
    """Stationary prior: per-channel spatial mean and average training FFT power.

    The orthonormal FFT keeps white noise power equal to sigma².
    The positive floor ensures an invertible covariance in the MAP objective.
    """
    if not np.isfinite(power_floor) or power_floor <= 0:
        raise ValueError("power_floor deve ser positivo e finito.")

    images = np.stack([_image(image) for image in clean_training_images])

    # statistics
    mean = images.mean(axis=(0, 1, 2))
    spectra = np.fft.fft2(images - mean, axes=(1, 2), norm="ortho")
    power = np.maximum(
        np.mean(np.abs(spectra)**2, axis=0), # mean power spectrum
        power_floor
    )

    return SpectralPrior(mean=mean, power=power)


def wiener_spectral(noisy, sigma, prior):
    """LMMSE with a fixed prior; MAP = MMSE under the assumed Gaussian model.

    Matrix form (signals represented as column vectors):
        S_hat = mu_S + R_SS @ inv(R_SS + sigma_N² I) @ (X - mu_S)
    R_SS is the covariance of the centered clean signal S; X is the observation.

    Spectral form for a stationary prior with periodic boundaries:
        H(f) = S_SS(f) / (S_SS(f) + sigma_N²)
        S_hat = mu_S + F_inverse[H(f) * F(X - mu_S)(f)]
    F is the orthonormal 2D FFT; multiplication is frequency by frequency.
    Zero-mean additive noise implies mu_X = mu_S.

    Code mapping: noisy = X, sigma = sigma_N, prior.mean = mu_S,
    and prior.power = the training estimate of S_SS(f).
    """
    noisy = _image(noisy)
    _sigma(sigma)

    if noisy.shape != prior.power.shape:
        raise ValueError("Imagem e prior devem ter a mesma forma.")
    if sigma == 0:
        return noisy.copy()

    spectrum = np.fft.fft2(noisy - prior.mean, axes=(0, 1), norm="ortho")
    gain = prior.power / (prior.power + sigma**2)

    return prior.mean + np.fft.ifft2(gain * spectrum, axes=(0, 1), norm="ortho").real


def gaussian_map_objective(estimate, noisy, sigma, prior):
    """Gaussian data fidelity plus quadratic regularization from the spectral prior."""
    _sigma(sigma)
    if sigma == 0:
        raise ValueError("O objetivo MAP requer sigma > 0.")
    spectrum = np.fft.fft2(estimate - prior.mean, axes=(0, 1), norm="ortho")
    return float(0.5 * np.sum((estimate - noisy)**2) / sigma**2
                 + 0.5 * np.sum(np.abs(spectrum)**2 / prior.power))


def gaussian_map_gradient(estimate, noisy, sigma, prior):
    _sigma(sigma)
    if sigma == 0:
        raise ValueError("O gradiente MAP requer sigma > 0.")
    spectrum = np.fft.fft2(estimate - prior.mean, axes=(0, 1), norm="ortho")
    regularizer = np.fft.ifft2(spectrum / prior.power, axes=(0, 1), norm="ortho").real
    return (estimate - noisy) / sigma**2 + regularizer


def image_metrics(clean, estimate):
    """Compute metrics without clipping; data_range=1 matches the reference scale."""
    clean, estimate = _image(clean), _image(estimate)
    if clean.shape != estimate.shape or min(clean.shape[:2]) < 7:
        raise ValueError("Formas devem coincidir e a imagem deve ter pelo menos 7×7 pixels.")
    return {
        "mse": float(np.mean((clean - estimate)**2)),
        "psnr_db": float(peak_signal_noise_ratio(clean, estimate, data_range=1.0)),
        "ssim": float(structural_similarity(clean, estimate, data_range=1.0,
                                             channel_axis=-1 if clean.ndim == 3 else None)),
    }
