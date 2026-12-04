"""Quadratic penalty and discrepancy projection for periodic inverse problems.

The operator A is represented by its 2-D orthonormal-FFT response. Arrays may
be grayscale HxW or color HxWxC; the same spatial operator is used per channel.
No metric or returned estimate is clipped.
"""

from dataclasses import dataclass

import numpy as np


def _arrays(reference, measurement, response):
    """Normalize and validate the inputs.

    @param reference Candidate image in HxW or HxWxC layout.
    @param measurement Observed image of the same shape.
    @param response HxW frequency response of the periodic operator.
    @return Validated arrays as (float64 reference, float64 measurement, complex128 response).
    """
    reference = np.asarray(reference, dtype=np.float64)
    measurement = np.asarray(measurement, dtype=np.float64)
    response = np.asarray(response, dtype=np.complex128)

    if reference.shape != measurement.shape or reference.ndim not in (2, 3):
        raise ValueError("reference and measurement must have matching HxW or HxWxC shapes.")
    if response.shape != reference.shape[:2]:
        raise ValueError("response must match the two spatial dimensions.")
    if not (np.isfinite(reference).all() and np.isfinite(measurement).all()
            and np.isfinite(response).all()):
        raise ValueError("All inputs must be finite.")

    return reference, measurement, response


def apply_operator(image, response):
    """Apply a periodic linear operator independently to each image channel.

    @param image Input image in HxW or HxWxC layout.
    @param response HxW frequency response applied to every channel.
    @return Real image after applying the operator.
    """
    image = np.asarray(image, dtype=np.float64)
    response = np.asarray(response, dtype=np.complex128)

    if image.ndim not in (2, 3) or response.shape != image.shape[:2]:
        raise ValueError("Expected an HxW[ xC] image and an HxW response.")

    return np.fft.ifft2(
        response[..., None] * np.fft.fft2(image, axes=(0, 1), norm="ortho")
        if image.ndim == 3 else response * np.fft.fft2(image, norm="ortho"),
        axes=(0, 1), norm="ortho",
    ).real  # return the real part of the inverse FFT to ensure the output is a real-valued image.


def residual_energy(estimate, measurement, response):
    """Return ||A * estimate - measurement||_2 squared without normalization.

    @param estimate Candidate image before applying the operator.
    @param measurement Observed image in the same intensity units.
    @param response HxW frequency response of the measurement operator.
    @return Squared residual norm summed across pixels and channels.
    """
    residual = apply_operator(estimate, response) - measurement
    return float(np.sum(residual**2))


def penalized_correction(reference, measurement, response, weight):
    r"""Solve min_x 0.5||x-z||^2 + weight/2 ||Ax-y||^2 in closed form.
    Returns the real part of the inverse Fourier transform of the solution.
    
    Computes the closed-form Wiener-like Fourier update with equation:
    x_hat(w) = (z_hat(w) + weight * conj(A_hat(w)) * y_hat(w)) / (1 + weight * |A_hat(w)|^2)
    where z_hat, y_hat, and A_hat are the Fourier transforms of the reference, measurement, 
    and response, respectively. The solution is computed in the frequency domain and then
    transformed back to the spatial domain using the inverse Fourier transform.

    @param reference Starting restoration the solution should stay close to.
    @param measurement Observed image.
    @param response HxW frequency response of the measurement operator.
    @param weight Nonnegative coefficient of half the squared measurement residual.
    @return Real corrected image with the same shape as reference.
    """
    reference, measurement, response = _arrays(reference, measurement, response)

    if not np.isfinite(weight) or weight < 0:
        raise ValueError("weight must be nonnegative and finite.")
    if weight == 0:
        return reference.copy()

    # get the Fourier transforms of the reference and measurement
    # orthonormal FFT is used to ensure that the energy of the signal is preserved in the frequency domain.
    z_spectrum = np.fft.fft2(reference, axes=(0, 1), norm="ortho")
    y_spectrum = np.fft.fft2(measurement, axes=(0, 1), norm="ortho")

    channel = None if reference.ndim == 2 else (..., None)
    response_c = response if channel is None else response[..., None]

    # The closed-form solution is derived from the first-order optimality condition of the objective function.
    # The solution can be expressed in the frequency domain as:
    denominator = 1 + weight * np.abs(response_c)**2
    corrected = (z_spectrum + weight * np.conj(response_c) * y_spectrum) / denominator

    return np.fft.ifft2(corrected, axes=(0, 1), norm="ortho").real


@dataclass(frozen=True)
class BallProjection:
    estimate: np.ndarray
    multiplier: float
    active: bool
    iterations: int
    residual_energy: float


def project_identity_ball(estimate, observed, radius):
    """Project an image onto the identity measurement discrepancy ball.

    @param estimate Restoration to project.
    @param observed Noisy observation at the center of the ball.
    @param radius Nonnegative radius in the same intensity units as the images.
    @return Tuple of the projected image and whether the projection moved it.
    """
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be nonnegative and finite.")
    estimate = np.asarray(estimate, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    if estimate.shape != observed.shape:
        raise ValueError("estimate and observed must have the same shape.")
    residual = estimate - observed
    norm = np.sqrt(np.sum(residual**2))
    if norm <= radius:
        return estimate, False
    return observed + (radius / norm) * residual, True


def discrepancy_ball_projection(reference, measurement, response, tau, *,
                                relative_tolerance=1e-12, max_iterations=100):
    r"""Project z onto {x: ||Ax-y||^2 <= tau} using KKT and bisection.

    The multiplier mu solves x(mu)=(I+mu A*A)^-1(z+mu A*y). If z is already
    feasible, the Euclidean projection is z and mu=0.

    @param reference Restoration to project.
    @param measurement Observed image.
    @param response HxW frequency response of the measurement operator.
    @param tau Upper bound on the squared measurement residual.
    @param relative_tolerance Tolerance scaled by max(tau, 1) for checking the boundary.
    @param max_iterations Maximum number of bisection iterations after bracketing.
    @return BallProjection with the estimate, KKT multiplier, whether correction was needed, iteration count, and squared residual.
    """
    reference, measurement, response = _arrays(reference, measurement, response)
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("tau must be nonnegative and finite.")
    if not 0 < relative_tolerance < 1 or max_iterations < 1:
        raise ValueError("Invalid bisection controls.")

    # The Complementary Slackness Test
    # if ||Ax-y||^2 <= tau, then the constraint is inactive and the projection is simply z.
    initial = residual_energy(reference, measurement, response)
    if initial <= tau:
        # inactive constraints, so return with mu=0 and no iterations.
        return BallProjection(reference.copy(), 0.0, False, 0, initial)

    if tau == 0:
        raise ValueError("Use a positive discrepancy radius for noisy measurements.")

    # active constraints, so we must find a positive multiplier la grange multiplier.
    def evaluate(la_grange_multiplier):
        estimate = penalized_correction(reference, measurement, response, la_grange_multiplier) # x(mu)
        return estimate, residual_energy(estimate, measurement, response)   # x(mu), ||Ax(mu) - y||^2

    # Find a high multiplier that produces a feasible estimate. The bisection will 
    # then search between 0 and this high multiplier to find the correct multiplier
    # that satisfies the constraint.
    low, high = 0.0, 1.0
    estimate, energy = evaluate(high)
    while energy > tau and high < np.finfo(np.float64).max / 4:
        low, high = high, 2 * high
        estimate, energy = evaluate(high)
    # Slater's condition: if the energy is still greater than tau after increasing the multiplier,
    # it indicates that the discrepancy ball does not intersect the operator range numerically.
    if energy > tau:
        raise ValueError("Slater's condition violated: The discrepancy ball does not intersect the operator range numerically.")

    # Bisection search for the multiplier that satisfies the KKT conditions.
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        middle = (low + high) / 2
        candidate, candidate_energy = evaluate(middle)

        if candidate_energy > tau:
            low = middle
        else:
            high, estimate, energy = middle, candidate, candidate_energy

        if abs(energy - tau) <= relative_tolerance * max(tau, 1.0):
            break

    return BallProjection(estimate, high, True, iterations, energy)


def kkt_diagnostics(reference, projection, measurement, response, tau):
    """Evaluate primal feasibility, stationarity and complementarity residuals.

    @param reference Starting restoration used in the projection.
    @param projection BallProjection to check.
    @param measurement Observed image.
    @param response HxW frequency response of the measurement operator.
    @param tau Upper bound on the squared measurement residual.
    @return Dictionary with primal violation, stationarity norm, and absolute complementarity residual.
    """
    reference, measurement, response = _arrays(reference, measurement, response)
    estimate = projection.estimate
    residual = apply_operator(estimate, response) - measurement

    adjoint = np.fft.ifft2(
        np.conj(response[..., None] if estimate.ndim == 3 else response)
        * np.fft.fft2(residual, axes=(0, 1), norm="ortho"),
        axes=(0, 1), norm="ortho",
    ).real

    stationarity = estimate - reference + projection.multiplier * adjoint
    energy = float(np.sum(residual**2))

    return {
        "primal_violation": max(energy - tau, 0.0),
        "stationarity_norm": float(np.linalg.norm(stationarity)),
        "complementarity_abs": abs(projection.multiplier * (energy - tau)),
    }
