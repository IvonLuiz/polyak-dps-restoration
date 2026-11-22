"""DPS for identity degradation, using the shared epsilon/learned-range model.

Independent implementation of DDPM proposals and the official DPS Gaussian
conditioning rule: subtract scale * grad_z ||X_model - S_hat(z)||_2.
References: github.com/DPS2022/diffusion-posterior-sampling, specifically
condition_methods.py, gaussian_diffusion.py and posterior_mean_variance.py.
No training, SVD, squared-residual replacement, or final-output clipping.
"""

from contextlib import contextmanager
from types import MethodType
from torch.utils.checkpoint import checkpoint
import numpy as np
import torch
from tqdm.auto import tqdm


def diffusion_schedule(steps=1000):
    """Respaced DDPM coefficients, preserving the original 1000-step alpha bars."""
    if isinstance(steps, bool) or not isinstance(steps, int) or not 2 <= steps <= 1000:
        raise ValueError("steps must be an integer between 2 and 1000.")

    # Forward noise schedule: beta_t linearly spaced in [1e-4, 0.02],
    # alpha_t = 1 - beta_t, and cumulative product alpha_bar_t = prod_{s=1..t} alpha_s
    original_alpha = np.cumprod(1 - np.linspace(0.0001, 0.02, 1000))    # 

    # Match single-section spacing in the official implementation.
    indices, position = [], 0.0
    for _ in range(steps):
        indices.append(round(position))
        position += 999 / (steps - 1)

    alpha_bar = original_alpha[indices]
    previous = np.r_[1.0, alpha_bar[:-1]]   # alpha_bar_{t-1}
    beta = 1 - alpha_bar / previous         # beta_t = 1 - (alpha_bar_t / alpha_bar_{t-1})

    # Reverse posterior variance: beta_tilde_t = ((1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)) * beta_t
    posterior_var = beta * (1 - previous) / (1 - alpha_bar)

    return {
        "timesteps": np.array(indices), "alpha_bar": alpha_bar,
        "coef_clean": beta * np.sqrt(previous) / (1 - alpha_bar),
        "coef_state": (1 - previous) * np.sqrt(1 - beta) / (1 - alpha_bar),
        "min_log": np.log(np.r_[posterior_var[1], posterior_var[1:]]),
        "max_log": np.log(beta),
    }


def ddpm_prediction(x_t, output, schedule, index, clip_denoised=True):
    """Return proposal mean, log variance and differentiable clean prediction."""
    if output.shape != (x_t.shape[0], 6, *x_t.shape[2:]):
        raise ValueError("Expected six model channels: RGB epsilon and RGB variance.")

    # Split network output into noise prediction eps_theta(x_t, t) and learned variance logits v
    epsilon, variance_values = output.chunk(2, dim=1)
    alpha = schedule["alpha_bar"][index]

    # Compute the clean image (x_hat_0) estimate
    # Eq. (9) in DPS (Tweedie's formula for Variance-Preserving DDPM):
    # x_hat_0 = E[x_0 | x_t] = (x_t - sqrt(1 - alpha_bar_t) * eps_theta(x_t, t)) / sqrt(alpha_bar_t)
    #                        = (x_t / sqrt(alpha_bar_t)) - sqrt(1 / alpha_bar_t - 1) * eps_theta(x_t, t)
    # (In score notation s_theta = -eps_theta / sqrt(1 - alpha_bar_t), Eq. (9) is:
    #  x_hat_0 = (x_t + (1 - alpha_bar_t) * s_theta(x_t, t)) / sqrt(alpha_bar_t))
    x_hat_0 = x_t / alpha.sqrt() - (1 / alpha - 1).sqrt() * epsilon
    if clip_denoised:
        x_hat_0 = x_hat_0.clamp(-1, 1)

    # Reverse DDPM posterior mean:
    # mu_theta(x_t, t) = coef_x0 * x_hat_0 + coef_xt * x_t
    mu_theta = schedule["coef_clean"][index] * x_hat_0 + schedule["coef_state"][index] * x_t    # mean
    # Learned diagonal log-variance interpolation (Nichol & Dhariwal, 2021):
    # log_var = ((v + 1) / 2) * log(beta_t) + (1 - (v + 1) / 2) * log(beta_tilde_t)
    fraction = (variance_values + 1) / 2
    log_var = fraction * schedule["max_log"][index] + (1 - fraction) * schedule["min_log"][index]

    return mu_theta, log_var, x_hat_0 


def measurement_gradient(state, clean_prediction, observed):
    """Compute grad_{x_t} ||y - A(x_hat_0(x_t))||_2 for identity operator A(x) = x.

    In DPS (Eq. 12 & Algorithm 1), the Gaussian log-likelihood gradient is:
        grad_{x_t} log p(y | x_hat_0) = -(1 / sigma_y^2) * grad_{x_t} ||y - A(x_hat_0)||_2^2
    Setting the step size zeta_t = zeta' / ||y - A(x_hat_0)||_2 (Algorithm 1, line 9)
    cancels the factor 2 * ||y - A(x_hat_0)||_2, leaving the unsquared L2 norm gradient:
        grad_{x_t} ||y - x_hat_0(x_t)||_2
    """
    residual_norm = torch.linalg.vector_norm(observed - clean_prediction)   # distance
    grad_xt, = torch.autograd.grad(residual_norm, state)   #grad_xt 
    return grad_xt, residual_norm.detach()


def _attention_forward(self, state):
    """Use modern checkpointing, which supports frozen weights and autograd.grad."""
    return checkpoint(self._forward, state, use_reentrant=False)


@contextmanager
def frozen_model(model):
    """Freeze weights temporarily while retaining gradients with respect to inputs."""
    flags = [p.requires_grad for p in model.parameters()]
    training = model.training
    patched = []

    # The vendored U-Net's legacy attention checkpoint differentiates frozen
    # parameters internally, which fails. Replace only its checkpoint wrapper.
    for module in model.modules():
        if type(module).__module__ == "guided_diffusion.unet" and type(module).__name__ == "AttentionBlock":
            patched.append((module, module.__dict__.get("forward")))
            module.forward = MethodType(_attention_forward, module)
    try:
        model.eval()
        model.requires_grad_(False)
        yield
    finally:
        for parameter, flag in zip(model.parameters(), flags):
            parameter.requires_grad_(flag)
        model.train(training)
        for module, previous in patched:
            if previous is None:
                del module.forward
            else:
                module.forward = previous


def sample_dps_identity(observed, sigma_model, model, *, steps=1000, seed=123,
                        scale=1.0, clip_denoised=True, progress=True):
    """Sample from p(x_0 | y) for noisy identity measurement y = x_0 + n, n ~ N(0, sigma_y^2 * I).

    Implements Algorithm 1 (DPS - Gaussian) from Chung et al. (ICLR 2023):
        1. Sample initial noise x_N ~ N(0, I)
        2. For i = N - 1 down to 0:
            - Estimate x_hat_0 via Tweedie's formula (Eq. 9)
            - Sample unconditional proposal x'_{i-1} ~ N(mu_theta(x_i, i), Sigma_theta(x_i, i))
            - Update: x_{i-1} = x'_{i-1} - zeta' * grad_{x_i} ||y - x_hat_0(x_i)||_2
    """
    coefficients = diffusion_schedule(steps)

    if observed.ndim != 4 or observed.shape[0:2] != (1, 3) or observed.shape[2] != observed.shape[3]:
        raise ValueError("Expected one square RGB observation with shape (1, 3, H, H).")
    if not observed.is_floating_point() or not torch.isfinite(observed).all():
        raise ValueError("Observation must be finite and floating point.")
    if not np.isfinite(sigma_model) or sigma_model < 0:
        raise ValueError("sigma_model must be nonnegative and finite.")
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("scale must be nonnegative and finite.")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("DPS requires input gradients; do not use torch.inference_mode().")
    if sigma_model == 0:
        return observed.detach().clone(), []

    device = observed.device
    observed = observed.detach()
    schedule = {key: torch.as_tensor(value, device=device,
                dtype=torch.long if key == "timesteps" else observed.dtype)
                for key, value in coefficients.items()}
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    trace = []
    
    with torch.random.fork_rng(devices=devices), frozen_model(model), torch.enable_grad():
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)

        # Algorithm 1, line 1: x_N ~ N(0, I)
        x_t = torch.randn_like(observed)    # current state x_t, initialized to x_N ~ N(0, I)

        # Algorithm 1, line 2: iterate backwards from t = T - 1 down to 0
        for index in tqdm(range(steps - 1, -1, -1), disable=not progress, desc="DPS"):
            x_t = x_t.detach().requires_grad_(True)
            time = schedule["timesteps"][index].reshape(1)  # t

            # Algorithm 1, lines 3-4: evaluate noise/score model eps_theta(x_t, t) and Tweedie x_hat_0
            output = model(x_t, time)
            mean, log_var, x_hat_0 = ddpm_prediction(x_t, output, schedule, index, clip_denoised)

            # Compute grad_{x_t} ||y - x_hat_0(x_t)||_2 for likelihood guidance
            gradient, residual_norm = measurement_gradient(x_t, x_hat_0, observed)
    
            with torch.no_grad():
                # Algorithm 1, lines 5-7: unconditional DDPM reverse step
                # x'_{t-1} = mu_theta(x_t, t) + sigma_t * z, where z ~ N(0, I) for t > 0
                x_prime_prev = mean.detach()    # proposal
                if index > 0:
                    z = torch.randn_like(x_t)
                    x_prime_prev = x_prime_prev + (0.5 * log_var.detach()).exp() * z

                # Algorithm 1, lines 8-9: DPS posterior conditioning step
                # x_{t-1} = x'_{t-1} - \zeta' \nabla_{x_t} ||y - \hat{x}_0(x_t)||_2
                x_t = x_prime_prev - scale * gradient
    
                if not torch.isfinite(x_t).all():
                    raise FloatingPointError(f"Non-finite DPS state at timestep {int(time.item())}.")
                trace.append({
                    "timestep": int(time.item()),
                    "residual_norm": residual_norm.item(),
                    "gradient_norm": gradient.norm().item(),
                })
            
            # Release each graph rather than retaining the sampling trajectory.
            del output, mean, log_var, x_hat_0, gradient
    
    # Returns final restored sample x_0
    return x_t.detach(), trace


def denoise_dps(observed, sigma, model, *, steps=1000, seed=123, scale=1.0,
                clip_denoised=True, progress=True):
    """Restore one RGB256 NumPy observation; return unclipped image and diagnostics."""
    observed = np.asarray(observed, dtype=np.float32)
    if observed.shape != (256, 256, 3):
        raise ValueError("The pretrained model requires a 256x256 RGB observation.")
    device = next(model.parameters()).device

    # Scale image y from [0, 1] to [-1, 1] and noise std sigma_y accordingly
    y_tensor = torch.from_numpy(observed).permute(2, 0, 1).unsqueeze(0).to(device)
    sample, trace = sample_dps_identity(
        2 * y_tensor - 1,
        2 * sigma,
        model,
        steps=steps,
        seed=seed,
        scale=scale,
        clip_denoised=clip_denoised,
        progress=progress,
    )

    # Map restored x_0 from [-1, 1] back to [0, 1]
    x_0_np = ((sample[0].permute(1, 2, 0) + 1) / 2).cpu().numpy().astype(np.float64)
    return x_0_np, trace
