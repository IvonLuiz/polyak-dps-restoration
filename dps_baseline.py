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

from optimization_line_search import armijo_backtracking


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


def armijo_local_scale(state, observed, model, schedule, index, gradient,
                       objective, *, initial_scale=1.0, contraction=0.5,
                       sufficient_decrease=1e-4, max_trials=8,
                       clip_denoised=True):
    """Choose a local DPS scale using the same-timestep residual proxy.

    The accepted candidate satisfies
        d_t(x_t - a g_t) <= d_t(x_t) - c1 * a * ||g_t||^2.
    This does not guarantee descent after the stochastic transition to t-1.
    Each trial performs one additional network evaluation.

    @param state Current diffusion state at the timestep being tested.
    @param observed Measurement in model units.
    @param model Frozen diffusion network used to predict noise.
    @param schedule Dictionary of diffusion coefficients and timesteps.
    @param index Index of the current step in the schedule.
    @param gradient Gradient of the residual norm with respect to state.
    @param objective Residual norm at the current state.
    @param initial_scale First positive step size to try.
    @param contraction Factor in (0, 1) used to shrink a rejected step.
    @param sufficient_decrease Armijo coefficient in (0, 1).
    @param max_trials Maximum number of additional network evaluations.
    @param clip_denoised Whether to clip the intermediate clean prediction.
    @return Tuple (scale, trials, residual_norm, accepted). A failed search returns scale zero and the last trial's residual.
    """
    time = schedule["timesteps"][index].reshape(1)
    direction = -gradient.detach()

    def evaluate(scale):
        candidate = state.detach() + scale * direction  # x_tilde_t = x_t - a * g_t (same-timestep proxy)
        with torch.no_grad():
            output = model(candidate, time)
            _, _, clean = ddpm_prediction(candidate, output, schedule, index, clip_denoised)

            return float(torch.linalg.vector_norm(observed - clean))  # ||y - x_hat_0(x_t - a * g_t)||_2

    return armijo_backtracking(
        evaluate, objective, -float(direction.square().sum()),
        initial_scale=initial_scale, contraction=contraction,
        sufficient_decrease=sufficient_decrease, max_trials=max_trials,
    )


def _attention_forward(self, state):
    """Modern checkpointing, which supports frozen weights and autograd.grad."""
    return checkpoint(self._forward, state, use_reentrant=False)


@contextmanager
def frozen_model(model):
    """Freeze the weights while keeping gradients with respect to the input.

    The vendored U-Net's legacy attention checkpoint differentiates the (frozen) weights
    and fails, so its forward is temporarily replaced.
    """
    # Save the state to restore it on exit, even if DPS raises.
    flags = [parameter.requires_grad for parameter in model.parameters()]
    training = model.training
    patched = []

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


@torch.no_grad()
def _fixed_update(state, mean, log_var, index, gradient, scale):
    """Apply one DPS update with a supplied correction scale.

    @param state Current diffusion state, used to match the shape and dtype of the noise.
    @param mean Unconditional DDPM proposal mean.
    @param log_var Log variance of the DDPM proposal.
    @param index Index in the respaced schedule. Index zero uses no proposal noise.
    @param gradient Measurement residual gradient at state.
    @param scale Multiplier on the measurement gradient.
    @return Next diffusion state after subtracting the scaled gradient.
    """
    proposal = mean.detach()
    if index > 0:
        proposal = proposal + (0.5 * log_var).exp() * torch.randn_like(state)
    return proposal - scale * gradient


@torch.no_grad()
def _armijo_update(state, mean, log_var, index, gradient, residual_norm,
                   observed, model, schedule, *, initial_scale, contraction,
                   sufficient_decrease, max_trials, clip_denoised):
    """Select the scale at the current timestep, then apply the DPS update.

    @param state Current diffusion state.
    @param mean Unconditional DDPM proposal mean.
    @param log_var Log variance of the DDPM proposal.
    @param index Index in the respaced schedule.
    @param gradient Measurement residual gradient at state.
    @param residual_norm Measurement residual norm at state.
    @param observed Measurement tensor in model units.
    @param model Frozen diffusion network used to evaluate trial steps.
    @param schedule Dictionary of diffusion coefficients and timesteps.
    @param initial_scale First positive step size to try.
    @param contraction Factor in (0, 1) used to shrink a rejected step.
    @param sufficient_decrease Armijo coefficient in (0, 1).
    @param max_trials Maximum number of additional network evaluations.
    @param clip_denoised Whether to clip each trial's predicted clean image.
    @return Tuple of the next diffusion state and a dictionary of search diagnostics.
    """
    scale, trials, candidate_residual, accepted = armijo_local_scale(
        state, observed, model, schedule, index, gradient, residual_norm,
        initial_scale=initial_scale, contraction=contraction,
        sufficient_decrease=sufficient_decrease, max_trials=max_trials,
        clip_denoised=clip_denoised,
    )
    next_state = _fixed_update(state, mean, log_var, index, gradient, scale)
    return next_state, {
        "scale": scale,
        "armijo_trials": trials,
        "candidate_residual_norm": candidate_residual,
        "accepted": accepted,
        "network_calls": 1 + trials,
    }


def sample_dps_identity(observed, sigma_model, model, *, steps=1000, seed=123,
                        scale=1.0, use_armijo=False, initial_scale=1.0,
                        contraction=0.5, sufficient_decrease=1e-4, max_trials=8,
                        clip_denoised=True, progress=True, project_each_step=False):
    """Restore a noisy identity measurement using DPS.

    Both modes compute the gradient of the measurement residual through the
    denoiser. Armijo tests its sufficient decrease condition at the current
    timestep before applying the chosen scale to the next DDPM proposal.

    @param observed Floating-point observation of shape (1, 3, H, H) in model units.
    @param sigma_model Nonnegative noise standard deviation in model units.
    @param model Pretrained network with RGB noise and variance outputs.
    @param steps Number of reverse diffusion updates, from 2 to 1000.
    @param seed Seed for the initial state and stochastic proposals.
    @param scale Measurement gradient multiplier in fixed mode.
    @param use_armijo Whether to use the local Armijo search for the multiplier.
    @param initial_scale First step size to try in Armijo mode.
    @param contraction Factor in (0, 1) used to shrink a rejected Armijo step.
    @param sufficient_decrease Armijo coefficient in (0, 1).
    @param max_trials Maximum number of extra network evaluations per Armijo update.
    @param clip_denoised Whether to clip interim clean predictions to [-1, 1].
    @param progress Whether to display a progress bar.
    @param project_each_step Project each clean prediction before forming the DDPM proposal.
    @return Tuple of the restored tensor in model units and a list of per-step
        diagnostics. With zero noise, returns a copy of the observation and an
        empty trace.
    """
    coefficients = diffusion_schedule(steps)

    if observed.ndim != 4 or observed.shape[0:2] != (1, 3) or observed.shape[2] != observed.shape[3]:
        raise ValueError("Expected one square RGB observation with shape (1, 3, H, H).")
    if not observed.is_floating_point() or not torch.isfinite(observed).all():
        raise ValueError("Observation must be finite and floating point.")
    if not np.isfinite(sigma_model) or sigma_model < 0:
        raise ValueError("sigma_model must be nonnegative and finite.")
    if not use_armijo and (not np.isfinite(scale) or scale < 0):
        raise ValueError("scale must be nonnegative and finite.")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("DPS requires input gradients; do not use torch.inference_mode().")
    if use_armijo and project_each_step:
        raise ValueError("Per-step projection is implemented for fixed-scale DPS.")
    if sigma_model == 0:
        return observed.detach().clone(), []
    radius = sigma_model * np.sqrt(observed.numel())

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

        description = "DPS Armijo" if use_armijo else "DPS"
        for index in tqdm(range(steps - 1, -1, -1), disable=not progress, desc=description):
            x_t = x_t.detach().requires_grad_(True)
            time = schedule["timesteps"][index].reshape(1)  # t

            # Algorithm 1, lines 3-4: evaluate noise/score model eps_theta(x_t, t) and Tweedie x_hat_0
            output = model(x_t, time)
            mean, log_var, x_hat_0 = ddpm_prediction(x_t, output, schedule, index, clip_denoised)

            # Compute grad_{x_t} ||y - x_hat_0(x_t)||_2 for likelihood guidance
            gradient, residual_norm = measurement_gradient(x_t, x_hat_0, observed)

            diagnostics = {}
            if use_armijo:
                x_t, diagnostics = _armijo_update(
                    x_t, mean, log_var, index, gradient, residual_norm,
                    observed, model, schedule, initial_scale=initial_scale,
                    contraction=contraction, sufficient_decrease=sufficient_decrease,
                    max_trials=max_trials, clip_denoised=clip_denoised,
                )
            else:
                if project_each_step:
                    # Preserve the DPS gradient and replace the clean term of the proposal.
                    with torch.no_grad():
                        difference = x_hat_0 - observed
                        fraction = (radius / residual_norm.clamp_min(
                            torch.finfo(residual_norm.dtype).tiny)).clamp_max(1)
                        mean = mean + schedule["coef_clean"][index] * (fraction - 1) * difference
                        diagnostics["projection_active"] = bool(residual_norm > radius)
                x_t = _fixed_update(x_t, mean, log_var, index, gradient, scale) # original paper

            timestep = int(time.item())

            if not torch.isfinite(x_t).all():
                raise FloatingPointError(f"Non-finite {description} state at timestep {timestep}.")
            trace.append({
                "timestep": timestep,
                "residual_norm": residual_norm.item(),
                "gradient_norm": gradient.norm().item(),
                **diagnostics,
            })

            # Release each graph rather than retaining the sampling trajectory.
            del output, mean, log_var, x_hat_0, gradient

    return x_t.detach(), trace


def denoise_dps(observed, sigma, model, *, steps=1000, seed=123, scale=1.0,
                use_armijo=False, initial_scale=1.0, contraction=0.5,
                sufficient_decrease=1e-4, max_trials=8,
                clip_denoised=True, progress=True, project_each_step=False):
    """Restore one RGB256 NumPy observation using the selected DPS update.

    @param observed NumPy observation of shape (256, 256, 3) in image units.
    @param sigma Noise standard deviation on the [0, 1] intensity scale.
    @param model Pretrained network with RGB noise and variance outputs.
    @param steps Number of reverse diffusion updates, from 2 to 1000.
    @param seed Seed for the initial state and stochastic proposals.
    @param scale Measurement gradient multiplier in fixed mode.
    @param use_armijo Whether to use the local Armijo search for the multiplier.
    @param initial_scale First step size to try in Armijo mode.
    @param contraction Factor in (0, 1) used to shrink a rejected Armijo step.
    @param sufficient_decrease Armijo coefficient in (0, 1).
    @param max_trials Maximum number of extra network evaluations per Armijo update.
    @param clip_denoised Whether to clip interim clean predictions to [-1, 1].
    @param progress Whether to display a progress bar.
    @param project_each_step Project each clean prediction before forming the DDPM proposal.
    @return Tuple of the unclipped float64 RGB image and per-step diagnostics.
    """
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
        use_armijo=use_armijo,
        initial_scale=initial_scale,
        contraction=contraction,
        sufficient_decrease=sufficient_decrease,
        max_trials=max_trials,
        clip_denoised=clip_denoised,
        progress=progress,
        project_each_step=project_each_step,
    )

    # Map restored x_0 from [-1, 1] back to [0, 1]
    x_0_np = ((sample[0].permute(1, 2, 0) + 1) / 2).cpu().numpy().astype(np.float64)
    return x_0_np, trace
