"""Official DDRM adapter for X = S + N (identity degradation, RGB images).

The pretrained model consumes images in [-1, 1], so sigma_N is doubled when
converting observations from our [0, 1] convention. No observation is clipped.
"""

import sys
from pathlib import Path

import numpy as np
from denoising import load_image
import torch

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "ddrm" / "256x256_diffusion_uncond.pt"

repository = ROOT / "third_party" / "ddrm"
if not (repository / "functions" / "denoising.py").exists():
    raise FileNotFoundError("Run: .venv/bin/python scripts/setup_ddrm.py --download-model")
if str(repository) not in sys.path:
    sys.path.insert(0, str(repository))
from functions.denoising import efficient_generalized_steps
from functions.svd_replacement import Denoising
from guided_diffusion.script_util import create_model


def load_rgb_reference(path, image_size=256):
    """Resize the clean RGB reference before adding noise; this is a pilot transform."""
    return load_image(path, mode="RGB", image_size=image_size)


def load_pretrained_model(checkpoint=CHECKPOINT, device="cuda"):
    """Load the official unconditional ImageNet-256 model without training."""
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Enable the NVIDIA driver before running DDRM.")

    if not Path(checkpoint).is_file():
        raise FileNotFoundError("Run: .venv/bin/python scripts/setup_ddrm.py --download-model")
    use_fp16 = device.type == "cuda"

    model = create_model(
        image_size=256, num_channels=256, num_res_blocks=2,
        attention_resolutions="32,16,8", learn_sigma=True, class_cond=False,
        use_scale_shift_norm=True, resblock_updown=True,
        num_heads=4, num_head_channels=64, num_heads_upsample=-1,
        use_fp16=use_fp16, use_new_attention_order=False,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)

    del state
    if use_fp16:
        model.convert_to_fp16()

    return model.to(device).eval()


@torch.no_grad()
def sample_identity(observed, sigma_model, model, *, steps=20, seed=123, eta=0.85, eta_b=1.0):
    """Run the official identity-operator sampler on BCHW tensors in model units.

    observed = 2*X - 1 and sigma_model = 2*sigma_N for [0, 1] image units.
    The routine also accepts small CPU tensors for numerical integration tests.
    It returns a posterior-inspired sample, not a guaranteed MAP/MMSE estimate.
    
    @param observed: BCHW tensor in [-1, 1] (e.g. 2*X - 1)
    @param sigma_model: nonnegative noise level in model units (e.g. 2*sigma_N)
    @param model: pretrained unconditional ImageNet-256 model
    @param steps: number of diffusion timesteps (must divide 1000)
    @param seed: random seed for reproducibility
    @param eta: 0 = deterministic, 1 = stochastic (default 0.85). Sets the fresh-noise contribution in the lower-noise
    update; the complementary residual coefficient also changes.
    @param eta_b: 0 = deterministic, 1 = stochastic (default 1.0). Controls the observation/prediction mixture in the
    higher-noise update. At 1, that mixture's mean uses the observation entirely.
    """
    if observed.ndim != 4 or observed.shape[1] != 3 or observed.shape[2] != observed.shape[3]:
        raise ValueError("Expected a square BCHW RGB observation.")
    if not torch.isfinite(observed).all() or not np.isfinite(sigma_model) or sigma_model < 0:
        raise ValueError("Observation and nonnegative noise level must be finite.")
    if not isinstance(steps, int) or steps < 1 or steps > 1000 or 1000 % steps:
        raise ValueError("steps must divide the 1000 training timesteps (e.g. 20, 50, 100).")
    if not (0 <= eta <= 1 and 0 <= eta_b <= 1):
        raise ValueError("eta and eta_b must be in [0, 1].")
    if sigma_model == 0:
        return observed.clone()

    device = observed.device
    beta = torch.linspace(0.0001, 0.02, 1000, device=device)
    sequence = list(range(0, 1000, 1000 // steps))
    max_sigma = torch.sqrt(1 / torch.cumprod(1 - beta, dim=0)[sequence[-1]] - 1).item()
    if sigma_model >= max_sigma:
        raise ValueError("Measurement noise exceeds the selected diffusion schedule.")
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []

    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)

        initial_noise = torch.randn_like(observed)
        identity = Denoising(3, observed.shape[-1], device)
        # At each step, the network predicts diffusion noise. The sampler obtains a provisional clean-image estimate.
        # Then DDRM combines that prediction with our observed image and its known noise level to construct the next state.
        # 
        samples, _ = efficient_generalized_steps(
            initial_noise, sequence, model, beta, identity,
            observed.reshape(observed.shape[0], -1), float(sigma_model),
            etaB=eta_b, etaA=eta, etaC=eta,
        )

    return samples[-1].to(device) # Return the final BCHW sample in [-1, 1] without clipping.


def denoise_ddrm(observed, sigma, model, *, steps=20, seed=123, eta=0.85, eta_b=1.0):
    """Restore one 256x256 RGB image; return [0, 1]-scale values without clipping."""
    observed = np.asarray(observed, dtype=np.float32)
    if observed.shape != (256, 256, 3):
        raise ValueError("The pretrained model requires a 256x256 RGB observation.")

    device = next(model.parameters()).device
    tensor = torch.from_numpy(observed).permute(2, 0, 1).unsqueeze(0).to(device)

    # The pretrained model consumes images in [-1, 1], we scale the input [0, 1] to match this range.
    # sigma_N is also doubled when converting observations from our convention.
    restored = sample_identity(2 * tensor - 1, 2 * sigma, model,
                               steps=steps, seed=seed, eta=eta, eta_b=eta_b)
    result = ((restored[0].permute(1, 2, 0) + 1) / 2).cpu().numpy() # convert back to [0, 1] range and HWC format

    if not np.isfinite(result).all():
        raise FloatingPointError("DDRM produced non-finite values.")

    return result.astype(np.float64)
