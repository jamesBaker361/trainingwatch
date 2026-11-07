"""Sampling with optional classifier-free guidance, for a pixel-space text-conditional UNet."""
import torch
from diffusers import DDIMScheduler


@torch.no_grad()
def sample(unet, scheduler: DDIMScheduler, context: torch.Tensor, null_context: torch.Tensor,
           guidance_scale: float = 1.0, num_inference_steps: int = 50,
           generator: torch.Generator = None, resolution: int = None) -> torch.Tensor:
    """Return images in [0,1], shape (B,3,H,W).

    context:       (B, L, D) conditioning to sample with (pass null_context for unconditional)
    guidance_scale: 1.0 = plain conditional sampling; >1 = CFG mixing context and null_context
    """
    device = context.device
    b = context.shape[0]
    res = resolution or unet.config.sample_size
    x = torch.randn((b, unet.config.in_channels, res, res), generator=generator, device="cpu").to(device)
    x = x * scheduler.init_noise_sigma
    scheduler.set_timesteps(num_inference_steps)
    use_cfg = guidance_scale != 1.0
    if use_cfg:
        ctx = torch.cat([null_context.expand_as(context), context])
    for t in scheduler.timesteps:
        if use_cfg:
            eps_u, eps_c = unet(torch.cat([x, x]), t, encoder_hidden_states=ctx).sample.chunk(2)
            eps = eps_u + guidance_scale * (eps_c - eps_u)
        else:
            eps = unet(x, t, encoder_hidden_states=context).sample
        x = scheduler.step(eps.float(), t, x).prev_sample
    return ((x.clamp(-1, 1) + 1) / 2).float()


def to_grid(images: torch.Tensor, nrow: int = None):
    """[0,1] tensor batch -> PIL grid."""
    import math
    from torchvision.utils import make_grid
    from torchvision.transforms.functional import to_pil_image
    nrow = nrow or int(math.ceil(math.sqrt(images.shape[0])))
    return to_pil_image(make_grid(images.cpu(), nrow=nrow, padding=2))
