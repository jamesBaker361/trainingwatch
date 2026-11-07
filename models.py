"""Text-conditional pixel-space UNets that mirror the google/ddpm-* architectures.

Each preset copies the block layout of the corresponding google/ddpm-* UNet2DModel, but swaps
its self-attention blocks (AttnDown/UpBlock2D) for CrossAttnDown/UpBlock2D and uses the
cross-attention mid block. Cross-attention blocks contain self-attention too, so the
unconditional model is a strict superset of the original architecture.
"""
import torch
from diffusers import UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

_COMMON = dict(
    in_channels=3,
    out_channels=3,
    flip_sin_to_cos=False,  # match google/ddpm-* timestep embedding
    freq_shift=1,
    norm_num_groups=32,
    norm_eps=1e-6,
    act_fn="silu",
    downsample_padding=0,
    mid_block_type="UNetMidBlock2DCrossAttn",
)

PRESETS = {
    # google/ddpm-cifar10-32: attention at 16x16
    "ddpm-cifar10-32": dict(
        sample_size=32,
        block_out_channels=(128, 256, 256, 256),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
        layers_per_block=2,
        attention_head_dim=4,  # diffusers quirk: this is the number of heads (256/4 = 64-dim heads)
        dropout=0.1,  # DDPM paper used 0.1 on CIFAR-10
    ),
    # google/ddpm-{celebahq,church,bedroom,cat}-256: attention at 16x16
    "ddpm-256": dict(
        sample_size=256,
        block_out_channels=(128, 128, 256, 256, 512, 512),
        down_block_types=("DownBlock2D",) * 4 + ("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D") + ("UpBlock2D",) * 4,
        layers_per_block=2,
        attention_head_dim=8,  # 512/8 = 64-dim heads
        dropout=0.0,
    ),
    # for smoke tests only
    "tiny": dict(
        sample_size=32,
        block_out_channels=(32, 64),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        layers_per_block=1,
        attention_head_dim=2,
        dropout=0.0,
    ),
}


def build_unet(preset: str, cross_attention_dim: int, sample_size: int = -1) -> UNet2DConditionModel:
    if preset not in PRESETS:
        raise KeyError(f"unknown unet preset {preset!r}; choose from {list(PRESETS)}")
    cfg = {**_COMMON, **PRESETS[preset], "cross_attention_dim": cross_attention_dim}
    if sample_size > 0:
        cfg["sample_size"] = sample_size
    return UNet2DConditionModel(**cfg)


class TextConditioner(torch.nn.Module):
    """Frozen CLIP text encoder + the null context used for 'unconditional' training/sampling.

    null_mode:
      "empty" -> null context = CLIP("")   (standard classifier-free guidance)
      "zeros" -> null context = all zeros  (cross-attention sees nothing informative)
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", null_mode: str = "empty",
                 max_length: int = 77):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.text_encoder = CLIPTextModel.from_pretrained(model_name).eval().requires_grad_(False)
        self.max_length = min(max_length, self.tokenizer.model_max_length)
        if null_mode not in ("empty", "zeros"):
            raise ValueError(f"null_mode must be 'empty' or 'zeros', got {null_mode!r}")
        self.null_mode = null_mode
        self.register_buffer("null_context", self._null(), persistent=False)

    @property
    def dim(self) -> int:
        return self.text_encoder.config.hidden_size

    @torch.no_grad()
    def _encode(self, captions):
        tok = self.tokenizer(list(captions), padding="max_length", max_length=self.max_length,
                             truncation=True, return_tensors="pt")
        dev = self.text_encoder.device
        return self.text_encoder(tok.input_ids.to(dev), attention_mask=tok.attention_mask.to(dev)
                                 ).last_hidden_state.float()

    @torch.no_grad()
    def _null(self):
        emb = self._encode([""])
        return torch.zeros_like(emb) if self.null_mode == "zeros" else emb

    def null(self, batch_size: int) -> torch.Tensor:
        return self.null_context.expand(batch_size, -1, -1)

    @torch.no_grad()
    def forward(self, captions, drop_prob: float = 0.0, generator: torch.Generator = None) -> torch.Tensor:
        """Encode captions; each sample is independently replaced by the null context with prob drop_prob."""
        b = len(captions)
        if drop_prob >= 1.0:
            return self.null(b)
        emb = self._encode(captions)
        if drop_prob > 0.0:
            drop = torch.rand(b, generator=generator, device="cpu") < drop_prob
            emb = torch.where(drop.to(emb.device)[:, None, None], self.null(b).to(emb.dtype), emb)
        return emb
