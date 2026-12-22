"""The generator: a 3D U-Net that turns noise into a brain MRI in the latent space of NVIDIA's NV-Generate-MR VAE.

It never receives the scan's intensities. Its inputs are the noise, the target site, the scan's tissue maps (2 mm
shares of ten classes) and its local intensity rank (1 mm).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import torch

LATENT = (4, 48, 56, 48)  # four channels, one latent voxel covers 4 x 4 x 4 mm
STEPS = 20


def space_to_depth(x: torch.Tensor, f: int) -> torch.Tensor:
    """[B, K, f X, f Y, f Z] -> [B, K f^3, X, Y, Z]: every latent voxel gets the f^3 finer voxels inside it."""
    b, k, x_, y_, z_ = x.shape
    x = x.reshape(b, k, x_ // f, f, y_ // f, f, z_ // f, f).permute(0, 1, 3, 5, 7, 2, 4, 6)
    return x.reshape(b, k * f**3, x_ // f, y_ // f, z_ // f)


def condition(maps: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
    """Tissue shares [B, 10, 96, 112, 96] and ranks [B, 192, 224, 192], both uint8 x 255, as 144 channels on the latent's
    grid [B, 80 + 64, 48, 56, 48]."""
    return torch.cat([space_to_depth(maps.float() / 255, 2), space_to_depth(rank.float()[:, None] / 255, 4)], 1)


def draw_noise(seed: int) -> torch.Tensor:
    """The starting noise of one scan. Drawn on the CPU, so a seed gives the same noise on every machine."""
    return torch.randn(LATENT, generator=torch.Generator().manual_seed(int(seed)))


def build_unet(n_sites: int, channels, conditioning: int) -> torch.nn.Module:
    from monai.networks.nets import DiffusionModelUNet

    return DiffusionModelUNet(
        spatial_dims=3, in_channels=LATENT[0] + conditioning, out_channels=LATENT[0], channels=tuple(channels),
        attention_levels=(False, False, True), num_res_blocks=2, num_head_channels=32,
        num_class_embeds=n_sites + 1,
    )


def paper_weights() -> Path:
    """The folder with the paper's weights: beside this package if they are there, else from Hugging Face."""
    here = Path(__file__).resolve().parents[1]
    if (here / "argent.safetensors").exists():
        return here
    from huggingface_hub import snapshot_download

    return Path(snapshot_download("muqsitamir/argent", allow_patterns=["argent.safetensors", "config.json"]))


def nvidia_vae() -> str:
    """NVIDIA's autoencoder, under NVIDIA's own licence (research use only)."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download("nvidia/NV-Generate-MR", "models/autoencoder_v2.pt")


def build_vae(path: str | Path, half_norm: bool) -> torch.nn.Module:
    """NVIDIA's autoencoder, frozen. ``half_norm`` keeps its normalization layers in float16 (GPU only)."""
    from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi

    vae = AutoencoderKlMaisi(
        spatial_dims=3, in_channels=1, out_channels=1, latent_channels=LATENT[0], num_channels=[64, 128, 256],
        num_res_blocks=[2, 2, 2], norm_num_groups=32, norm_eps=1e-6, attention_levels=[False, False, False],
        with_encoder_nonlocal_attn=False, with_decoder_nonlocal_attn=False, use_checkpointing=False,
        use_convtranspose=False, norm_float16=half_norm, num_splits=4, dim_split=1,
        save_mem=False,  # its default empties the GPU cache after every layer: 3 times slower, same peak and same image
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("autoencoder_state_dict", "unet_state_dict", "model_state_dict", "state_dict"):
        if isinstance(state.get(key), dict):
            state = state[key]
            break
    vae.load_state_dict(state, strict=True)
    return vae.requires_grad_(False).eval()


@torch.no_grad()
def encode(vae: torch.nn.Module, box: torch.Tensor) -> torch.Tensor:
    """Scans on the model's box [B, 192, 224, 192] in [0, 1] -> latents [B, 4, 48, 56, 48]. Only training needs it. Each
    latent is one draw from the autoencoder's posterior, not its mean, as in the paper's training data."""
    with torch.autocast(box.device.type, dtype=torch.float16, enabled=box.device.type == "cuda"):
        return vae.encode_stage_2_inputs(box[:, None]).float()


class Argent:
    def __init__(self, unet: torch.nn.Module, vae: torch.nn.Module, config: dict, device: str | torch.device):
        self.unet, self.vae, self.config = unet, vae, config
        self.device = torch.device(device)
        self.site = int(config["target_site_id"])
        self.mean = torch.tensor(config["latent_mean"]).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(config["latent_std"]).view(1, -1, 1, 1, 1)

    @classmethod
    def load(cls, folder: str | Path | None = None, vae_path: str | Path | None = None,
             device: str = "cuda") -> "Argent":
        """``folder`` holds config.json and argent.safetensors (default: the paper's weights); ``vae_path`` is NVIDIA's
        autoencoder_v2.pt. What is not given is downloaded from Hugging Face once and kept in its cache."""
        from safetensors.torch import load_file

        folder = folder or paper_weights()
        config = json.loads((Path(folder) / "config.json").read_text())
        unet = build_unet(config["n_sites"], config["channels"], config["conditioning_channels"])
        unet.load_state_dict(load_file(str(Path(folder) / "argent.safetensors")), strict=True)
        vae = build_vae(vae_path or nvidia_vae(), half_norm=str(device).startswith("cuda"))
        return cls(unet.requires_grad_(False).eval().to(device), vae.to(device), config, device)

    def _autocast(self, dtype: torch.dtype):
        return torch.autocast(self.device.type, dtype=dtype, enabled=self.device.type == "cuda")

    @torch.no_grad()
    def flow(self, maps: torch.Tensor, rank: torch.Tensor, noise: torch.Tensor, temperature: float = 1.0,
             steps: int = STEPS) -> Iterator[torch.Tensor]:
        """Follow the learned flow from noise (t = 0) to a target-site latent (t = 1) with the midpoint rule,
        giving the noise first and then the latent after every step."""
        z = temperature * noise.to(self.device)
        cond = condition(maps.to(self.device), rank.to(self.device))
        site = torch.full((len(z),), self.site, device=self.device)
        times = torch.linspace(0.0, 1.0, steps + 1)
        yield z
        for t0, t1 in zip(times[:-1], times[1:]):
            h = float(t1 - t0)
            t = torch.full((len(z),), float(t0), device=self.device)
            v = self._velocity(z, t, site, cond)
            z = z + h * self._velocity(z + 0.5 * h * v, t + 0.5 * h, site, cond)
            yield z

    def generate(self, maps, rank, noise, temperature: float = 1.0, steps: int = STEPS) -> torch.Tensor:
        for z in self.flow(maps, rank, noise, temperature, steps):
            pass
        return z.float()

    def _velocity(self, z, t, site, cond):
        with self._autocast(torch.bfloat16):
            return self.unet(torch.cat([z, cond.to(z.dtype)], 1), timesteps=t * 1000, class_labels=site)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latents [B, 4, 48, 56, 48] -> images in [0, 1], [B, 192, 224, 192] at 1 mm."""
        z = z.float() * self.std.to(z.device) + self.mean.to(z.device)
        with self._autocast(torch.float16):
            x = torch.cat([self.vae.decode_stage_2_outputs(one[None]) for one in z])
        return x[:, 0].float().clamp(0, 1)
