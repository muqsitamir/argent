"""The generator's conditioning, its noise and the way it follows the flow."""

import torch

from argent.model import LATENT, STEPS, Argent, build_unet, condition, draw_noise, space_to_depth


def test_space_to_depth_keeps_every_voxel_in_its_block():
    x = torch.arange(8 * 8 * 8.0).view(1, 1, 8, 8, 8)
    y = space_to_depth(x, 4)
    assert y.shape == (1, 64, 2, 2, 2)
    assert set(y[0, :, 1, 0, 1].tolist()) == set(x[0, 0, 4:8, 0:4, 4:8].flatten().tolist())


def test_condition_channels():
    maps = torch.zeros((1, 10, 96, 112, 96), dtype=torch.uint8)
    rank = torch.full((1, 192, 224, 192), 255, dtype=torch.uint8)
    c = condition(maps, rank)
    assert c.shape == (1, 144, *LATENT[1:])
    assert (c[:, :80] == 0).all() and (c[:, 80:] == 1).all()


def test_noise_is_repeatable():
    assert draw_noise(3).shape == LATENT
    assert torch.equal(draw_noise(3), draw_noise(3)) and not torch.equal(draw_noise(3), draw_noise(4))


def test_flow_solves_the_equation():
    """For the velocity 2t + z the solution at t = 1 is known; the midpoint rule comes close in 20 steps."""

    class Known(torch.nn.Module):
        def forward(self, x, timesteps, class_labels):
            assert (class_labels == 5).all()
            return 2 * (timesteps[:, None, None, None, None] / 1000) + x[:, :4]

    config = {"target_site_id": 5, "latent_mean": [0.0] * 4, "latent_std": [1.0] * 4}
    model = Argent(Known(), torch.nn.Identity(), config, "cpu")
    maps = torch.zeros((1, 10, 96, 112, 96), dtype=torch.uint8)
    rank = torch.zeros((1, 192, 224, 192), dtype=torch.uint8)
    states = list(model.flow(maps, rank, torch.ones(1, *LATENT)))
    assert len(states) == STEPS + 1
    exact = 3 * torch.e - 4  # z' = 2t + z with z(0) = 1
    assert torch.allclose(states[-1], torch.full_like(states[-1], exact), atol=5e-3)


def test_unet_has_the_papers_size():
    unet = build_unet(17, (64, 128, 256), 144)
    assert round(sum(p.numel() for p in unet.parameters()) / 1e6, 1) == 41.6
