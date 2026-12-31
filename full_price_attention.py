"""Full Price Attention. Buy the whole matrix. Use the neighbourhood."""
import torch
from torch import nn


def local_mask(h, w, device=None):
    """Return an N x N Boolean matrix. No wrapping at row boundaries."""
    idx = torch.arange(h * w, device=device)
    y, x = idx // w, idx % w
    return ((y[:, None] - y).abs() <= 1) & ((x[:, None] - x).abs() <= 1)


class FullPriceAttention(nn.Module):
    """B x H x W x C in and out. Intentionally quadratic in the pixel count."""

    def __init__(self, dim, heads=4):
        super().__init__()
        if heads < 1 or dim < 1 or dim % heads:
            raise ValueError("dim must be a positive multiple of heads")
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, h, w, c = x.shape
        n, d = h * w, c // self.heads
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d).permute(2, 0, 3, 1, 4)
        # 1. Pay full price.
        scores = (q @ k.transpose(-1, -2)) * (d ** -0.5)
        # 2. Throw away the view. Mask BEFORE softmax to avoid remote influence.
        scores = scores.masked_fill(~local_mask(h, w, x.device), -torch.inf)
        # 3. Pay full price again, this time to multiply by zeros.
        out = scores.softmax(-1) @ v
        return self.proj(out.transpose(1, 2).reshape(b, h, w, c))


class FullPriceNet(nn.Module):
    """A classifier whose centre token has no access to global pooling."""

    def __init__(self, in_channels=3, dim=32, heads=4, depth=2, classes=10):
        super().__init__()
        self.embed = nn.Linear(in_channels, dim)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(dim), FullPriceAttention(dim, heads))
            for _ in range(depth)
        )
        self.readout = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, image):
        x = self.embed(image.movedim(1, -1))
        for block in self.blocks:
            x = x + block(x)
        return self.readout(x[:, x.size(1) // 2, x.size(2) // 2])


if __name__ == "__main__":
    torch.manual_seed(42)
    model = FullPriceNet()
    image = torch.randn(1, 3, 16, 16, requires_grad=True)
    logits = model(image)
    logits[0, 0].backward()
    visible = image.grad[0].abs().sum(0) > 0
    print("Input pixels affecting the centre logit (# = visible):")
    for row in visible.tolist():
        print("".join("#" if pixel else "." for pixel in row))
    print(f"Visible pixels: {visible.sum().item()} / {visible.numel()}")
