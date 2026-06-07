import torch
import torch.nn as nn
from timm.layers import LayerNorm2d
import math
import torch.nn.functional as F
from einops import rearrange


class SRAdapter(nn.Module):
    def __init__(
        self,
        hidden_size,
        scale=2,
        bottleneck_ratio=1,
    ):
        super().__init__()

        self.scale = scale

        merged_dim = hidden_size * scale * scale
        bottleneck_dim = hidden_size // bottleneck_ratio

        self.down_proj = nn.Conv2d(
            merged_dim,
            bottleneck_dim,
            1
        )

        self.act = nn.GELU()

        self.up_proj = nn.Conv2d(
            bottleneck_dim,
            merged_dim,
            1
        )

        # zero init
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):

        B,N,C = x.shape

        h = w = int(math.sqrt(N))
        assert h*w == N

        x2d = rearrange(
            x,
            "b (h w) c -> b c h w",
            h=h,
            w=w,
        )

        # Patch Merge
        x_merge = rearrange(
            x2d,
            "b c (h s1) (w s2) -> b (c s1 s2) h w",
            s1=self.scale,
            s2=self.scale,
        )

        feat = self.down_proj(x_merge)
        feat = self.act(feat)
        feat = self.up_proj(feat)

        # Patch Expand
        feat = rearrange(
            feat,
            "b (c s1 s2) h w -> b c (h s1) (w s2)",
            s1=self.scale,
            s2=self.scale,
            c=C,
        )

        feat = rearrange(
            feat,
            "b c h w -> b (h w) c"
        )

        return feat
