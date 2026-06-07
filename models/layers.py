import math
import torch
import torch.nn as nn
from einops import rearrange

class SRAdapter(nn.Module):
    def __init__(
        self,
        hidden_size,
        scale=4,               # 默认下采样尺度改为你要求的 4
        bottleneck_ratio=1,    # 如果通道不膨胀，其实不需要太大的 ratio，甚至设为 1 也可以
    ):
        super().__init__()

        self.scale = scale
        # 通道数不再膨胀，保持不变
        bottleneck_dim = hidden_size // bottleneck_ratio

        # 1. 下采样层：使用带步长 (stride) 的卷积，将分辨率缩小 1/scale
        # kernel_size 设为 scale，stride 设为 scale，正好对应不重叠的切块
        self.down_sample = nn.Conv2d(
            in_channels=hidden_size,
            out_channels=bottleneck_dim,
            kernel_size=scale,
            stride=scale,
            padding=0
        )

        self.act = nn.GELU()

        # 2. 上采样层：使用转置卷积 (ConvTranspose2d) 将分辨率放大回原来的尺寸
        self.up_sample = nn.ConvTranspose2d(
            in_channels=bottleneck_dim,
            out_channels=hidden_size,
            kernel_size=scale,
            stride=scale,
            padding=0
        )

        # zero init，保证初始状态下这个 Adapter 不会干扰原有模型
        nn.init.zeros_(self.up_sample.weight)
        nn.init.zeros_(self.up_sample.bias)

    def forward(self, x):
        B, N, C = x.shape

        h = w = int(math.sqrt(N))
        assert h * w == N, "Sequence length must be a perfect square."

        # 1. 一维序列变回二维特征图
        x2d = rearrange(
            x,
            "b (h w) c -> b c h w",
            h=h,
            w=w,
        )

        # 2. 下采样：分辨率变成 (h/scale, w/scale)，通道数变成 bottleneck_dim
        feat = self.down_sample(x2d)
        
        # 3. 激活
        feat = self.act(feat)
        
        # 4. 上采样：分辨率恢复成 (h, w)，通道数恢复成 C (hidden_size)
        feat = self.up_sample(feat)

        # 5. 二维特征图变回一维序列
        feat = rearrange(
            feat,
            "b c h w -> b (h w) c"
        )

        return feat