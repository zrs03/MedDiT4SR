import math
import torch
import torch.nn as nn
from einops import rearrange
import torch.nn.functional as F
from utils.zero_module import zero_module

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

        return feat+x

class SemanticAlignmentRefiner(nn.Module):
    """
    Ultra-light prompt-conditioned token gate after zero conv.

    Inputs:
        lr_feat:    [B, N, lr_dim]
        prompt_emb: [B, T, text_dim]

    Output:
        control:    [B, N, lr_dim]
    """

    def __init__(
        self,
        lr_dim: int,
        text_dim: int,
        zero_conv_kernel_size: int = 3,
        zero_conv_depthwise: bool = True,
    ):
        super().__init__()

        self.lr_dim = lr_dim
        self.text_dim = text_dim

        # token score: [B, N, lr_dim] -> [B, N, 1]
        # 只生成 scalar gate，不生成 [B,N,lr_dim] 的 prompt token
        self.lr_gate = nn.Linear(lr_dim, 1, bias=False)

        # prompt score: [B, text_dim] -> [B, 1]
        self.text_gate = nn.Linear(text_dim, 1, bias=True)

        # zero init，初始 token_gate = 1，不破坏原始 zero conv 行为
        self.gate_scale = nn.Parameter(torch.zeros(1))

        groups = lr_dim if zero_conv_depthwise else 1
        padding = zero_conv_kernel_size // 2

        self.zero_conv = zero_module(
            nn.Conv2d(
                lr_dim,
                lr_dim,
                kernel_size=zero_conv_kernel_size,
                stride=1,
                padding=padding,
                groups=groups,
            )
        )

    def _infer_hw(self, n_tokens: int):
        h = int(math.sqrt(n_tokens))
        w = h
        if h * w != n_tokens:
            raise ValueError(
                f"Cannot infer spatial size from N={n_tokens}. "
                f"Please pass hw=(H, W) explicitly."
            )
        return h, w

    def forward(
        self,
        lr_feat: torch.Tensor,
        prompt_emb: torch.Tensor,
        hw=None,
        return_gate: bool = False,
    ):
        B, N, C_lr = lr_feat.shape
        _, T, C_text = prompt_emb.shape

        if C_lr != self.lr_dim:
            raise ValueError(f"Expected lr_feat dim={self.lr_dim}, but got C={C_lr}.")
        if C_text != self.text_dim:
            raise ValueError(f"Expected prompt_emb dim={self.text_dim}, but got C={C_text}.")

        if hw is None:
            H, W = self._infer_hw(N)
        else:
            H, W = hw
            if H * W != N:
                raise ValueError(f"Got hw=({H}, {W}) but H*W != N ({N}).")

        # 1. 先做原来的 zero conv
        lr_2d = lr_feat.reshape(B, H, W, C_lr).permute(0, 3, 1, 2).contiguous()
        control_2d = self.zero_conv(lr_2d)
        control = control_2d.permute(0, 2, 3, 1).reshape(B, N, C_lr).contiguous()

        # 2. 生成很轻量的 token-aware prompt gate
        # 不做 prompt expand，不做 concat
        lr_score = self.lr_gate(lr_feat)  # [B, N, 1]

        text_vec = prompt_emb.mean(dim=1)  # [B, text_dim]
        text_score = self.text_gate(text_vec).view(B, 1, 1)  # [B, 1, 1]

        gate_logits = lr_score + text_score  # [B, N, 1]

        # 初始 gate_scale=0，因此 token_gate 初始等于 1
        token_gate = 1.0 + self.gate_scale * torch.tanh(gate_logits)

        # 3. gate 只调制 zero conv 输出
        control = control * token_gate

        if return_gate:
            return control, token_gate
        return control