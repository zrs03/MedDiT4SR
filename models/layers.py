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
        context_dim=None,
        scale=4,
        bottleneck_ratio=4,
    ):
        super().__init__()

        self.scale = scale
        context_dim = context_dim or hidden_size

        mid_dim = hidden_size // bottleneck_ratio

        self.norm_x = nn.LayerNorm(hidden_size)
        self.norm_ctx = nn.LayerNorm(context_dim)

        self.in_proj = nn.Linear(hidden_size, mid_dim)

        # encoder_hidden_states -> scale / shift
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, mid_dim * 2),
            nn.SiLU(),
            nn.Linear(mid_dim * 2, mid_dim * 2),
        )

        self.down = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, 3, padding=1, groups=mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, 1),
        )

        self.low = nn.Sequential(
            nn.AvgPool2d(kernel_size=scale, stride=scale),
            nn.Conv2d(mid_dim, mid_dim, 3, padding=1, groups=mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, 1),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(mid_dim * 2, mid_dim, 1),
            nn.GELU(),
        )

        self.out_proj = zero_module(nn.Linear(mid_dim, hidden_size))

    def forward(self, x, encoder_hidden_states=None):
        B, N, C = x.shape

        h = w = int(math.sqrt(N))
        assert h * w == N, "Sequence length must be a perfect square."

        x = self.norm_x(x)
        x = self.in_proj(x)

        if encoder_hidden_states is not None:
            # [B, M, C] -> [B, C]
            ctx = self.norm_ctx(encoder_hidden_states)
            ctx = ctx.mean(dim=1)

            gamma, beta = self.context_proj(ctx).chunk(2, dim=-1)

            # 稳一点：gamma 从 1 附近开始，beta 从 0 附近开始
            x = x * (1 + gamma[:, None, :]) + beta[:, None, :]

        x2d = rearrange(x, "b (h w) c -> b c h w", h=h, w=w)

        local_feat = self.down(x2d)

        low_feat = self.low(x2d)
        low_feat = F.interpolate(
            low_feat,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        feat = torch.cat([local_feat, low_feat], dim=1)
        feat = self.fuse(feat)

        feat = rearrange(feat, "b c h w -> b (h w) c")
        feat = self.out_proj(feat)

        return feat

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