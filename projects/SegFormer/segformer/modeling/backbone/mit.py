import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from overdrive.layers import DropPath
from overdrive.layers import ShapeSpec
from overdrive.layers import get_activation
from overdrive.layers import get_norm
from overdrive.layers import weight_init
from overdrive.modeling.backbone import Backbone
from overdrive.modeling.backbone.base import validate_factory_kwargs
from torch.utils import checkpoint

__all__ = ["MiT"]


class OverlapPatchEmbed(nn.Module):
    """
    Project overlapping patches into a channel-last feature map.
    """

    def __init__(self, in_channels: int, dim: int, kernel_size: int, stride: int, norm: str | dict):
        super().__init__()

        self.proj = nn.Conv2d(in_channels, dim, kernel_size, stride=stride, padding=kernel_size // 2)
        self.norm = get_norm(norm, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x).permute(0, 2, 3, 1))


class EfficientMultiheadAttention(nn.Module):
    """
    Keep queries at full resolution and spatially reduce keys and values.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        qkv_bias: bool,
        attn_drop: float,
        proj_drop: float,
        norm: str | dict,
    ):
        super().__init__()

        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, bias=qkv_bias, batch_first=True)
        self.proj_drop = nn.Dropout(proj_drop)
        self.sr = None
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = get_norm(norm, dim)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        kv = x
        if self.sr is not None:
            kv = x.transpose(1, 2).unflatten(2, (height, width))
            kv = self.norm(self.sr(kv).flatten(2).transpose(1, 2))

        out = self.attn(x, kv, kv, need_weights=False)[0]
        return self.proj_drop(out)


class MixFFN(nn.Module):
    """
    Mix spatial information with a depthwise convolution between pointwise projections.
    """

    def __init__(self, dim: int, hidden_dim: int, drop: float, activation: str | dict):
        super().__init__()

        self.fc1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.act = get_activation(activation)
        self.fc2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x.transpose(1, 2).unflatten(2, (height, width))
        x = self.act(self.dwconv(self.fc1(x)))
        x = self.drop(self.fc2(self.drop(x)))
        return x.flatten(2).transpose(1, 2)


class TransformerEncoderLayer(nn.Module):
    """
    Apply pre-normalized attention and MixFFN with residual connections.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        mlp_ratio: float,
        qkv_bias: bool,
        attn_drop: float,
        proj_drop: float,
        drop_path: float,
        norm: str | dict,
        activation: str | dict,
    ):
        super().__init__()

        self.norm1 = get_norm(norm, dim)
        self.attn = EfficientMultiheadAttention(dim, num_heads, sr_ratio, qkv_bias, attn_drop, proj_drop, norm)
        self.norm2 = get_norm(norm, dim)
        self.ffn = MixFFN(dim, int(dim * mlp_ratio), proj_drop, activation)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), height, width))
        return x + self.drop_path(self.ffn(self.norm2(x), height, width))


class MiTStage(nn.Module):
    """
    Apply optional patch embedding and encoder layers, then return an NCHW feature map.
    """

    def __init__(
        self,
        downsample: OverlapPatchEmbed | None,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        mlp_ratio: float,
        qkv_bias: bool,
        attn_drop: float,
        proj_drop: float,
        drop_paths: Sequence[float],
        norm: str | dict,
        activation: str | dict,
        use_checkpoint: bool,
    ):
        super().__init__()

        self.downsample = downsample
        self.blocks = nn.ModuleList(TransformerEncoderLayer(dim, num_heads, sr_ratio, mlp_ratio, qkv_bias, attn_drop, proj_drop, rate, norm, activation) for rate in drop_paths)
        self.norm = get_norm(norm, dim)
        self.use_checkpoint = use_checkpoint

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample is not None:
            x = self.downsample(x)
        batch, height, width, channels = x.shape
        x = x.reshape(batch, -1, channels)
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint.checkpoint(block, x, height, width, use_reentrant=False)
            else:
                x = block(x, height, width)
        return self.norm(x).reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()


class MiT(Backbone):
    """
    Mix Transformer backbone for SegFormer (https://arxiv.org/abs/2105.15203).
    """

    def __init__(
        self,
        *,
        depths: Sequence[int],
        embed_dims: Sequence[int],
        num_heads: Sequence[int],
        out_features: list[str],
        input_shape: ShapeSpec | None = None,
        sr_ratios: Sequence[int] = (8, 4, 2, 1),
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        freeze_at: int = 0,
        norm: str | dict = {"name": "LN", "eps": 1e-6},
        activation: str | dict = "GELU",
        use_checkpoint: bool = False,
    ):
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")

        num_stages = max({"stage2": 1, "stage3": 2, "stage4": 3, "stage5": 4}.get(f, 0) for f in out_features)

        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        self.freeze_at = freeze_at

        stem_stride = 4
        in_channels = embed_dims[0]
        self.stem = OverlapPatchEmbed(input_shape.channels, in_channels, 7, stem_stride, norm)
        self._out_feature_strides["stem"] = stem_stride

        drop_paths = torch.linspace(0, drop_path_rate, sum(depths)).split(depths)
        self.stages = []
        for i in range(num_stages):
            name = f"stage{i + 2}"
            downsample = OverlapPatchEmbed(in_channels, embed_dims[i], 3, 2, norm) if i else None
            stage = MiTStage(
                downsample,
                embed_dims[i],
                num_heads[i],
                sr_ratios[i],
                mlp_ratio,
                qkv_bias,
                attn_drop_rate,
                drop_rate,
                drop_paths[i].tolist(),
                norm,
                activation,
                use_checkpoint,
            )
            self.add_module(name, stage)
            self.stages.append(name)
            self._out_feature_strides[name] = stem_stride << i
            in_channels = embed_dims[i]

        children = [x[0] for x in self.named_children()]
        for out_feature in self._out_features:
            if out_feature not in children:
                raise ValueError(f"Unknown output feature {out_feature!r}. Available children: {', '.join(children)}")

        self.freeze(freeze_at)
        self.apply(self._init_weights)

    @staticmethod
    def build(name: str, **kwargs: Any) -> "MiT":
        predefined = {
            "MiT-B0": mit_b0,
            "MiT-B1": mit_b1,
            "MiT-B2": mit_b2,
            "MiT-B3": mit_b3,
            "MiT-B4": mit_b4,
            "MiT-B5": mit_b5,
        }
        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for MiT. Available names: {', '.join(predefined)}.")
        return predefined[name](**kwargs)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            weight_init.trunc_normal_fill(module, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            weight_init.constant_fill(module, val=1.0)
        elif isinstance(module, nn.Conv2d):
            fan_out = math.prod(module.kernel_size) * module.out_channels // module.groups
            weight_init.normal_fill(module, std=math.sqrt(2.0 / fan_out))

    def freeze(self, freeze_at: int = 0):
        if freeze_at >= 1:
            self.stem.eval().requires_grad_(False)
        for index, name in enumerate(self.stages, start=2):
            if freeze_at >= index:
                getattr(self, name).eval().requires_grad_(False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = {}

        x = self.stem(x)
        if "stem" in self._out_features:
            outputs["stem"] = x.permute(0, 3, 1, 2).contiguous()

        for name in self.stages:
            x = getattr(self, name)(x)
            if name in self._out_features:
                outputs[name] = x

        return outputs


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def mit_b0(**kwargs: Any) -> MiT:
    return MiT(depths=(2, 2, 2, 2), embed_dims=(32, 64, 160, 256), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def mit_b1(**kwargs: Any) -> MiT:
    return MiT(depths=(2, 2, 2, 2), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def mit_b2(**kwargs: Any) -> MiT:
    return MiT(depths=(3, 4, 6, 3), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def mit_b3(**kwargs: Any) -> MiT:
    return MiT(depths=(3, 4, 18, 3), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def mit_b4(**kwargs: Any) -> MiT:
    return MiT(depths=(3, 8, 27, 3), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), **kwargs)


@validate_factory_kwargs("depths", "embed_dims", "num_heads")
def mit_b5(**kwargs: Any) -> MiT:
    return MiT(depths=(3, 6, 40, 3), embed_dims=(64, 128, 320, 512), num_heads=(1, 2, 5, 8), **kwargs)
