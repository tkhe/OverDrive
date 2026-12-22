import math
from typing import Any

import torch
import torch.nn as nn

from overdrive.layers import CNNBlock
from overdrive.layers import Conv2d
from overdrive.layers import DropPath
from overdrive.layers import ShapeSpec
from overdrive.layers import get_activation
from overdrive.layers import weight_init
from .base import Backbone
from .base import validate_factory_kwargs

__all__ = ["EfficientNet"]


class Stem(CNNBlock):
    def __init__(self, in_channels: int, out_channels: int, norm: str | dict | None, activation: str | dict):
        super().__init__(in_channels, out_channels, 2)

        self.conv = Conv2d(in_channels, out_channels, kernel_size=3, stride=2, bias=False, norm=norm, activation=activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduced_channels: int, activation: str | dict):
        super().__init__()

        self.conv_reduce = nn.Conv2d(channels, reduced_channels, 1)
        self.activation = get_activation(activation)
        self.conv_expand = nn.Conv2d(reduced_channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean((2, 3), keepdim=True)
        scale = self.conv_expand(self.activation(self.conv_reduce(scale)))
        return x * scale.sigmoid()


class MBConv(CNNBlock):
    """
    Mobile inverted bottleneck with squeeze-and-excitation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        expand_ratio: int,
        norm: str | dict | None,
        activation: str | dict,
        drop_path: float = 0.0,
    ):
        super().__init__(in_channels, out_channels, stride)

        mid_channels = in_channels * expand_ratio
        self.expand = Conv2d(in_channels, mid_channels, kernel_size=1, bias=False, norm=norm, activation=activation) if expand_ratio != 1 else None
        self.depthwise = Conv2d(mid_channels, mid_channels, kernel_size=kernel_size, stride=stride, groups=mid_channels, bias=False, norm=norm, activation=activation)
        self.se = SqueezeExcite(mid_channels, round(in_channels * 0.25), activation)
        self.project = Conv2d(mid_channels, out_channels, kernel_size=1, bias=False, norm=norm)
        self.use_residual = stride == 1 and in_channels == out_channels
        self.drop_path = DropPath(drop_path) if drop_path else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.expand(x) if self.expand is not None else x
        out = self.depthwise(out)
        out = self.se(out)
        out = self.project(out)
        if self.use_residual:
            if self.drop_path is not None:
                out = self.drop_path(out)
            out = out + x
        return out


class EfficientNet(Backbone):
    """
    support EfficientNet (https://arxiv.org/abs/1905.11946).
    """

    def __init__(
        self,
        arch: list[list[tuple[int, int, int, int, int]]],
        stem_channels: int,
        conv5_channels: int,
        input_shape: ShapeSpec | None = None,
        norm: str | dict | None = "BN",
        activation: str | dict = "SiLU",
        drop_path_rate: float = 0.0,
        *,
        out_features: list[str],
        freeze_at: int = 0,
        num_classes: int | None = None,
        dropout: float = 0.0,
    ):
        """
        Args:
            arch: Stages in execution order. Each stage is a list of MBConv groups
                specified as ``(repeats, out_channels, kernel_size, first_stride, expand_ratio)``.
                Only the first block in a group uses ``first_stride``. The rest use stride 1.
            stem_channels: Number of output channels in the stem.
            conv5_channels: Number of output channels in the optional final convolution.
            input_shape: Input image shape. Defaults to three input channels.
            norm: Normalization configuration, or ``None`` to disable normalization.
            activation: Activation function used by the stem, MBConv blocks, and conv5.
            drop_path_rate: Upper bound for the linearly increasing stochastic depth rate.
            out_features: Nonempty list of outputs selected from ``stem``, ``stage1`` through
                ``stage5``, and ``conv5``. Only layers needed for these outputs are built.
            freeze_at: Number of initial layers to freeze, counting the stem, each stage,
                and conv5 as one layer each.
            num_classes: When set, classify the deepest requested feature map and
                return the logits under ``linear``.
            dropout: Dropout probability before the classifier's linear layer.
        """
        super().__init__()

        if not out_features:
            raise ValueError("`out_features` must contain at least one feature.")

        num_stages = max([{"stage1": 1, "stage2": 2, "stage3": 3, "stage4": 4, "stage5": 5, "conv5": 5}.get(f, 0) for f in out_features])
        arch = arch[:num_stages]

        self._out_features = list(out_features)

        if input_shape is None:
            input_shape = ShapeSpec(channels=3)

        self.freeze_at = freeze_at

        self.stem = Stem(input_shape.channels, stem_channels, norm, activation)
        current_stride = self.stem.stride
        self._out_feature_strides["stem"] = current_stride

        total_blocks = sum(repeats for stage in arch for repeats, *_ in stage)
        block_index = 0
        in_channels = stem_channels
        self.stages = []
        for index, stage_cfg in enumerate(arch, start=1):
            blocks = []
            for repeats, out_channels, kernel_size, first_stride, expand_ratio in stage_cfg:
                for repeat in range(repeats):
                    stride = first_stride if repeat == 0 else 1
                    drop_path = drop_path_rate * block_index / total_blocks
                    blocks.append(MBConv(in_channels, out_channels, kernel_size, stride, expand_ratio, norm, activation, drop_path))
                    current_stride *= stride
                    in_channels = out_channels
                    block_index += 1

            name = f"stage{index}"
            self.add_module(name, nn.Sequential(*blocks))
            self.stages.append(name)
            self._out_feature_strides[name] = current_stride

        if "conv5" in self._out_features:
            self.conv5 = Conv2d(in_channels, conv5_channels, kernel_size=1, bias=False, norm=norm, activation=activation)
            self.stages.append("conv5")
            self._out_feature_strides["conv5"] = current_stride
            in_channels = conv5_channels

        if num_classes is not None:
            if num_classes <= 0:
                raise ValueError("`num_classes` must be positive.")

            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.linear = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_channels, num_classes),
            )

        children = [x[0] for x in self.named_children()]
        for out_feature in self._out_features:
            if out_feature not in children:
                raise ValueError(f"Unknown output feature {out_feature!r}. Available children: {', '.join(children)}")

        self.apply(self._init_weights)
        self.freeze(freeze_at)

    @staticmethod
    def build(name: str, **kwargs: Any) -> "EfficientNet":
        predefined = {
            "EfficientNet-B0": efficientnet_b0,
            "EfficientNet-B1": efficientnet_b1,
            "EfficientNet-B2": efficientnet_b2,
            "EfficientNet-B3": efficientnet_b3,
            "EfficientNet-B4": efficientnet_b4,
            "EfficientNet-B5": efficientnet_b5,
            "EfficientNet-B6": efficientnet_b6,
            "EfficientNet-B7": efficientnet_b7,
        }

        if name not in predefined:
            raise ValueError(f"`{name}` is not predefined for EfficientNet. Available names: {', '.join(predefined)}.")

        return predefined[name](**kwargs)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Conv2d):
            fan_out = math.prod(module.kernel_size) * module.out_channels // module.groups
            weight_init.normal_fill(module, std=math.sqrt(2.0 / fan_out))
        elif isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            weight_init.constant_fill(module, val=1.0, bias=0.0)
        elif isinstance(module, nn.Linear):
            bound = 1.0 / math.sqrt(module.out_features)
            weight_init.uniform_fill(module, a=-bound, b=bound)

    def freeze(self, freeze_at: int = 0):
        if freeze_at >= 1:
            self.stem.freeze()

        for index, name in enumerate(self.stages, start=2):
            if freeze_at >= index:
                stage = getattr(self, name)
                if name == "conv5":
                    stage.freeze()
                else:
                    stage.eval()
                    for block in stage:
                        block.freeze()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = {}
        x = self.stem(x)
        if "stem" in self._out_features:
            outputs["stem"] = x

        for name in self.stages:
            x = getattr(self, name)(x)
            if name in self._out_features:
                outputs[name] = x

        if hasattr(self, "linear"):
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            outputs["linear"] = self.linear(x)

        return outputs


@validate_factory_kwargs("arch", "stem_channels", "conv5_channels")
def efficientnet_b0(**kwargs: Any) -> EfficientNet:
    return EfficientNet(
        arch=[
            [(1, 16, 3, 1, 1)],
            [(2, 24, 3, 2, 6)],
            [(2, 40, 5, 2, 6)],
            [(3, 80, 3, 2, 6), (3, 112, 5, 1, 6)],
            [(4, 192, 5, 2, 6), (1, 320, 3, 1, 6)],
        ],
        stem_channels=32,
        conv5_channels=1280,
        **kwargs,
    )


@validate_factory_kwargs("arch", "stem_channels", "conv5_channels")
def efficientnet_b1(**kwargs: Any) -> EfficientNet:
    return EfficientNet(
        arch=[
            [(2, 16, 3, 1, 1)],
            [(3, 24, 3, 2, 6)],
            [(3, 40, 5, 2, 6)],
            [(4, 80, 3, 2, 6), (4, 112, 5, 1, 6)],
            [(5, 192, 5, 2, 6), (2, 320, 3, 1, 6)],
        ],
        stem_channels=32,
        conv5_channels=1280,
        **kwargs,
    )


@validate_factory_kwargs("arch", "stem_channels", "conv5_channels")
def efficientnet_b2(**kwargs: Any) -> EfficientNet:
    return EfficientNet(
        arch=[
            [(2, 16, 3, 1, 1)],
            [(3, 24, 3, 2, 6)],
            [(3, 48, 5, 2, 6)],
            [(4, 88, 3, 2, 6), (4, 120, 5, 1, 6)],
            [(5, 208, 5, 2, 6), (2, 352, 3, 1, 6)],
        ],
        stem_channels=32,
        conv5_channels=1408,
        **kwargs,
    )


@validate_factory_kwargs("arch", "stem_channels", "conv5_channels")
def efficientnet_b3(**kwargs: Any) -> EfficientNet:
    return EfficientNet(
        arch=[
            [(2, 24, 3, 1, 1)],
            [(3, 32, 3, 2, 6)],
            [(3, 48, 5, 2, 6)],
            [(5, 96, 3, 2, 6), (5, 136, 5, 1, 6)],
            [(6, 232, 5, 2, 6), (2, 384, 3, 1, 6)],
        ],
        stem_channels=40,
        conv5_channels=1536,
        **kwargs,
    )


@validate_factory_kwargs("arch", "stem_channels", "conv5_channels")
def efficientnet_b4(**kwargs: Any) -> EfficientNet:
    return EfficientNet(
        arch=[
            [(2, 24, 3, 1, 1)],
            [(4, 32, 3, 2, 6)],
            [(4, 56, 5, 2, 6)],
            [(6, 112, 3, 2, 6), (6, 160, 5, 1, 6)],
            [(8, 272, 5, 2, 6), (2, 448, 3, 1, 6)],
        ],
        stem_channels=48,
        conv5_channels=1792,
        **kwargs,
    )


@validate_factory_kwargs("arch", "stem_channels", "conv5_channels")
def efficientnet_b5(**kwargs: Any) -> EfficientNet:
    return EfficientNet(
        arch=[
            [(3, 24, 3, 1, 1)],
            [(5, 40, 3, 2, 6)],
            [(5, 64, 5, 2, 6)],
            [(7, 128, 3, 2, 6), (7, 176, 5, 1, 6)],
            [(9, 304, 5, 2, 6), (3, 512, 3, 1, 6)],
        ],
        stem_channels=48,
        conv5_channels=2048,
        **kwargs,
    )


@validate_factory_kwargs("arch", "stem_channels", "conv5_channels")
def efficientnet_b6(**kwargs: Any) -> EfficientNet:
    return EfficientNet(
        arch=[
            [(3, 32, 3, 1, 1)],
            [(6, 40, 3, 2, 6)],
            [(6, 72, 5, 2, 6)],
            [(8, 144, 3, 2, 6), (8, 200, 5, 1, 6)],
            [(11, 344, 5, 2, 6), (3, 576, 3, 1, 6)],
        ],
        stem_channels=56,
        conv5_channels=2304,
        **kwargs,
    )


@validate_factory_kwargs("arch", "stem_channels", "conv5_channels")
def efficientnet_b7(**kwargs: Any) -> EfficientNet:
    return EfficientNet(
        arch=[
            [(4, 32, 3, 1, 1)],
            [(7, 48, 3, 2, 6)],
            [(7, 80, 5, 2, 6)],
            [(10, 160, 3, 2, 6), (10, 224, 5, 1, 6)],
            [(13, 384, 5, 2, 6), (4, 640, 3, 1, 6)],
        ],
        stem_channels=64,
        conv5_channels=2560,
        **kwargs,
    )
