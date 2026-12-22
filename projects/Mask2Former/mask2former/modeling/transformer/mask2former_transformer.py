import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from overdrive.layers import Conv2d
from overdrive.layers import FFN
from overdrive.layers import get_norm
from overdrive.layers import weight_init
from overdrive.modeling.transformer import SinePositionEmbedding
from overdrive.ops import MultiScaleDeformableAttention
from torch.utils import checkpoint

__all__ = [
    "Mask2FormerTransformer",
    "Mask2FormerTransformerDecoder",
    "Mask2FormerTransformerEncoder",
]


class Mask2FormerTransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: int = 4,
        attn_dropout: float = 0.0,
        feedforward_channels: int = 1024,
        ffn_dropout: float = 0.0,
        norm: str | dict = "LN",
        activation: str | dict = "ReLU",
    ):
        super().__init__()

        self.attn = MultiScaleDeformableAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.norm1 = get_norm(norm, embed_dim)
        self.ffn = FFN(embed_dim, feedforward_channels, embed_dim, activation=activation, drop=ffn_dropout)
        self.norm2 = get_norm(norm, embed_dim)

        # Leave the deformable attention's radial sampling initialization intact.
        nn.init.xavier_uniform_(self.ffn.fc1.weight)
        nn.init.xavier_uniform_(self.ffn.fc2.weight)

    def forward(
        self,
        query: torch.Tensor,
        query_pos: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
    ):
        query = self.attn(
            query=query,
            value=query,
            query_pos=query_pos,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
        )
        query = self.norm1(query)
        return self.norm2(query + self.ffn(query))


class Mask2FormerTransformerEncoder(nn.Module):
    """
    Encode the coarsest levels and fuse finer ChannelMapper outputs for mask prediction.

    Supply in_features in order of decreasing spatial resolution. Each feature
    must have embed_dim channels. The first feature determines the mask resolution.
    """

    def __init__(
        self,
        in_features: list[str],
        num_layers: int = 6,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: int = 4,
        attn_dropout: float = 0.0,
        feedforward_channels: int = 1024,
        ffn_dropout: float = 0.0,
        norm: str | dict = "LN",
        activation: str | dict = "ReLU",
        mask_dim: int = 256,
        use_checkpoint: bool = False,
    ):
        super().__init__()

        if not 1 <= num_levels <= len(in_features):
            raise ValueError("num_levels must be positive and cannot exceed the number of input features")
        if num_layers < 1 or num_points < 1:
            raise ValueError("The encoder requires at least one layer and one sampling point")
        if embed_dim % 4:
            raise ValueError("embed_dim must be divisible by four for sine position embeddings")

        self.in_features = list(in_features)
        self.num_layers = num_layers
        self.num_levels = num_levels
        self.embed_dim = embed_dim
        self.mask_dim = mask_dim
        self.use_checkpoint = use_checkpoint
        self.position_embedding = SinePositionEmbedding(embed_dim, temperature=10000, normalize=True)
        self.level_embed = nn.Embedding(num_levels, embed_dim)
        self.layers = nn.ModuleList(
            Mask2FormerTransformerEncoderLayer(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_levels=num_levels,
                num_points=num_points,
                attn_dropout=attn_dropout,
                feedforward_channels=feedforward_channels,
                ffn_dropout=ffn_dropout,
                norm=norm,
                activation=activation,
            )
            for _ in range(num_layers)
        )

        self.output_convs = nn.ModuleList()
        for _ in range(len(in_features) - num_levels):
            conv = Conv2d(embed_dim, embed_dim, kernel_size=3, bias=False, norm=nn.GroupNorm(math.gcd(32, embed_dim), embed_dim), activation="ReLU")
            weight_init.c2_xavier_fill(conv)
            self.output_convs.append(conv)
        self.mask_features = Conv2d(embed_dim, mask_dim, kernel_size=1)
        weight_init.c2_xavier_fill(self.mask_features)

    def forward(self, features: dict[str, torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Return the mask features and the encoded feature maps, ordered coarse to fine.
        """
        inputs = [features[name] for name in reversed(self.in_features)]
        batch_size = inputs[0].shape[0]

        # Keep deformable attention and its sampling coordinates in FP32 under AMP.
        with torch.autocast(device_type=inputs[0].device.type, enabled=False):
            sources, positions, references, shapes = [], [], [], []
            for level, feature in enumerate(inputs[: self.num_levels]):
                height, width = feature.shape[-2:]
                shapes.append((height, width))
                sources.append(feature.float().flatten(2).transpose(1, 2))

                # Every location is valid, so positions and pixel centers are shared across the batch.
                mask = feature.new_zeros((1, height, width), dtype=torch.bool)
                pos = self.position_embedding(mask).flatten(2).transpose(1, 2)
                positions.append(pos + self.level_embed.weight[level])
                y, x = torch.meshgrid(
                    (torch.arange(height, device=feature.device, dtype=torch.float32) + 0.5) / height,
                    (torch.arange(width, device=feature.device, dtype=torch.float32) + 0.5) / width,
                    indexing="ij",
                )
                references.append(torch.stack((x, y), -1).reshape(-1, 2))

            memory = torch.cat(sources, dim=1)
            query_pos = torch.cat(positions, dim=1)
            reference_points = torch.cat(references)[None, :, None, :].expand(batch_size, -1, self.num_levels, -1)
            spatial_shapes = memory.new_tensor(shapes, dtype=torch.long)
            level_start_index = torch.cat((spatial_shapes.new_zeros(1), spatial_shapes.prod(1).cumsum(0)[:-1]))

            for layer in self.layers:
                if self.use_checkpoint and self.training:
                    memory = checkpoint.checkpoint(layer, memory, query_pos, reference_points, spatial_shapes, level_start_index, use_reentrant=False)
                else:
                    memory = layer(memory, query_pos, reference_points, spatial_shapes, level_start_index)

            chunks = memory.split([h * w for h, w in shapes], dim=1)
            multi_scale_features = [x.transpose(1, 2).reshape(batch_size, self.embed_dim, h, w) for x, (h, w) in zip(chunks, shapes, strict=True)]

            fused = multi_scale_features[-1]
            for lateral, conv in zip(inputs[self.num_levels :], self.output_convs, strict=True):
                fused = F.interpolate(fused, size=lateral.shape[-2:], mode="bilinear", align_corners=False)
                fused = conv(lateral.float() + fused)
            return self.mask_features(fused), multi_scale_features


class Mask2FormerTransformerDecoderLayer(nn.Module):
    """Masked cross-attention followed by query self-attention and a feed-forward network."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        attn_dropout: float = 0.0,
        feedforward_channels: int = 2048,
        ffn_dropout: float = 0.0,
        norm: str | dict = "LN",
        activation: str | dict = "ReLU",
    ):
        super().__init__()

        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=attn_dropout, batch_first=True)
        self.norm1 = get_norm(norm, embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=attn_dropout, batch_first=True)
        self.norm2 = get_norm(norm, embed_dim)
        self.ffn = FFN(embed_dim, feedforward_channels, embed_dim, activation=activation, drop=ffn_dropout)
        self.norm3 = get_norm(norm, embed_dim)

        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        query_pos: torch.Tensor,
        key_pos: torch.Tensor,
        cross_attn_mask: torch.Tensor,
    ):
        attended = self.cross_attn(query + query_pos, memory + key_pos, memory, attn_mask=cross_attn_mask, need_weights=False)[0]
        query = self.norm1(query + attended)
        positioned_query = query + query_pos
        attended = self.self_attn(positioned_query, positioned_query, query, need_weights=False)[0]
        query = self.norm2(query + attended)
        return self.norm3(query + self.ffn(query))


class Mask2FormerTransformerDecoder(nn.Module):
    """Use the previous mask prediction to restrict each query's attention at the next scale."""

    def __init__(
        self,
        num_layers: int = 9,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 3,
        num_queries: int = 100,
        attn_dropout: float = 0.0,
        feedforward_channels: int = 2048,
        ffn_dropout: float = 0.0,
        norm: str | dict = "LN",
        activation: str | dict = "ReLU",
        use_checkpoint: bool = False,
    ):
        super().__init__()

        if num_layers < 0 or num_levels < 1 or num_queries < 1:
            raise ValueError("num_layers must be nonnegative and num_levels and num_queries must be positive")
        if embed_dim % 4:
            raise ValueError("embed_dim must be divisible by four for sine position embeddings")

        self.num_layers = num_layers
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_queries = num_queries
        self.embed_dim = embed_dim
        self.use_checkpoint = use_checkpoint
        self.position_embedding = SinePositionEmbedding(embed_dim, temperature=10000, normalize=True)
        self.level_embed = nn.Embedding(num_levels, embed_dim)
        self.query_feat = nn.Embedding(num_queries, embed_dim)
        self.query_embed = nn.Embedding(num_queries, embed_dim)
        self.layers = nn.ModuleList(
            Mask2FormerTransformerDecoderLayer(
                embed_dim=embed_dim,
                num_heads=num_heads,
                attn_dropout=attn_dropout,
                feedforward_channels=feedforward_channels,
                ffn_dropout=ffn_dropout,
                norm=norm,
                activation=activation,
            )
            for _ in range(num_layers)
        )
        self.post_norm = get_norm(norm, embed_dim)

    def forward(
        self,
        multi_scale_features: list[torch.Tensor],
        mask_features: torch.Tensor,
        mask_embed: nn.Module,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if len(multi_scale_features) != self.num_levels:
            raise ValueError(f"Expected {self.num_levels} encoded feature levels, got {len(multi_scale_features)}")

        memories, positions = [], []
        for level, feature in enumerate(multi_scale_features):
            mask = feature.new_zeros((1, *feature.shape[-2:]), dtype=torch.bool)
            positions.append(self.position_embedding(mask).flatten(2).transpose(1, 2))
            memories.append(feature.flatten(2).transpose(1, 2) + self.level_embed.weight[level])

        batch_size = mask_features.shape[0]
        query = self.query_feat.weight.unsqueeze(0).expand(batch_size, -1, -1)
        query_pos = self.query_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)

        # Supervise the initial learned queries as well as the output of each decoder layer.
        hidden_states = [self.post_norm(query)]
        mask_preds = [torch.einsum("bqc,bchw->bqhw", mask_embed(hidden_states[0]), mask_features)]
        for idx, layer in enumerate(self.layers):
            level = idx % self.num_levels
            size = multi_scale_features[level].shape[-2:]
            logits = F.interpolate(mask_preds[-1].detach(), size=size, mode="bilinear", align_corners=False)
            blocked = logits.sigmoid().flatten(2) < 0.5
            # A query predicting only background must still be able to attend to the entire level.
            blocked = blocked & ~blocked.all(dim=-1, keepdim=True)
            cross_attn_mask = blocked.repeat_interleave(self.num_heads, dim=0)

            if self.use_checkpoint and self.training:
                query = checkpoint.checkpoint(layer, query, memories[level], query_pos, positions[level], cross_attn_mask, use_reentrant=False)
            else:
                query = layer(query, memories[level], query_pos, positions[level], cross_attn_mask)

            hidden_state = self.post_norm(query)
            hidden_states.append(hidden_state)
            mask_preds.append(torch.einsum("bqc,bchw->bqhw", mask_embed(hidden_state), mask_features))

        return torch.stack(hidden_states), mask_preds


class Mask2FormerTransformer(nn.Module):
    def __init__(self, encoder: Mask2FormerTransformerEncoder, decoder: Mask2FormerTransformerDecoder):
        super().__init__()

        if encoder.embed_dim != decoder.embed_dim or encoder.num_levels != decoder.num_levels:
            raise ValueError("Encoder and decoder must agree on embed_dim and num_levels")

        self.encoder = encoder
        self.decoder = decoder
        self.in_features = encoder.in_features
        self.embed_dim = encoder.embed_dim
        self.num_feature_levels = encoder.num_levels
        self.num_queries = decoder.num_queries

    def forward(self, features: dict[str, torch.Tensor], mask_embed: nn.Module) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Apply the head's shared mask projection during decoding. Return normalized
        queries (L+1, B, Q, C) and L+1 mask logits (B, Q, H, W) in both modes.
        """
        mask_features, multi_scale_features = self.encoder(features)
        return self.decoder(multi_scale_features, mask_features, mask_embed)
