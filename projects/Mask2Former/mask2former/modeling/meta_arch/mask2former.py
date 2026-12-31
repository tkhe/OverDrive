import torch
import torch.nn as nn
import torch.nn.functional as F
from overdrive.modeling.backbone import Backbone
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.meta_arch import Detector
from overdrive.modeling.neck import Neck
from overdrive.structures import BitMasks
from overdrive.structures import ImageList
from overdrive.structures import Instances

__all__ = ["Mask2Former"]


class Mask2Former(Detector):
    """
    support Mask2Former (https://arxiv.org/abs/2112.01527).
    """

    def __init__(
        self,
        *,
        backbone: Backbone,
        neck: Neck | None = None,
        transformer: nn.Module,
        mask_head: DenseHead,
        pixel_mean: list[float],
        pixel_std: list[float],
    ):
        super().__init__()

        if not isinstance(backbone, Backbone):
            raise TypeError(f"Expected backbone to be a Backbone instance, but got {type(backbone).__name__}.")

        if neck is not None and not isinstance(neck, Neck):
            raise TypeError(f"Expected neck to be a Neck instance, but got {type(neck).__name__}.")

        if not isinstance(transformer, nn.Module):
            raise TypeError(f"Expected transformer to be an nn.Module instance, but got {type(transformer).__name__}.")

        if not isinstance(mask_head, DenseHead):
            raise TypeError(f"Expected mask_head to be a DenseHead instance, but got {type(mask_head).__name__}.")

        self.backbone = backbone
        self.neck = neck
        self.transformer = transformer
        self.mask_head = mask_head
        self.num_queries = transformer.num_queries
        self.num_feature_levels = transformer.num_feature_levels
        self.embed_dim = transformer.embed_dim

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

        self.init_weights()

    def init_weights(self):
        self.mask_head.init_weights()

    @torch.no_grad()
    def preprocess_gt(self, batched_inputs: list[dict], images: ImageList) -> list[Instances]:
        """
        Build mask classification targets from the OverDrive dataset mappers.

        Keep each instance mask and add one mask per semantic class present.
        For panoptic inputs, only stuff classes contribute semantic masks.
        """
        padded_height, padded_width = images.tensor.shape[-2:]
        targets = []
        for inputs, (height, width) in zip(batched_inputs, images.image_sizes, strict=True):
            instances = inputs.get("instances")
            sem_seg = inputs.get("sem_seg")
            if instances is None and sem_seg is None:
                raise KeyError("Mask2Former training requires 'instances' or 'sem_seg' for every image.")

            classes = []
            masks = []
            if instances is not None:
                instance_masks = instances.gt_masks
                if isinstance(instance_masks, BitMasks):
                    instance_masks = instance_masks.tensor
                if instance_masks.shape != (len(instances), height, width):
                    raise ValueError(f"Expected gt_masks of shape {(len(instances), height, width)}, but got {tuple(instance_masks.shape)}.")
                classes.append(instances.gt_classes.to(device=self.device, dtype=torch.long))
                masks.append(instance_masks.to(device=self.device, dtype=torch.bool))

            if sem_seg is not None:
                if sem_seg.shape != (height, width):
                    raise ValueError(f"Expected sem_seg of shape {(height, width)}, but got {tuple(sem_seg.shape)}.")
                sem_seg = sem_seg.to(device=self.device, dtype=torch.long)
                labels = torch.unique(sem_seg, sorted=True)
                valid = (labels >= 0) & (labels < self.mask_head.num_classes)
                if instances is not None:
                    # The panoptic semantic map also includes things, even crowd regions.
                    stuff_ids = list(inputs["metadata"].stuff_dataset_id_to_contiguous_id.values())
                    valid &= torch.isin(labels, labels.new_tensor(stuff_ids))
                labels = labels[valid]
                classes.append(labels)
                masks.append(sem_seg[None] == labels[:, None, None])

            gt_classes = torch.cat(classes) if len(classes) > 1 else classes[0]
            gt_masks = torch.cat(masks) if len(masks) > 1 else masks[0]
            # Point sampling uses coordinates normalized to the padded batch.
            if (height, width) != (padded_height, padded_width):
                gt_masks = F.pad(gt_masks, (0, padded_width - width, 0, padded_height - height))
            targets.append(Instances((padded_height, padded_width), gt_classes=gt_classes, gt_masks=gt_masks))
        return targets

    def forward(self, batched_inputs: list[dict]):
        images = self.preprocess_image(batched_inputs)

        features = self.backbone(images.tensor)
        if self.with_neck:
            features = self.neck(features)

        hidden_states, mask_preds = self.transformer(features=features, mask_embed=self.mask_head.mask_embed)
        cls_scores, mask_preds = self.mask_head(hidden_states, mask_preds)

        if self.training:
            gt_instances = self.preprocess_gt(batched_inputs, images)
            return self.mask_head.loss(cls_scores, mask_preds, gt_instances)
        else:
            padded_height, padded_width = images.tensor.shape[-2:]
            output_sizes = []
            transforms = []
            for inputs, image_size in zip(batched_inputs, images.image_sizes, strict=True):
                height = inputs.get("height", image_size[0])
                width = inputs.get("width", image_size[1])
                output_sizes.append((height, width))
                transforms.append(inputs.get("transforms"))

            return self.mask_head.inference(
                cls_scores,
                mask_preds,
                image_sizes=images.image_sizes,
                padded_size=(padded_height, padded_width),
                output_sizes=output_sizes,
                transforms=transforms,
            )

    def export_onnx(self, tensors):
        raise NotImplementedError("Mask2Former ONNX export is not implemented")
