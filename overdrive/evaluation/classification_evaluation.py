import logging
from numbers import Integral

import torch

from overdrive.data.catalog import DatasetCatalog
from overdrive.utils import comm
from .evaluator import DatasetEvaluator

__all__ = ["ClassificationEvaluator"]


class ClassificationEvaluator(DatasetEvaluator):
    """
    Compute single-label Top-1 and Top-5 accuracy as percentages.

    Each input's ``file_name`` identifies its ground-truth category in the registered dataset.
    Outputs must be a list of dictionaries, one per image in input order.
    Each dictionary must contain ``scores``, a floating-point tensor of shape
    ``[num_classes]`` with a confidence score for each zero-based category ID.
    """

    def __init__(self, dataset_name: str, distributed: bool = True):
        self._dataset_name = dataset_name
        self._distributed = distributed
        self._input_file_to_label = {record["file_name"]: record["category_id"] for record in DatasetCatalog.get(dataset_name)}

        self.reset()

    def reset(self):
        self._num_classes = None
        self._total = 0
        self._top1_correct = None
        self._top5_correct = None

    def process(self, inputs, outputs):
        if len(inputs) != len(outputs):
            raise ValueError(f"Expected one output per input, got {len(outputs)} outputs for {len(inputs)} inputs.")

        if not inputs:
            return

        num_classes = self._num_classes
        labels = []
        scores = []
        for sample, prediction in zip(inputs, outputs, strict=True):
            score = prediction["scores"]
            if not isinstance(score, torch.Tensor) or not score.is_floating_point():
                raise TypeError("scores must be a floating-point tensor.")

            if score.ndim != 1 or score.numel() == 0:
                raise ValueError(f"Expected non-empty scores of shape [num_classes], got {tuple(score.shape)}.")

            if num_classes is None:
                num_classes = score.numel()

            if score.numel() != num_classes:
                raise ValueError(f"Expected {num_classes} classes, got {score.numel()}.")

            label = self._input_file_to_label[sample["file_name"]]
            if not isinstance(label, Integral) or isinstance(label, bool) or not 0 <= label < num_classes:
                raise ValueError(f"Expected integer category_id in [0, {num_classes}), got {label!r}.")

            labels.append(label)
            scores.append(score)

        scores = torch.stack(scores)
        targets = torch.tensor(labels, dtype=torch.long, device=scores.device)
        indices = scores.topk(min(5, num_classes), dim=1).indices
        matches = indices.eq(targets[:, None])

        # Keep counters on the prediction device to avoid synchronizing every batch.
        if self._top1_correct is None:
            self._top1_correct = torch.zeros((), dtype=torch.long, device=scores.device)
            self._top5_correct = torch.zeros((), dtype=torch.long, device=scores.device)

        self._top1_correct += matches[:, 0].sum()
        self._top5_correct += matches.any(dim=1).sum()
        self._total += len(inputs)
        self._num_classes = num_classes

    def evaluate(self):
        top1 = self._top1_correct.item() if self._top1_correct is not None else 0
        top5 = self._top5_correct.item() if self._top5_correct is not None else 0
        total = self._total

        if self._distributed:
            counts = comm.gather((top1, top5, total))
            if not comm.is_main_process():
                return None

            top1, top5, total = map(sum, zip(*counts, strict=True))

        if total == 0:
            logger = logging.getLogger(__name__)
            logger.warning("No samples to evaluate for %s.", self._dataset_name)
            return {}

        return {"classification": {"top1": 100.0 * top1 / total, "top5": 100.0 * top5 / total}}
