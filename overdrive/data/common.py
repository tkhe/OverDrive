import contextlib
import copy
import logging
import pickle
import random
from collections.abc import Callable

import numpy as np
import torch
import torch.utils.data as data

from overdrive.utils.serialize import PicklableWrapper

__all__ = [
    "AspectRatioGroupedDataLoader",
    "DatasetFromList",
    "MapDataset",
]

logger = logging.getLogger(__name__)


class MapDataset(data.Dataset):
    """
    Apply a mapper to a map-style dataset, retrying another index if it returns None.
    """

    def __init__(self, dataset, map_func):
        self._dataset = dataset
        self._map_func = PicklableWrapper(map_func)  # wrap so that a lambda will work

        self._rng = random.Random(42)
        self._fallback_candidates = set(range(len(dataset)))

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        retry_count = 0
        cur_idx = int(idx)

        while True:
            data = self._map_func(self._dataset[cur_idx])
            if data is not None:
                self._fallback_candidates.add(cur_idx)
                return data

            # _map_func fails for this idx, use a random new index from the pool
            retry_count += 1
            self._fallback_candidates.discard(cur_idx)
            cur_idx = self._rng.sample(tuple(self._fallback_candidates), k=1)[0]

            if retry_count >= 3:
                logger = logging.getLogger(__name__)
                logger.warning(f"Failed to apply `_map_func` for idx: {idx}, retry count: {retry_count}")


class _TorchSerializedList:
    """
    A list-like object whose items are serialized and stored in a torch tensor. When
    launching a process that uses TorchSerializedList with "fork" start method,
    the subprocess can read the same buffer without triggering copy-on-access. When
    launching a process that uses TorchSerializedList with "spawn/forkserver" start
    method, the list will be pickled by a special ForkingPickler registered by PyTorch
    that moves data to shared memory. In both cases, this allows parent and child
    processes to share RAM for the list data, hence avoids the issue in
    https://github.com/pytorch/pytorch/issues/13246.

    See also https://ppwwyyxx.com/blog/2022/Demystify-RAM-Usage-in-Multiprocess-DataLoader/
    on how it works.
    """

    def __init__(self, lst: list):
        self._lst = lst

        def _serialize(data):
            buffer = pickle.dumps(data, protocol=-1)
            return np.frombuffer(buffer, dtype=np.uint8)

        logger.info(f"Serializing {len(self._lst)} elements to byte tensors and concatenating them all ...")

        self._lst = [_serialize(x) for x in self._lst]
        self._addr = np.asarray([len(x) for x in self._lst], dtype=np.int64)
        self._addr = torch.from_numpy(np.cumsum(self._addr))
        self._lst = torch.from_numpy(np.concatenate(self._lst))

        logger.info(f"Serialized dataset takes {len(self._lst) / (1024**2):.2f} MiB")

    def __len__(self):
        return len(self._addr)

    def __getitem__(self, idx):
        start_addr = 0 if idx == 0 else self._addr[idx - 1].item()
        end_addr = self._addr[idx].item()
        bytes = memoryview(self._lst[start_addr:end_addr].numpy())

        return pickle.loads(bytes)


_DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD = _TorchSerializedList


@contextlib.contextmanager
def set_default_dataset_from_list_serialize_method(new):
    """
    Context manager for using custom serialize function when creating DatasetFromList
    """

    global _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD
    orig = _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD
    _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD = new
    yield
    _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD = orig


class DatasetFromList(data.Dataset):
    """
    Wrap a list to a torch Dataset. It produces elements of the list as data.
    """

    def __init__(
        self,
        lst: list,
        copy: bool = True,
        serialize: bool | Callable = True,
    ):
        """
        Args:
            lst (list): a list which contains elements to produce.
            copy (bool): whether to deepcopy the element when producing it,
                so that the result can be modified in place without affecting the
                source in the list.
            serialize (bool or callable): whether to serialize the stroage to other
                backend. If `True`, the default serialize method will be used, if given
                a callable, the callable will be used as serialize method.
        """
        if not isinstance(serialize, (bool, Callable)):
            raise TypeError(f"Unsupported type for argument `serailzie`: {serialize}")

        self._lst = lst
        self._copy = copy
        self._serialize = serialize is not False

        if self._serialize:
            serialize_method = serialize if isinstance(serialize, Callable) else _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD
            logger.info(f"Serializing the dataset using: {serialize_method}")
            self._lst = serialize_method(self._lst)

    def __len__(self):
        return len(self._lst)

    def __getitem__(self, idx):
        if self._copy and not self._serialize:
            return copy.deepcopy(self._lst[idx])
        else:
            return self._lst[idx]


class AspectRatioGroupedDataLoader:
    """
    Group mapped samples by orientation in the training process.

    The inner DataLoader yields one sample at a time. Its mapper may supply
    width and height even when the original dataset records lack them.
    Only complete groups are passed to the optional collator.
    """

    def __init__(self, data_loader: data.DataLoader, batch_size: int, collate_fn: Callable | None = None):
        self.data_loader = data_loader
        self.batch_size = batch_size
        self.collate_fn = collate_fn

    @property
    def dataset(self):
        return self.data_loader.dataset

    @property
    def sampler(self):
        return self.data_loader.sampler

    def __iter__(self):
        buckets = [[], []]
        for sample in self.data_loader:
            bucket_id = 0 if sample["width"] > sample["height"] else 1
            bucket = buckets[bucket_id]
            bucket.append(sample)
            if len(bucket) == self.batch_size:
                buckets[bucket_id] = []
                batch = self.collate_fn(bucket) if self.collate_fn is not None else bucket
                if batch is not None:
                    yield batch
