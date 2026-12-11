"""PyTorch dataset over the preprocessed cache (imports torch)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..workspace import CaseCache


class CachedBraTS(Dataset):
    """Yields ``(x, y)``: float32 tensors of shape (4, D, H, W) and (2, D, H, W)."""

    def __init__(self, case_ids, cache: CaseCache):
        self.ids = list(case_ids)
        self.cache = cache

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        x, y = self.cache.load(self.ids[i])
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))


def make_loader(case_ids, cache: CaseCache, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(CachedBraTS(case_ids, cache), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())
