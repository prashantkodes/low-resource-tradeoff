"""
splits.py -- the two sampling steps that define a "low-resource" condition.

Step A  make_test_split : one fixed stratified 70/30 split per dataset
                          (seed 42, never changes, test set never touched).
Step B  draw_subset     : a stratified n-row training subset drawn ONLY from
                          the 70% pool, controlled by the experiment seed.
Both return row INDICES into the original dataset, so every run can be
audited later (outputs/<pilot>/train_indices.json).
"""
import numpy as np
from sklearn.model_selection import train_test_split

from .config import TEST_FRACTION, TEST_SPLIT_SEED


def make_test_split(y):
    idx = np.arange(len(y))
    pool_idx, test_idx = train_test_split(
        idx, test_size=TEST_FRACTION, stratify=y, random_state=TEST_SPLIT_SEED)
    return np.sort(pool_idx), np.sort(test_idx)


def draw_subset(y, pool_idx, n, seed):
    if n >= len(pool_idx):
        raise ValueError(f"n={n} >= pool size {len(pool_idx)}")
    sub_idx, _ = train_test_split(
        pool_idx, train_size=n, stratify=y.iloc[pool_idx], random_state=seed)
    return np.sort(sub_idx)
