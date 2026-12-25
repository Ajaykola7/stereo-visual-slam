"""Recognise a place seen before, without a trained vocabulary.

Each descriptor is filed under a few short keys, every key being a random choice
of its bits (locality-sensitive hashing). Nearly equal descriptors often share a
key and unrelated ones almost never do, so counting shared keys finds old
keyframes that show the same corners. Keys that turn up everywhere count less.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


class PlaceIndex:
    def __init__(self, tables=10, bits=22, seed=0):
        rng = np.random.default_rng(seed)
        self.choice = np.stack([rng.choice(256, bits, replace=False) for _ in range(tables)])
        self.powers = 1 << np.arange(bits, dtype=np.int64)
        self.buckets = [defaultdict(list) for _ in range(tables)]
        self.count = 0

    def _keys(self, descriptors):
        bits = np.unpackbits(descriptors, axis=1).astype(np.int64)
        return [np.unique(bits[:, chosen] @ self.powers) for chosen in self.choice]

    def add(self, descriptors):
        """File a keyframe. Returns its number."""
        for buckets, keys in zip(self.buckets, self._keys(descriptors)):
            for key in keys.tolist():
                buckets[key].append(self.count)
        self.count += 1
        return self.count - 1

    def scores(self, descriptors):
        """Similarity of every filed keyframe to these descriptors. Larger is more alike."""
        total = np.zeros(self.count)
        for buckets, keys in zip(self.buckets, self._keys(descriptors)):
            for key in keys.tolist():
                seen = buckets.get(key)
                if seen:
                    total[seen] += np.log(1 + self.count / len(seen))
        return total
