"""Shared, content-independent packet order for the split-only transport."""
import hashlib

import numpy as np


def shared_order(sequence, frame):
    identity = f"split-only-v1/{sequence}/{frame}".encode()
    # Sort fixed digests instead of using an implementation-dependent PRNG state.
    return np.array(sorted(range(8), key=lambda j: hashlib.sha256(identity + bytes([j])).digest()))
