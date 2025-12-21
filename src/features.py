import numpy as np
from itertools import combinations

def triangle_features(vectors, k=5):
    """
    Create rotation-invariant triangle ratio features.
    """
    feats = []
    eps = 1e-6

    for i in range(vectors.shape[1]):
        ang = np.arccos(np.clip(vectors[:, i].T @ vectors, -1, 1))
        nbrs = np.argsort(ang)[1:k+1]

        tri = []
        for j, l in combinations(nbrs, 2):
            r1 = ang[j] / (ang[l] + eps)
            r2 = ang[l] / (ang[j] + eps)
            tri.append(sorted([r1, r2]))

        feats.append(np.mean(tri, axis=0))

    return feats
