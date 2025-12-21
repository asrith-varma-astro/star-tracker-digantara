import numpy as np

def estimate_rotation(v_cam, v_sky):
    """
    Estimate optimal rotation using Wahba's problem (SVD).
    Ensures det(R) = +1.
    """
    A = v_cam @ v_sky.T
    U, _, Vt = np.linalg.svd(A)
    R = U @ Vt

    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt

    return R
