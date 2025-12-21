import numpy as np

def radec_to_vec(ra, dec):
    """
    Convert RA/DEC in degrees to 3D unit vectors.
    """
    ra = np.deg2rad(ra)
    dec = np.deg2rad(dec)

    return np.vstack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec)
    ])
