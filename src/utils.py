
import numpy as np

def print_rotation_diagnostics(name, R):
    det = np.linalg.det(R)
    ortho_err = np.linalg.norm(R.T @ R - np.eye(3))

    print(f"\n{name} — Rotation matrix diagnostics")
    print("Rotation matrix R:")
    print(np.array2string(R, formatter={'float_kind':lambda x: f'{x: .5f}'}))
    print(f"Determinant det(R): {det:.6f}")
    print(f"Orthogonality error ||RᵀR − I||: {ortho_err:.2e}")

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
