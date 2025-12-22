
import numpy as np
import pandas as pd
import random

from sklearn.neighbors import NearestNeighbors

from .catalog import query_gaia
from .utils import radec_to_vec,print_rotation_diagnostics
from .features import triangle_features
from .attitude import estimate_rotation
random.seed(42)
np.random.seed(42)


# ============================================================
# Helper functions (policy-agnostic)
# ============================================================

def select_bright_stars(df, n_select):
    """
    Select top-n brightest stars from centroid dataframe.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain 'brightness'
    n_select : int
        Number of stars to select

    Returns
    -------
    bright_idx : np.ndarray
        Indices of selected stars
    """
    n_select = min(n_select, len(df))
    return np.argsort(df.brightness.values)[-n_select:]


# ============================================================
# A1: Catalog acquisition
# ============================================================

def run_A1_catalogs(sensors):
    """
    A1: Query Gaia catalog for each sensor.
    """
    catalogs = {}

    for name, s in sensors.items():
        catalogs[name] = query_gaia(
            RA0=s["RA0"],
            DEC0=s["DEC0"],
            FOV_X=s["FOV_X"],
            FOV_Y=s["FOV_Y"]
        )

    return catalogs


# ============================================================
# A2: Catalog feature construction
# ============================================================

def run_A2_catalog_features(catalogs, n_bright=60):
    """
    A2: Build rotation-invariant features from catalog stars.
    """
    cat_features = {}

    for name, gaia in catalogs.items():
        gaia_bright = (
            gaia.sort_values("phot_g_mean_mag")
            .head(n_bright)
            .reset_index(drop=True)
        )

        sky_vecs = radec_to_vec(
            gaia_bright.ra.values,
            gaia_bright.dec.values
        )

        feats = triangle_features(sky_vecs)

        cat_features[name] = {
            "gaia": gaia_bright,
            "sky_vecs": sky_vecs,
            "features": feats
        }

    return cat_features


# ============================================================
# A3.1: Image centroid → camera-frame vectors
# ============================================================

def run_A3_image_vectors(sensors):
    """
    A3.1: Convert centroid CSVs into camera-frame unit vectors.
    """
    image_data = {}

    for name, s in sensors.items():
        df = pd.read_csv(s["csv"])

        x0, y0 = s["IMG_W"] / 2, s["IMG_H"] / 2
        pitch = s["PIXEL_UM"] * 1e-3  # microns → mm

        X = (df.x_centroid - x0) * pitch
        Y = (df.y_centroid - y0) * pitch
        Z = s["FOCAL_MM"] * np.ones_like(X)

        cam_vecs = np.vstack([X, Y, Z])
        cam_vecs /= np.linalg.norm(cam_vecs, axis=0)

        image_data[name] = {
            "df": df,
            "cam_vecs": cam_vecs
        }

    return image_data


# ============================================================
# A3.2: Feature matching (adaptive star selection)
# ============================================================

def run_A3_matching(image_data,
                    cat_features,
                    fraction=0.5,
                    min_stars=10,
                    max_stars=30,
                    n_match=15):
    """
    A3.2: Match image features with catalog features using nearest-neighbor search.
    """
    match_results = {}

    for name in image_data:
        cam_vecs = image_data[name]["cam_vecs"]
        df = image_data[name]["df"]

        # ---- Adaptive bright-star selection policy ----
        n_total = len(df)
        n_select = int(fraction * n_total)
        n_select = max(min_stars, min(max_stars, n_select))

        bright_idx = select_bright_stars(df, n_select)
        cam_bright = cam_vecs[:, bright_idx]

        # ---- Feature construction ----
        img_feat = triangle_features(cam_bright)
        cat_feat = np.array(cat_features[name]["features"])

        # ---- Nearest-neighbor query ----
        nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree")
        nn.fit(cat_feat)

        dist, idx = nn.kneighbors(np.array(img_feat))

        match_df = (
            pd.DataFrame({
                "img_bright_idx": range(len(img_feat)),
                "cat_bright_idx": idx.flatten(),
                "feature_distance": dist.flatten()
            })
            .sort_values("feature_distance")
            .head(n_match)
            .reset_index(drop=True)
        )

        match_results[name] = {
            "bright_idx": bright_idx,
            "match_df": match_df
        }

    return match_results


# ============================================================
# A4: Attitude estimation and verification
# ============================================================

def run_A4_attitude(image_data,
                    cat_features,
                    match_results,
                    n_iter=300):
    """
    A4: Estimate attitude using RANSAC + Wahba problem.
    """
    attitude = {}

    for name in image_data:
        cam_vecs = image_data[name]["cam_vecs"]
        match_df = match_results[name]["match_df"]
        bright_idx = match_results[name]["bright_idx"]

        cam_bright = cam_vecs[:, bright_idx]

        img_sel = cam_bright[:, match_df.img_bright_idx.values]
        cat_sel = cat_features[name]["sky_vecs"][:, match_df.cat_bright_idx.values]

        best_R, best_err = None, np.inf

        for _ in range(n_iter):
            idx = random.sample(range(img_sel.shape[1]), 3)

            R_try = estimate_rotation(
                img_sel[:, idx],
                cat_sel[:, idx]
            )

            errs = np.rad2deg(
                np.arccos(
                    np.clip(
                        np.sum((R_try @ cat_sel) * img_sel, axis=0),
                        -1, 1
                    )
                )
            )

            if errs.mean() < best_err:
                best_err = errs.mean()
                best_R = R_try

        attitude[name] = {
            "R": best_R,
            "mean_residual": best_err
        }

    return attitude
