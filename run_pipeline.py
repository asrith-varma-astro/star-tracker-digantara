# run_pipeline.py
%%writefile run_pipeline.py
import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("plots", exist_ok=True)
from src.utils import radec_to_vec,print_rotation_diagnostics
from src.pipeline import (
    run_A1_catalogs,
    run_A2_catalog_features,
    run_A3_image_vectors,
    run_A3_matching,
    run_A4_attitude
)

# -------------------------------------------------
# Ensure output directories exist
# -------------------------------------------------
os.makedirs("plots", exist_ok=True)
os.makedirs("results", exist_ok=True)

# -------------------------------------------------
# Load sensor configuration
# -------------------------------------------------
with open("configs/sensors.yaml") as f:
    sensors = yaml.safe_load(f)

print("Loaded sensors:")
for k in sensors:
    print(" ", k)

# -------------------------------------------------
# A1: Catalog acquisition
# -------------------------------------------------
catalogs = run_A1_catalogs(sensors)

# -------------------------------------------------
# A1: Per-sensor FoV plots
# -------------------------------------------------
for name, s in sensors.items():
    gaia = catalogs[name]

    plt.figure(figsize=(5, 4))
    plt.scatter(gaia.ra, gaia.dec, s=6, alpha=0.5)
    plt.scatter(s["RA0"], s["DEC0"], c="r", marker="x", s=80)

    plt.xlabel("RA (deg)")
    plt.ylabel("DEC (deg)")
    plt.gca().invert_xaxis()
    plt.title(f"A1: Catalog FoV — {name}")
    plt.tight_layout()

    out = f"plots/A1_catalog_fov_{name}.png"
    plt.savefig(out, dpi=200)
    plt.close()

    print(f"Saved {out}")

# -------------------------------------------------
# A2: Catalog feature construction
# -------------------------------------------------
cat_features = run_A2_catalog_features(catalogs)
# -------------------------------------------------
# A2: Catalog feature distributions
# -------------------------------------------------
for name in sensors:
    feats = np.array(cat_features[name]["features"])

    plt.figure(figsize=(5, 4))
    plt.hist(feats[:, 0], bins=30, alpha=0.7, label="ratio-1")
    plt.hist(feats[:, 1], bins=30, alpha=0.7, label="ratio-2")
    plt.xlabel("Triangle feature ratio")
    plt.ylabel("Count")
    plt.legend()
    plt.title(f"A2: Feature distribution — {name}")
    plt.tight_layout()

    out = f"plots/A2_feature_hist_{name}.png"
    plt.savefig(out, dpi=200)
    plt.close()

    print(f"Saved {out}")


# -------------------------------------------------
# A3: Image vectors & matching
# -------------------------------------------------
image_data = run_A3_image_vectors(sensors)

# -------------------------------------------------
# A3: Centroid scatter plots
# -------------------------------------------------
for name in sensors:
    df = image_data[name]["df"]

    plt.figure(figsize=(5, 4))
    plt.scatter(df.x_centroid, df.y_centroid, s=6)
    plt.gca().invert_yaxis()
    plt.xlabel("x (pixels)")
    plt.ylabel("y (pixels)")
    plt.title(f"A3: Image centroids — {name}")
    plt.tight_layout()

    out = f"plots/A3_centroids_{name}.png"
    plt.savefig(out, dpi=200)
    plt.close()

    print(f"Saved {out}")
match_results = run_A3_matching(image_data, cat_features)
# -------------------------------------------------
# A3: Save matched star indices
# -------------------------------------------------
for name in sensors:
    df_match = match_results[name]["match_df"]
    out = f"results/A3_matches_{name}.csv"
    df_match.to_csv(out, index=False)
    print(f"Saved {out}")



# -------------------------------------------------
# A4: Attitude estimation
# -------------------------------------------------
attitude = run_A4_attitude(image_data, cat_features, match_results)
for name in sensors:
    R = attitude[name]["R"]
    print_rotation_diagnostics(name, R)

# -------------------------------------------------
# A4: Residual distribution plots
# -------------------------------------------------
for name, s in sensors.items():
    R = attitude[name]["R"]

    match_df = match_results[name]["match_df"]
    bright_idx = match_results[name]["bright_idx"]

    cam_vecs = image_data[name]["cam_vecs"][:, bright_idx]
    img_sel = cam_vecs[:, match_df.img_bright_idx.values]
    cat_sel = cat_features[name]["sky_vecs"][:, match_df.cat_bright_idx.values]

    residuals = np.rad2deg(
        np.arccos(
            np.clip(np.sum((R @ cat_sel) * img_sel, axis=0), -1, 1)
        )
    )

    plt.figure(figsize=(5, 4))
    plt.hist(residuals, bins=20)
    plt.xlabel("Angular residual (deg)")
    plt.ylabel("Count")
    plt.title(f"A4: Residuals — {name}")
    plt.tight_layout()

    out = f"plots/A4_residuals_{name}.png"
    plt.savefig(out, dpi=200)
    plt.close()

    print(f"Saved {out}")


# -------------------------------------------------
# A5: Refined pointing + results CSV
# -------------------------------------------------
rows = []

for name, s in sensors.items():
    R = attitude[name]["R"]

    # Camera boresight in sky frame
    boresight = R.T @ np.array([[0.0], [0.0], [1.0]])
    x, y, z = boresight.flatten()

    ra = np.rad2deg(np.arctan2(y, x)) % 360.0
    dec = np.rad2deg(np.arcsin(z))

    rows.append({
        "sensor": name,
        "RA_metadata_deg": s["RA0"],
        "DEC_metadata_deg": s["DEC0"],
        "RA_refined_deg": ra,
        "DEC_refined_deg": dec,
        "mean_residual_deg": attitude[name]["mean_residual"]
    })

    print(f"\n{name}")
    print(" Metadata RA, DEC :", s["RA0"], s["DEC0"])
    print(" Refined  RA, DEC :", ra, dec)
    print(" Mean residual (deg):", attitude[name]["mean_residual"])

# ---- Save CSV
df_out = pd.DataFrame(rows)
csv_path = "results/refined_pointing.csv"
df_out.to_csv(csv_path, index=False)

print(f"\nSaved {csv_path}")
# -------------------------------------------------
# A5: Save matched star data (centroid ↔ catalog)
# -------------------------------------------------

for name in sensors:
    df_img = image_data[name]["df"]
    gaia = cat_features[name]["gaia"]

    match_df = match_results[name]["match_df"]
    bright_idx = match_results[name]["bright_idx"]

    rows = []

    for _, row in match_df.iterrows():
        img_i = bright_idx[int(row["img_bright_idx"])]
        cat_i = int(row["cat_bright_idx"])

        rows.append({
            "x_centroid": df_img.loc[img_i, "x_centroid"],
            "y_centroid": df_img.loc[img_i, "y_centroid"],
            "brightness": df_img.loc[img_i, "brightness"],
            "ra": gaia.loc[cat_i, "ra"],
            "dec": gaia.loc[cat_i, "dec"],
            "magnitude": gaia.loc[cat_i, "phot_g_mean_mag"]
        })

    df_matched = pd.DataFrame(rows)

    out = f"results/A5_matched_stars_{name}.csv"
    df_matched.to_csv(out, index=False)

    print(f"A5 matched-star CSV saved → {out}")



# -------------------------------------------------
# A5 plot: Refined pointing per sensor
# -------------------------------------------------
plt.figure(figsize=(7.5, 5.5))

colors = {
    "Sensor-1": "tab:blue",
    "Sensor-2": "tab:orange",
    "Sensor-3": "tab:green"
}

for name, s in sensors.items():
    match_df = match_results[name]["match_df"]
    cat_df = cat_features[name]["gaia"].iloc[match_df.cat_bright_idx]

    row = df_out[df_out.sensor == name].iloc[0]
    c = colors.get(name, "gray")

    # --- Matched catalog stars ---
    plt.scatter(
        cat_df.ra,
        cat_df.dec,
        s=25,
        alpha=0.6,
        color=c,
        label=f"{name} matched stars"
    )

    # --- Metadata pointing ---
    plt.scatter(
        row.RA_metadata_deg,
        row.DEC_metadata_deg,
        marker="x",
        s=90,
        linewidths=2,
        color=c,
        label=f"{name} metadata"
    )

    # --- Refined pointing ---
    plt.scatter(
        row.RA_refined_deg,
        row.DEC_refined_deg,
        marker="o",
        s=130,
        edgecolor="k",
        color=c,
        label=f"{name} refined"
    )

plt.xlabel("RA (deg)")
plt.ylabel("DEC (deg)")
plt.gca().invert_xaxis()

# ---- Legend OUTSIDE plot ----
plt.legend(
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    borderaxespad=0,
    fontsize=9
)

plt.title("A5: Metadata vs Refined Pointing")
plt.tight_layout()
plt.savefig("plots/A5_refined_pointing.png", dpi=200, bbox_inches="tight")
plt.close()

print("Saved plots/A5_refined_pointing.png")

