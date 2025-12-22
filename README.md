# star-tracker-digantara
Star matching and astrometry pipeline for Digantara star tracker assignment.  Maps image centroids (x, y) to celestial coordinates (RA, DEC) and estimates camera orientation.
This repository contains a modular Python implementation of a star tracker astrometry pipeline that performs star matching and attitude estimation using centroid data extracted from star tracker images and the GAIA DR3 catalog.

The pipeline follows the required assignment steps A1–A5, producing diagnostic plots and matched star tables suitable for spacecraft attitude determination applications.

**Repository Structure**
star-tracker-digantara/
│
├── run_pipeline.py          # Main entry point (runs A1–A5)
├── src/                     # Core pipeline implementation
│   ├── catalog.py           # Gaia catalog query (A1)
│   ├── features.py          # Rotation-invariant features (A2, A3)
│   ├── pipeline.py          # End-to-end pipeline logic
│   ├── attitude.py          # Wahba + RANSAC attitude estimation (A4)
│   └── utils.py             # Coordinate utilities
│
├── data/                    # User-provided centroid CSV files (not versioned)
│
├── plots/                   # Generated plots (A1–A5)
├── results/                 # Generated CSV outputs (A3, A5)
│
└── README.md                # This file


Note: The data/ directory is intentionally excluded from version control.
Users must place centroid CSV files manually.

**Input Data Requirements**

Each centroid CSV file must contain the following columns:

x_centroid — x pixel coordinate

y_centroid — y pixel coordinate

brightness — summed grayscale intensity within a local ROI

** Sensor Metadata**

Sensor specifications and crude pointing metadata (RA, DEC, FoV, focal length, pixel size, etc.) are defined in the pipeline configuration (e.g. within run_pipeline.py or a configuration file).

Each sensor entry specifies:

Crude RA, DEC

Field of View

Pixel size

Focal length

Path to centroid CSV file

** How to Run the Pipeline**
1️⃣ Clone the repository
git clone https://github.com/asrith-varma-astro/star-tracker-digantara.git
cd star-tracker-digantara

2️⃣ Place centroid CSV files

Create a data/ directory and place centroid files inside:

data/
 ├── star_centroids_1.csv
 ├── star_centroids_2.csv
 └── star_centroids_3.csv

3️⃣ Install dependencies
pip install numpy pandas matplotlib scikit-learn astroquery

4️⃣ Run the pipeline
python run_pipeline.py

**Outputs**
🔹 Plots (plots/)

The pipeline automatically generates diagnostic figures for each step:

A1: GAIA catalog stars within the sensor FoV

A2: Rotation-invariant feature distributions

A3: Image centroid distributions

A4: Angular residual diagnostics

A5: Metadata vs refined pointing comparison

🔹 CSV Results (results/)

A3: Initial image–catalog match tables

A5: Final matched star tables:

A5_matched_stars_Sensor-1.csv

A5_matched_stars_Sensor-2.csv

A5_matched_stars_Sensor-3.csv

Each A5 CSV contains:

Image centroid data: (x, y, brightness)

Corresponding catalog data: (RA, DEC, Gaia magnitude)

**Accuracy Metric**

Attitude accuracy is evaluated using the mean angular residual, defined as the average angular separation (in degrees) between transformed catalog star vectors and observed image star vectors after attitude estimation.

This metric reflects global geometric consistency and is independent of metadata bias.

**Method Summary (A1–A5)**
A1: Query GAIA DR3 catalog within sensor FoV

A2: Construct rotation-invariant triangle-based geometric features

A3: Convert image centroids to camera-frame vectors and perform feature matching

A4: Robust attitude estimation using RANSAC + Wahba’s problem (SVD)

A5: Compute refined pointing and save matched star data as CSV

Brightness is used only to bootstrap high-quality centroids; star identification relies on geometric invariants rather than photometric matching.

**Assumptions & Limitations**

Centroid extraction is assumed to be accurate and unbiased

Optical distortions are not explicitly modeled

Sensor noise characteristics are not explicitly incorporated

Random seeds are fixed for reproducibility

These assumptions are reasonable for a first-order astrometric solution.
