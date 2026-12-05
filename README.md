# Physics-Informed Gravity Neural Network (PIGNN) for Global Martian Crustal Thickness Estimation

![Python](https://img.shields.io/badge/Language-Python-blue) ![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange)

This repository contains the Python source code, input datasets and supplied inversion results for a Physics-Informed Gravity Neural Network (PIGNN) developed to investigate the global crustal structure of Mars. The associated manuscript has been submitted to *Journal of Geophysical Research: Planets*.

## 📖 Description

The framework combines residual neural networks with a differentiable, approximate spherical-harmonic gravity forward operator to estimate crustal thickness and effective lateral crustal density anomalies from Bouguer gravity, surface topography and seismic constraints.

**Key features**

- Spherical coordinate Fourier features and residual multilayer perceptrons.
- Fourth-order finite-amplitude Moho gravity modelling.
- Progressive spectral fitting at degrees 40, 60 and 90.
- Wavelength-dependent weighting of Moho and density contributions.
- InSight and S1222a great-circle-path crustal thickness constraints.
- Robust gravity loss and spatial regularization.

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Bmanda/PIGNN-Mars-Crustal-Structure.git
cd PIGNN-Mars-Crustal-Structure
```

### 2. Create a Python environment

```bash
python -m venv pignn_env
```

Windows Command Prompt:

```bat
pignn_env\Scripts\activate
```

Linux/macOS:

```bash
source pignn_env/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

Dependencies are currently unpinned. Use the original working environment where available. A compatible GPU is recommended for full-grid training; minimum hardware requirements have not been benchmarked.

## 📁 Repository Structure

```text
PIGNN-Mars-Crustal-Structure/
├── config.py                       # Model configuration
├── config_final_all_data.json       # Final global inversion settings
├── config_spatial_validation.json   # Spatial validation settings
├── data_utils.py                   # Grid loading and preprocessing
├── network.py                      # Neural network architecture
├── physics.py                      # Gravity forward model and loss terms
├── train.py                        # Training and output export
├── marsGrav.csv                     # Gravity and topography inputs
├── s1222a_gcp_points.csv             # Seismic path coordinates
├── results/
│   ├── mars_moho_pgnn.csv       # Supplied inversion results
│   └── training_history.csv        # Supplied training history
├── Authors.txt                     # Authors and affiliations
├── requirements.txt                # Python dependencies
└── README.md                       # Documentation
```

## 📊 Input Data

The input files are included in the repository root. `marsGrav.csv` contains latitude and longitude (degrees), preprocessed gravity (mGal) and topography (km). `s1222a_gcp_points.csv` contains ordered path coordinates in degrees. The model uses a reference radius of 3,396 km and an observation altitude of 50 km.

## ⚙️ Running the PIGNN Model

Run commands from the repository root.

### Spatial-block validation

```bash
python train.py --config config_spatial_validation.json
```

Outputs are written to `results_validation/`. Longitude blocks are masked in the fitting loss, but global preprocessing uses the full observation grid; this is not a fully independent leakage-free test.

### Final global inversion

```bash
python train.py --config config_final_all_data.json
```

Outputs are written to `results_data/`.

| Parameter | Value |
| --- | --- |
| Reference crustal density | 2,900 kg/m³ |
| Reference mantle density | 3,382 kg/m³ |
| Moho density contrast | 482 kg/m³ |
| Lateral density bounds | ±200 kg/m³ |
| InSight thickness constraint | 39 ± 8 km |
| S1222a path-mean interval | 44–58 km |
| Maximum harmonic degree | 90 |
| Training epochs | 5,000 |
| Random seed | 42 |

## 🌐 Inversion Results

The supplied global results are available in [`results/mars_moho_pgnn_full.csv`](results/mars_moho_pgnn_full.csv). The file contains 116,644 grid cells with crustal thickness, Moho datum depth, density anomalies, predicted gravity components and residuals. Crustal thickness is measured from the local surface; Moho datum depth is thickness minus topography.

The supplied training history is also included. A single ensemble member does not quantify uncertainty. Seismic constraint satisfaction is not independent validation.

## 👥 Authors

Brave Manda, Jianguo Yan, Hakim Saibi, Weijia Sun and Chikondi Chisenga.

See [Authors.txt](Authors.txt) for affiliations and correspondence details.

## 📚 Citation

If you use this software or its results, please cite the associated manuscript and archival software record when available. Publication details and the Zenodo DOI will be added once assigned.

## 📄 License

Code licensing and input-data redistribution permissions are pending confirmation. No open-source license is granted by this README.

## Important Notes

The supplied main inversion source and datasets are preserved unchanged. The incompatible legacy validation script is excluded. No new inversion was performed during archive preparation; runtime compatibility and full computational reproducibility have not been independently established.
