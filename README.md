# Physics-Informed Gravity Neural Network(PIGNN): An Inversion Approach for Mapping the Martian Crustal Structure

[![Python](https://img.shields.io/badge/Language-Python-blue?logo=python&logoColor=white)](https://www.python.org/) [![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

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
│   ├── mars_moho_pgnn_full.csv       # Supplied inversion results
│   └── training_history.csv        # Supplied training history
├── Authors.txt                     # Authors and affiliations
├── requirements.txt                # Python dependencies
└── README.md                       # Documentation
```

## 📊 Input Data

The input files are included in the repository root. `marsGrav.csv` contains latitude and longitude (degrees), preprocessed gravity (mGal) and topography (km). `s1222a_gcp_points.csv` contains ordered path coordinates in degrees. The model uses a reference radius of 3,396 km and observation altitude of 50 km. Full gravity preprocessing provenance and data redistribution conditions remain to be documented.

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

The supplied global results are available in [`results/mars_moho_pgnn.csv`](PIGNN%20Mars%20Crustal%20Structure/results/mars_moho_pgnn.csv). The file contains 116,644 grid cells with crustal thickness, Moho datum depth, density anomalies, predicted gravity components and residuals. Crustal thickness is measured from the local surface; Moho datum depth is thickness minus topography.

The supplied [training history](PIGNN%20Mars%20Crustal%20Structure/results/training_history.csv) is also included. Exact run provenance has not been established with saved configurations and trained weights. A single ensemble member does not quantify uncertainty. Seismic constraint satisfaction is not independent validation. Manuscript gravity statistics may refer to separately filtered fields.

## 👥 Authors

Brave Manda, Jianguo Yan, Hakim Saibi, Weijia Sun and Chikondi Chisenga.

See [Authors.txt](Authors.txt) for affiliations and correspondence details.

## 📚 Citation

If you use this software or its results, please cite the associated manuscript and archival software record when available. Publication details and DOI will be added once assigned.

## 📄 License

The source code in this repository is licensed under the MIT License. See the [LICENSE](LICENSE) file for details. Third-party datasets are subject to their respective licensing and redistribution conditions.

## ⚠️ Important Notes for Users

1. **First-time Setup:** After cloning the repository, ensure that you place the input data files in the correct directory structure shown above. Run the commands from the repository root unless otherwise specified.

2. **Hardware Requirements:**
   - Recommended: at least 16 GB RAM.
   - An NVIDIA GPU with 4 GB or more of VRAM is recommended for faster training. CPU execution may be possible but can be substantially slower.

3. **Troubleshooting:** If you encounter any issues, please check:
   - All dependencies are installed correctly using `pip install -r requirements.txt`.
   - The data files are placed in the correct directory structure and retain the expected filenames.
   - You have sufficient disk space for saving model checkpoints, logs and inversion results.
