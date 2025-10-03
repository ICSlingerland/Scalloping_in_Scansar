# Scalloping_in_Scansar

Code and notebooks for analyzing scalloping in ScanSAR L1 SLC data (Envisat ASAR, RCM). Includes scalloping correction methods, signal and noise analysis, and Sentinel-1 azimuth antenna pattern estimation.

## Overview

This repository provides tools and analysis notebooks for studying and correcting scalloping effects in ScanSAR L1 Single Look Complex (SLC) data from various satellite missions including Envisat ASAR, RADARSAT Constellation Mission (RCM), and Sentinel-1.

## Data Download

To work with the analysis notebooks, you will need to download ScanSAR data from the following sources:

### Sentinel-1 Data
- **Copernicus Open Access Hub**: https://scihub.copernicus.eu/
- **Alaska Satellite Facility (ASF)**: https://search.asf.alaska.edu/
- **Copernicus Data Space**: https://dataspace.copernicus.eu/

### RADARSAT Constellation Mission (RCM)
- **EODMS (Earth Observation Data Management System)**: https://www.eodms-sgdot.nrcan-rncan.gc.ca/

### Envisat ASAR
- **ESA Online Catalogue**: https://earth.esa.int/eogateway/catalog/envisat-asar-products

## Setup and Installation

### Prerequisites
- Python 3.8 or higher
- conda or miniconda

### Environment Setup

1. Clone this repository:
```bash
git clone https://github.com/ICSlingerland/Scalloping_in_Scansar.git
cd Scalloping_in_Scansar
```

2. Create the conda environment from the `environment.yml` file:
```bash
conda env create -f environment.yml
```

3. Activate the environment:
```bash
conda activate scalloping-analysis
```

## Usage

### Running Jupyter Notebooks

After activating the environment, start Jupyter:
```bash
jupyter notebook
```

or for JupyterLab:
```bash
jupyter lab
```

### Python Scripts

Python scripts can be executed directly after activating the environment:
```bash
python <script_name>.py
```

## Repository Structure

```
.
├── README.md           # This file
├── environment.yml     # Conda environment specification
├── .gitignore         # Git ignore rules
├── notebooks/         # Jupyter notebooks for analysis (to be added)
└── src/              # Python source code (to be added)
```

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

This project is open source and available for research and educational purposes.
