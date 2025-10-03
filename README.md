## Scalloping in ScanSAR

This repository contains code and analysis pipelines for working with **Envisat ASAR and RCM (RADARSAT Constellation Mission) Level-1 SLC data** acquired in **ScanSAR mode**.

ScanSAR provides wide-swath coverage but is often affected by **scalloping** — a radiometric modulation in the azimuth direction that degrades image quality.

The included Jupyter notebooks cover:

- **Scalloping analysis** and comparison of different correction methods

- **Noise analysis** in ScanSAR acquisitions (using RCM Noise files)

- **Azimuth antenna pattern estimation** for Sentinel-1

### Environment Setup

To set up a local environment with all required dependencies, use the provided `environment.yml` file:

```bash
# Create the environment
conda env create -f environment.yml

# Activate the environment
conda activate scalloping_scansar
```

Alternatively, if you use mamba (faster):
```bash
mamba env create -f environment.yml
mamba activate scalloping_scansar
```

### Data Access

Envisat ASAR data can be downloaded from:
[Download Envisat ASAR data](https://esar-ds.eo.esa.int/oads/access/collection/)
 

### Context

This work was carried out as part of an internship at ESA (European Space Agency), Earth Observation Department, focusing on scalloping effects in Sentinel-1 ScanSAR acquisitions.
