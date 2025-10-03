## Scalloping in ScanSAR

This repository contains code and analysis pipelines for working with **Envisat ASAR and RCM (RADARSAT Constellation Mission) Level-1 SLC data** acquired in **ScanSAR mode**.

ScanSAR provides wide-swath coverage but is often affected by **scalloping** — a radiometric modulation in the azimuth direction that degrades image quality.

The included Jupyter notebooks cover:

- **Scalloping analysis** and comparison of different correction methods

- **Noise analysis** in ScanSAR acquisitions (using RCM Noise files)

- **Azimuth antenna pattern estimation** for Sentinel-1

### Data Access

Envisat ASAR data can be downloaded from:
[Download Envisat ASAR data](https://esar-ds.eo.esa.int/oads/access/collection/)

RCM Data 

### Context

This work was carried out as part of an internship at ESA (European Space Agency), Earth Observation Department, focusing on scalloping effects in Sentinel-1 ScanSAR acquisitions.

### Contribution

Noise analysis on RCM and Antenna Pattern Estimation by Chiara Sforza (affliation or contact details)

Envisat WSS, AP, signal analysis, debursting by Isabel Slingerland (Github: ICSlingerland, email: I.C.Slingerland-1@student.tudelft.nl)

project Supervisor: Tobias Bollian 
