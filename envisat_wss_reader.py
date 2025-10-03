
"""
Created on  29-09-2025

@author: Isabel Slingerland
Github:ICSlingerland

Envisat ASAR WSS product reader

This script reads Envisat ASAR data files and extracts:
- the Main Product Header (MPH) and Specific Product Header (SPH) 
- the I/Q data from the MDS blocks for the 5 subswaths
- the timestamps for each line in the subswaths (Zero Doppler Time)
- the Doppler Centroid Grid data from the corresponding ADS block


The script is designed to work with the Envisat ASAR Level 1 SLC WSS (.n1 envelope).

The file structure is as follows:
1. Main Product Header (MPH) - 1247 bytes
2. Specific Product Header (SPH) - size found in MPH
3. Data Set Descriptors (DSD) 
4. Data Set (DS) - Measurement Data Set (MDS), Geolocation Grid, Doppler Centroid Grid
"""

import re
import struct
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

class EnvisatWSSReader:
    """
    Extracts I/Q data, timestamps, and metadata from WSS products.
    """
    
    def __init__(self, filepath):
        """Initialize reader and parse the WSS product."""
        self.filepath = filepath
        self.mph_block = self._read_mph_block()
        self.sph_block = self._read_sph_block()
        self.mph = self._parse_mph()
        self.sph = self._parse_sph()
        self.mds_offsets, self.ads_offsets = self._find_offsets()
        self.swaths_data = self._read_all_subswaths()

    def _read_mph_block(self):
        """Read Main Product Header block."""
        with open(self.filepath, "rb") as file:
            return file.read(1247).decode("utf-8", errors="ignore")

    def _read_sph_block(self):
        """Read Specific Product Header block."""
        match = re.search(r'SPH_SIZE=\+?(\d+)', self.mph_block)
        if not match:
            raise ValueError("SPH_SIZE not found in MPH!")
        self.sph_size = int(match.group(1))
        with open(self.filepath, "rb") as file:
            file.seek(1247)
            return file.read(self.sph_size).decode("utf-8", errors="ignore")

    def _parse_mph(self):
        """Parse MPH key-value pairs."""
        mph = {}
        for line in self.mph_block.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                mph[k.strip()] = v.strip().strip('"')
        return mph

    def _parse_sph(self):
        """Parse SPH key-value pairs."""
        sph = {}
        for line in self.sph_block.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                sph[k.strip()] = v.strip().strip('"')
        return sph

    def _find_offsets(self):
        """Find byte offsets for MDS and ADS data."""
        mds_offsets, ads_offsets = [], []
        ads_dsr_size = None
        lines = self.sph_block.splitlines()
        
        for idx, line in enumerate(lines):
            # Find MDS offsets (measurement data sets)
            if re.search(r'DS_NAME="MDS[1-5]\s*"', line):
                for look_ahead in lines[idx:idx+6]:
                    if 'DS_OFFSET=' in look_ahead:
                        offset = int(re.search(r'\+?(\d+)', look_ahead).group(1))
                        mds_offsets.append(offset)
                        break
            
            # Find ADS offsets (annotation data sets)
            if 'DS_NAME="MAIN PROCESSING PARAMS ADS' in line:
                found_offset = None
                for look_ahead in lines[idx:idx+10]:
                    if 'DS_OFFSET=' in look_ahead:
                        found_offset = int(re.search(r'\+?(\d+)', look_ahead).group(1))
                    if 'DSR_SIZE=' in look_ahead:
                        ads_dsr_size = int(re.search(r'\+?(\d+)', look_ahead).group(1))
                if found_offset is not None:
                    ads_offsets.append(found_offset)
        
        # Calculate all ADS offsets using DSR size
        if len(ads_offsets) == 1 and ads_dsr_size is not None:
            ads_offsets = [ads_offsets[0] + i * ads_dsr_size for i in range(5)]
        
        return mds_offsets[:5], ads_offsets[:5]

    def _mjd_to_datetime(self, mjd_bytes):
        """Convert Modified Julian Date bytes to datetime object."""
        days = struct.unpack(">i", mjd_bytes[:4])[0]
        seconds = struct.unpack(">I", mjd_bytes[4:8])[0]
        microseconds = struct.unpack(">I", mjd_bytes[8:])[0]
        return datetime(2000, 1, 1) + timedelta(days=days, seconds=seconds, microseconds=microseconds)

    def _read_ads(self, offset):
        """Read Annotation Data Set to get dimensions and timing."""
        with open(self.filepath, "rb") as f:
            f.seek(offset)
            mjd = f.read(12)
            f.seek(44, 1)  # Skip to dimensions
            num_lines, num_samples = struct.unpack(">ii", f.read(8))
        return self._mjd_to_datetime(mjd), num_lines, num_samples

    def _read_mds(self, offset, num_lines, num_samples, header_size=17):
        """Read Measurement Data Set (I/Q data and timestamps)."""
        I = np.zeros((num_lines, num_samples), dtype=np.int16)
        Q = np.zeros((num_lines, num_samples), dtype=np.int16)
        timestamps = []
        line_size = header_size + 4 * num_samples
        
        with open(self.filepath, "rb") as f:
            for i in range(num_lines):
                f.seek(offset + i * line_size)
                data = f.read(line_size)
                
                # Extract timestamp
                mjd = data[:12]
                timestamps.append(self._mjd_to_datetime(mjd))
                
                # Extract I/Q data
                iq = np.frombuffer(data[header_size:], dtype=">i2")
                I[i] = iq[0::2]  # In-phase
                Q[i] = iq[1::2]  # Quadrature
                
        return I, Q, timestamps

    def _read_all_subswaths(self):
        """Read all subswaths and organize data."""
        swaths = {}
        for i, (mds_offset, ads_offset) in enumerate(zip(self.mds_offsets, self.ads_offsets)):
            zd_time, num_lines, num_samples = self._read_ads(ads_offset)
            I, Q, timestamps = self._read_mds(mds_offset, num_lines, num_samples)
            
            swaths[f"swath_{i+1}"] = {
                "I": I,
                "Q": Q,
                "timestamps": timestamps,
                "zero_doppler_time": zd_time,
                "num_lines": num_lines,
                "num_samples": num_samples
            }
        return swaths

    def get_headers(self):
        """Get parsed headers."""
        return {"MPH": self.mph, "SPH": self.sph}
    
    def get_product_info(self):
        """Extract key product information in a readable format."""
        info = {
            "filename": self.mph.get("PRODUCT", "Unknown"),
            "acquisition_start": self.mph.get("SENSING_START", "Unknown"),
            "acquisition_stop": self.mph.get("SENSING_STOP", "Unknown"),
            "orbit_number": self.mph.get("ABS_ORBIT", "Unknown"),
            "track_number": self.mph.get("REL_ORBIT", "Unknown"),
            "orbit_direction": self.mph.get("PASS", "Unknown"),
            "polarization": self.sph.get("TX_RX_POLAR", "Unknown"),
            "processor_version": self.mph.get("SOFTWARE_VER", "Unknown"),
            "product_type": self.mph.get("PROC_STAGE", "Unknown"),
            "swath_id": self.sph.get("SWATH", "Unknown")
        }
        return info
    
    def get_swaths_summary(self):
        """Get summary of all subswaths."""
        summary = []
        for swath_name, data in self.swaths_data.items():
            swath_info = {
                "swath": swath_name,
                "shape": data["I"].shape,
                "lines": data["num_lines"],
                "samples": data["num_samples"],
                "dtype": data["I"].dtype,
                "start_time": data["timestamps"][0] if data["timestamps"] else None,
                "end_time": data["timestamps"][-1] if data["timestamps"] else None,
                "zero_doppler_time": data["zero_doppler_time"]
            }
            summary.append(swath_info)
        return summary
    
    def to_xarray(self):
        """Convert to xarray Dataset for easier analysis."""
        data = {}
        for key, val in self.swaths_data.items():
            data[f"{key}_I"] = (("azimuth", "range"), val["I"])
            data[f"{key}_Q"] = (("azimuth", "range"), val["Q"])
            data[f"{key}_time"] = (("azimuth",), val["timestamps"])
        return xr.Dataset(data)
    
    def read_doppler_centroid_grid(self):
        """Read Doppler Centroid Grid ADS data."""
        # Find offset and DSR size
        dop_offset, dsr_size, num_dsr = None, None, None
        lines = self.sph_block.splitlines()
        for idx, line in enumerate(lines):
            if 'DS_NAME="DOP CENTROID GRID ADS' in line:
                for look_ahead in lines[idx:idx+10]:
                    if 'DS_OFFSET=' in look_ahead:
                        dop_offset = int(re.search(r'\+?(\d+)', look_ahead).group(1))
                    if 'DSR_SIZE=' in look_ahead:
                        dsr_size = int(re.search(r'\+?(\d+)', look_ahead).group(1))
                    if 'NUM_DSR=' in look_ahead:
                        num_dsr = int(re.search(r'\+?(\d+)', look_ahead).group(1))
                break

        if None in [dop_offset, dsr_size, num_dsr]:
            raise ValueError("Could not locate Doppler Centroid Grid metadata.")

        grid_entries = []
        with open(self.filepath, "rb") as f:
            for i in range(num_dsr):
                f.seek(dop_offset + i * dsr_size)
                raw = f.read(dsr_size)

                first_time = self._mjd_to_datetime(raw[0:12])
                attach_flag = raw[12]
                slant_range_times = np.frombuffer(raw[13:13+400], dtype=">f4")
                doppler_centroids = np.frombuffer(raw[413:813], dtype=">f4")
                last_time = self._mjd_to_datetime(raw[813:825])
                spare = raw[825:825+388]  # Unused spare bytes

                grid_entries.append({
                    "first_zero_doppler_time": first_time,
                    "attach_flag": attach_flag,
                    "slant_range_times": slant_range_times,
                    "doppler_centroids": doppler_centroids,
                    "last_zero_doppler_time": last_time
                })

        return grid_entries

print("EnvisatWSSReader class loaded successfully!")