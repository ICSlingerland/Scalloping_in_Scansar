"""
Created on 30-09-2025

@author: Isabel Slingerland
Github: ICSlingerland

Envisat ASAR APP/AP product reader

This script reads Envisat ASAR APP/AP data files and extracts:
- The Main Product Header (MPH) and Specific Product Header (SPH)
- I/Q data for HH and HV polarizations (from MDS1 and MDS2)
- Corresponding Zero Doppler Timestamps

Designed for APP or APS products (alternating polarization)
"""

import re
import struct
import numpy as np
from datetime import datetime, timedelta


class EnvisatAppReader:
    """
    Reader class for Envisat ASAR APP/AP (Alternating Polarization) products.
    Extracts I/Q data for HH and HV, along with zero-Doppler timestamps.
    """

    def __init__(self, filepath):
        self.filepath = filepath

    def _mjd_to_datetime(self, mjd_bytes):
        #gets datetime from 12 bytes MJD format

        days = struct.unpack(">i", mjd_bytes[:4])[0]
        seconds = struct.unpack(">I", mjd_bytes[4:8])[0]
        microseconds = struct.unpack(">I", mjd_bytes[8:])[0]
        return datetime(2000, 1, 1) + timedelta(days=days, seconds=seconds, microseconds=microseconds)

    def _read_app_metadata(self):
        # Read MPH and SPH blocks
        with open(self.filepath, "rb") as f:
            mph = f.read(1247).decode("utf-8", errors="ignore")
        sph_size = int(re.search(r'SPH_SIZE=\+?(\d+)', mph).group(1))
        with open(self.filepath, "rb") as f:
            f.seek(1247)
            sph = f.read(sph_size).decode("utf-8", errors="ignore")
        return sph

    def _parse_offsets_and_dims(self, sph):
        import re
        lines = sph.splitlines()
        samples_per_line = None
        num_lines = None
        offset_mds1 = None
        offset_mds2 = None
        in_block = None
        for line in lines:
            if "LINE_LENGTH=" in line and samples_per_line is None:
                samples_per_line = int(re.search(r'LINE_LENGTH=\+?(\d+)', line).group(1))

        for idx, line in enumerate(lines):
            if re.match(r'DS_NAME="MDS1\s{24}"', line):
                in_block = "MDS1"
                continue
            elif re.match(r'DS_NAME="MDS2\s{24}"', line):
                in_block = "MDS2"
                continue
            elif 'DS_NAME=' in line:
                in_block = None
            if in_block:
                if 'DS_OFFSET=' in line:
                    offset = int(re.search(r'\+?(\d+)', line).group(0))
                    if in_block == "MDS1":
                        offset_mds1 = offset
                    elif in_block == "MDS2":
                        offset_mds2 = offset
                if 'NUM_DSR=' in line:
                    num_lines = int(re.search(r'\+?(\d+)', line).group(0))
        return num_lines, samples_per_line, offset_mds1, offset_mds2

    def read_dual_pol_iq(self, line_header_bytes=17):
        import numpy as np
        sph = self._read_app_metadata()
        num_lines, samples_per_line, offset_mds1, offset_mds2 = self._parse_offsets_and_dims(sph)
        I_HH = np.zeros((num_lines, samples_per_line), dtype=np.int16)
        Q_HH = np.zeros((num_lines, samples_per_line), dtype=np.int16)
        I_HV = np.zeros((num_lines, samples_per_line), dtype=np.int16)
        Q_HV = np.zeros((num_lines, samples_per_line), dtype=np.int16)
        timestamps = []

        full_line_size = line_header_bytes + samples_per_line * 4  # I/Q, 2 bytes each

        with open(self.filepath, "rb") as f:
            for i in range(num_lines):
                # MDS1 = HV
                f.seek(offset_mds1 + i * full_line_size)
                data_1 = f.read(full_line_size)
                timestamps.append(self._mjd_to_datetime(data_1[:12]))
                iq_1 = np.frombuffer(data_1[line_header_bytes:], dtype=">i2")
                I_HV[i, :] = iq_1[0::2]
                Q_HV[i, :] = iq_1[1::2]

                # MDS2 = HH
                f.seek(offset_mds2 + i * full_line_size)
                data_2 = f.read(full_line_size)
                iq_2 = np.frombuffer(data_2[line_header_bytes:], dtype=">i2")
                I_HH[i, :] = iq_2[0::2]
                Q_HH[i, :] = iq_2[1::2]

        return I_HH, Q_HH, I_HV, Q_HV, timestamps

# class EnvisatAPPReader:
#     def __init__(self, filepath):
#         self.filepath = filepath
#         self.mph_block = self._read_mph_block()
#         self.sph_block = self._read_sph_block()
#         self.mph = self._parse_mph()
#         self.sph = self._parse_sph()
#         self.num_lines, self.samples_per_line, self.offset_HH, self.offset_HV = self._parse_app_offsets()

#     def _read_mph_block(self):
#         with open(self.filepath, "rb") as f:
#             return f.read(1247).decode("utf-8", errors="ignore")

#     def _read_sph_block(self):
#         match = re.search(r'SPH_SIZE=\+?(\d+)', self.mph_block)
#         if not match:
#             raise ValueError("SPH_SIZE not found in MPH!")
#         self.sph_size = int(match.group(1))
#         with open(self.filepath, "rb") as f:
#             f.seek(1247)
#             return f.read(self.sph_size).decode("utf-8", errors="ignore")

#     def _parse_mph(self):
#         mph = {}
#         for line in self.mph_block.splitlines():
#             if "=" in line:
#                 k, v = line.split("=", 1)
#                 mph[k.strip()] = v.strip().strip('"')
#         return mph

#     def _parse_sph(self):
#         sph = {}
#         for line in self.sph_block.splitlines():
#             if "=" in line:
#                 k, v = line.split("=", 1)
#                 sph[k.strip()] = v.strip().strip('"')
#         return sph

#     def _parse_app_offsets(self):
#         lines = self.sph_block.splitlines()
#         samples_per_line = None
#         num_lines = None
#         offset_mds1 = None
#         offset_mds2 = None

#         for line in lines:
#             if "LINE_LENGTH=" in line and samples_per_line is None:
#                 match = re.search(r'LINE_LENGTH=\+?(\d+)', line)
#                 if match:
#                     samples_per_line = int(match.group(1))

#         in_block = None
#         for idx, line in enumerate(lines):
#             if re.match(r'DS_NAME="MDS1\s{24}"', line):
#                 in_block = "MDS1"
#                 continue
#             elif re.match(r'DS_NAME="MDS2\s{24}"', line):
#                 in_block = "MDS2"
#                 continue
#             elif 'DS_NAME=' in line:
#                 in_block = None

#             if in_block:
#                 if 'DS_OFFSET=' in line:
#                     offset = int(re.search(r'\+?(\d+)', line).group(0))
#                     if in_block == "MDS1":
#                         offset_mds1 = offset
#                     elif in_block == "MDS2":
#                         offset_mds2 = offset
#                 if 'NUM_DSR=' in line:
#                     num_lines = int(re.search(r'\+?(\d+)', line).group(0))

#         if None in (samples_per_line, num_lines, offset_mds1, offset_mds2):
#             raise ValueError("Failed to extract APP offsets and image size")

#         return num_lines, samples_per_line, offset_mds2, offset_mds1  # HH = MDS2, HV = MDS1

#     def _mjd_to_datetime(self, mjd_bytes):
#         days = struct.unpack(">i", mjd_bytes[:4])[0]
#         seconds = struct.unpack(">I", mjd_bytes[4:8])[0]
#         micros = struct.unpack(">I", mjd_bytes[8:12])[0]
#         return datetime(2000, 1, 1) + timedelta(days=days, seconds=seconds, microseconds=micros)

#     def read_dual_pol_iq(self):
#         HH_I = np.zeros((self.num_lines, self.samples_per_line), dtype=np.int16)
#         HH_Q = np.zeros((self.num_lines, self.samples_per_line), dtype=np.int16)
#         HV_I = np.zeros((self.num_lines, self.samples_per_line), dtype=np.int16)
#         HV_Q = np.zeros((self.num_lines, self.samples_per_line), dtype=np.int16)
#         timestamps = []

#         header_size = 17
#         line_size = header_size + 4 * self.samples_per_line

#         with open(self.filepath, "rb") as f:
#             for i in range(self.num_lines):
#                 # Read HV from MDS1
#                 f.seek(self.offset_HV + i * line_size)
#                 raw = f.read(line_size)
#                 timestamps.append(self._mjd_to_datetime(raw[:12]))
#                 iq = np.frombuffer(raw[header_size:], dtype=">i2")
#                 HV_I[i] = iq[0::2]
#                 HV_Q[i] = iq[1::2]

#                 # Read HH from MDS