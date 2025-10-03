"""
Created on  29-09-2025

@author: Isabel Slingerland
Github:ICSlingerland

This Debursting function is adapted from the SNAP software debursting Java code.
[https://github.com/senbox-org/microwave-toolbox/blob/master/sar-op-sar-processing/src/main/java/eu/esa/sar/sar/gpf/DeburstWSSOp.java]
The algorithm uses either peak-picking or intensity averaging to deburst a burst-mode SAR image.

The input should be Envisat ASAR WSS SLC-L1P data that has been read in using the envisat_wss_reader.py script.
"""

import numpy as np

def deburst_image(I1, Q1, zd_times_1, threshold=500, invalid_fraction_threshold=0.4, mode='peak'):
    """
    Deburst a burst-mode SAR image by averaging or peak picking.

    Parameters:
    - I1, Q1: 2D numpy arrays of I and Q lines (shape: [lines, range])
    - zd_times_1: list of datetime objects (one per azimuth line)
    - threshold: amplitude threshold for determining valid signal (default: 500)
    - invalid_fraction_threshold: maximum allowed fraction of invalid pixels in a line (default: 0.4)
    - mode: 'peak' for peak-picking or 'average' for intensity averaging

    Returns:
    - debursted_image: 2D numpy array [target_height, range]
    """
    # Convert zd_times_1 to seconds since start, so it can be used for computations
    zd_times_sec = np.array([(t - zd_times_1[0]).total_seconds() for t in zd_times_1])
    start_time = zd_times_sec[0]
    end_time = zd_times_sec[-1]
    target_height = len(zd_times_1) // 3 # Target height is one third of original height as we use 3 lines to make one debursted line
    interval = (end_time - start_time) / target_height # Time interval between lines in the debursted image

    range_length = I1.shape[1]
    debursted_image = np.zeros((target_height, range_length), dtype=np.float32) # Initialize debursted image

    for y in range(target_height):
        target_zd_time = start_time + y * interval #going through each zd time in the time vector
        diffs = np.abs(zd_times_sec - target_zd_time) # Finding the differences between the target time and all other times
        sorted_indices = np.argsort(diffs)[:3] # Indices of the 3 closest lines

        intensities = []
        valid_lines = []

        for line_idx in sorted_indices:
            I_line = I1[line_idx].astype(np.float32)
            Q_line = Q1[line_idx].astype(np.float32)
            #this is where SNAP checks if the line is valid lines with to low signal are ignored
            invalid_mask = (np.abs(I_line) < threshold) & (np.abs(Q_line) < threshold) 
            invalid_fraction = np.count_nonzero(invalid_mask) / len(I_line)

            if invalid_fraction > invalid_fraction_threshold:
                continue

            intensity = I_line**2 + Q_line**2 #if line is valid, calculate intensity
            intensities.append(intensity)
            valid_lines.append((I_line, Q_line))

        if not intensities:
            debursted_image[y] = 0 # If no valid lines, set to zero
            continue

        if mode == 'peak':
            #picking the line with the maximum intensity
            stacked_intensities = np.stack(intensities, axis=0)
            max_indices = np.argmax(stacked_intensities, axis=0) # Indices of max intensities across the valid lines
            picked = np.array([intensities[max_idx][i] for i, max_idx in enumerate(max_indices)])
            debursted_image[y] = picked
        elif mode == 'average':
            #averaging the intensities of the valid lines
            debursted_image[y] = np.mean(intensities, axis=0)
        else:
            raise ValueError("Invalid mode. Choose 'peak' or 'average'.")

    return debursted_image
