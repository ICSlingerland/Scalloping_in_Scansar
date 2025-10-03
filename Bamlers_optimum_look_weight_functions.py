"""
Optimum Look Weight Functions for Burst-mode and ScanSAR Processing

This module implements the multi-look weighting functions proposed by
Richard Bamler in his paper:

    Bamler, R. (1995).
    Optimum Look Weighting for Burst-Mode and ScanSAR Processing.
    IEEE Transactions on Geoscience and Remote Sensing, 33(3), 122–125.
    https://doi.org/10.1109/36.387594

The functions compute the optimum weights for 2-, 3-, or 4-look systems
such that the resulting multilooked SAR image has:
    - Constant signal-to-noise ratio (SNR) across azimuth
    - Maximum equivalent number of looks (radiometric resolution)

Author: Isabel Slingerland
Date: 2025
"""

import numpy as np

def optimum_look_weight_functions(A1,A2,A3, S, L):
    """
    Compute the optimum look weight functions for L=2, 3, or 4 looks.
    Parameters:
    - A1, A2, A3: Azimuth Antena Patern functions for look 1,2,3 (numpy arrays or scalars)
    - S: Desired constant signal level after multilooking (numpy array or scalar)
    - L: Number of looks (2, 3, or 4)
    Returns:
    - Weights W1, W2, W3, (W4) as a numpy array
    """
    if L == 2:
        W1 = (S - A2) / (A1 - A2)
        W2 = (S - A1) / (A2 - A1)
        return np.array([W1, W2])
    elif L == 3:
        W1 = ((A2 - A1) * (A2 - S) * (A3 ** 2) + (A3 - A1) * (A3 - S) * (A2 ** 2)) / (
            ((A1 - A2) ** 2) * (A3 ** 2) + ((A2 - A3) ** 2) * (A1 ** 2) + ((A3 - A1) ** 2) * (A2 ** 2)
        )
        W2 = ((A3 - A2) * (A3 - S) * (A1 ** 2) + (A1 - A2) * (A1 - S) * (A3 ** 2)) / (
            ((A2 - A3) ** 2) * (A1 ** 2) + ((A3 - A1) ** 2) * (A2 ** 2) + ((A1 - A2) ** 2) * (A3 ** 2)
        )
        W3 = ((A1 - A3) * (A1 - S) * (A2 ** 2) + (A2 - A3) * (A2 - S) * (A1 ** 2)) / (
            ((A3 - A1) ** 2) * (A2 ** 2) + ((A1 - A2) ** 2) * (A3 ** 2) + ((A2 - A3) ** 2) * (A1 ** 2)
        )
        return np.array([W1, W2, W3])
    elif L == 4:
        W1 = (
            (A2 - A1) * (A2 - S) * A3 ** 2 * A4 ** 2 +
            (A3 - A1) * (A3 - S) * A2 ** 2 * A4 ** 2 +
            (A4 - A1) * (A4 - S) * A2 ** 2 * A3 ** 2
        ) / (
            (A1 - A2) ** 2 * A3 ** 2 * A4 ** 2 +
            (A1 - A3) ** 2 * A2 ** 2 * A4 ** 2 +
            (A1 - A4) ** 2 * A2 ** 2 * A3 ** 2 +
            (A2 - A3) ** 2 * A1 ** 2 * A4 ** 2 +
            (A2 - A4) ** 2 * A1 ** 2 * A3 ** 2 +
            (A3 - A4) ** 2 * A1 ** 2 * A2 ** 2
        )
        W2 = (
            (A3 - A2) * (A3 - S) * A4 ** 2 * A1 ** 2 +
            (A4 - A2) * (A4 - S) * A3 ** 2 * A1 ** 2 +
            (A1 - A2) * (A1 - S) * A3 ** 2 * A4 ** 2
        ) / (
            (A2 - A3) ** 2 * A4 ** 2 * A1 ** 2 +
            (A2 - A4) ** 2 * A3 ** 2 * A1 ** 2 +
            (A2 - A1) ** 2 * A3 ** 2 * A4 ** 2 +
            (A3 - A4) ** 2 * A2 ** 2 * A1 ** 2 +
            (A3 - A1) ** 2 * A2 ** 2 * A4 ** 2 +
            (A4 - A1) ** 2 * A2 ** 2 * A3 ** 2
        )
        W3 = (
            (A4 - A3) * (A4 - S) * A1 ** 2 * A2 ** 2 +
            (A1 - A3) * (A1 - S) * A4 ** 2 * A2 ** 2 +
            (A2 - A3) * (A2 - S) * A4 ** 2 * A1 ** 2
        ) / (
            (A3 - A4) ** 2 * A1 ** 2 * A2 ** 2 +
            (A3 - A1) ** 2 * A4 ** 2 * A2 ** 2 +
            (A3 - A2) ** 2 * A4 ** 2 * A1 ** 2 +
            (A4 - A1) ** 2 * A3 ** 2 * A2 ** 2 +
            (A4 - A2) ** 2 * A3 ** 2 * A1 ** 2 +
            (A1 - A2) ** 2 * A3 ** 2 * A4 ** 2
        )
        W4 = (
            (A1 - A4) * (A1 - S) * A2 ** 2 * A3 ** 2 +
            (A2 - A4) * (A2 - S) * A1 ** 2 * A3 ** 2 +
            (A3 - A4) * (A3 - S) * A1 ** 2 * A2 ** 2
        ) / (
            (A4 - A1) ** 2 * A2 ** 2 * A3 ** 2 +
            (A4 - A2) ** 2 * A1 ** 2 * A3 ** 2 +
            (A4 - A3) ** 2 * A1 ** 2 * A2 ** 2 +
            (A1 - A2) ** 2 * A4 ** 2 * A3 ** 2 +
            (A1 - A3) ** 2 * A4 ** 2 * A2 ** 2 +
            (A2 - A3) ** 2 * A4 ** 2 * A1 ** 2
        )
        return np.array([W1, W2, W3, W4])
    else:
        raise ValueError("L must be 2, 3, or 4 for this function.")