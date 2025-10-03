import numpy as np



def check_burst_length(ZD_times):
    times_in_seconds = [(t - ZD_times[0]).total_seconds() for t in ZD_times]
    time_diff = np.diff(times_in_seconds)

    # Identify drops (where the difference is significantly larger than the average)
    threshold = 0.3
    drop_indices = np.where(np.abs(time_diff) > threshold)[0]

    # Count the number of drops
    num_drops = len(drop_indices)

    # Calculate the number of lines between drops
    lines_between_drops = np.diff(drop_indices)

    # Print results
    print(f"Number of drops: {num_drops}")
    # print(f"Lines between drops: {lines_between_drops}")

    # Optional: Check if the number of lines between drops is constant
    if len(set(lines_between_drops)) == 1:
        print(f"The number of lines between drops is constant: {lines_between_drops[0]} lines.")
    else:
        print(f"The number of lines between drops varies: {lines_between_drops}")

    return lines_between_drops

def get_single_looked_image(intensity, zd_timestamps, burst_length):
    image_1, image_2, image_3 = [], [], []
    zd_image_1, zd_image_2, zd_image_3 = [], [], []


    #create image starting with the first burst and then  the 4th burst, so there is a gap of 3 bursts. I want to from each burst remove the first and last line, so I have 48 lines per burst.
    for i in range(0, intensity[:,0].size, 3*burst_length):
        for j in range(0, burst_length):   #the bursts start to touch in the centre for range(5,45)
            image_1.append(intensity[i+j,:])
            zd_image_1.append(zd_timestamps[i+j])  # collect the ZD times for the first image         

    image_1 = np.array(image_1)
   

    for i in range(burst_length, intensity[:,0].size, 3*burst_length):
        for j in range(0, burst_length):
            image_2.append(intensity[i+j,:])
            zd_image_2.append(zd_timestamps[i+j])  # collect the ZD times for the second image

            
    image_2 = np.array(image_2)
   

    for i in range(2*burst_length, intensity[:,0].size, 3*burst_length):
        for j in range(0, burst_length):
            image_3.append(intensity[i+j,:])
            zd_image_3.append(zd_timestamps[i+j])

    image_3 = np.array(image_3)
   
    return image_1, image_2, image_3, zd_image_1, zd_image_2, zd_image_3

def process_burst_image(image, burst_size=48, overlap=8, trim_lines=1, mode='average', convert_zeros_to_nan=True):
    """
    Complete function to process burst images: convert zeros to NaN, trim zero padding, 
    and combine bursts with overlap handling.

    Parameters:
    - image: 2D numpy array, input image with bursts
    - burst_size: int, original number of lines per burst (default: 48)
    - overlap: int, number of overlapping lines between bursts (default: 8)
    - trim_lines: int, number of lines to trim from start and end of each burst (default: 1)
    - mode: str, how to handle overlaps ('average', 'max', 'delete')
    - convert_zeros_to_nan: bool, whether to convert zeros to NaN (default: True)

    Returns:
    - processed_image: 2D numpy array after complete processing
    """
    
    # Step 1: Convert zeros to NaN if requested
    if convert_zeros_to_nan:
        processed_image = image.copy()
        processed_image[processed_image == 0] = np.nan
    else:
        processed_image = image.copy()
    
    # Step 2: Trim zero padding from each burst
    num_bursts = processed_image.shape[0] // burst_size
    lines_per_burst_after_trim = burst_size - 2 * trim_lines
    
    print(f"Original image shape: {processed_image.shape}")
    print(f"Number of bursts: {num_bursts}")
    print(f"Lines per burst after trimming: {lines_per_burst_after_trim}")
    
    # Collect the trimmed bursts
    trimmed_bursts = []
    for b in range(num_bursts):
        start = b * burst_size + trim_lines
        end = (b + 1) * burst_size - trim_lines
        trimmed_burst = processed_image[start:end, :]
        trimmed_bursts.append(trimmed_burst)
    
    # Stack all trimmed bursts into a single array
    image_trimmed = np.vstack(trimmed_bursts)
    print(f"Shape after trimming: {image_trimmed.shape}")
    
    # Step 3: Combine bursts with overlap handling
    n_lines, n_cols = image_trimmed.shape
    trimmed_burst_size = lines_per_burst_after_trim
    num_bursts_trimmed = n_lines // trimmed_burst_size
    
    print(f"Trimmed burst size: {trimmed_burst_size}")
    print(f"Number of trimmed bursts: {num_bursts_trimmed}")
    
    middle_lines = trimmed_burst_size - 2 * overlap
    print(f"Middle lines per burst: {middle_lines}")
    
    combined_lines = []
    
    for b in range(num_bursts_trimmed):
        start = b * trimmed_burst_size
        end = (b + 1) * trimmed_burst_size
        burst = image_trimmed[start:end, :]
        
        if mode == 'delete':
            # Only keep middle lines, discard overlaps
            middle = burst[overlap:trimmed_burst_size-overlap, :]
            combined_lines.append(middle)
        else:
            # Keep middle lines
            middle = burst[overlap:trimmed_burst_size-overlap, :]
            combined_lines.append(middle)
            
            if b < num_bursts_trimmed - 1:
                next_burst = image_trimmed[(b+1)*trimmed_burst_size:(b+2)*trimmed_burst_size, :]
                last_part = burst[-overlap:, :]
                first_part = next_burst[:overlap, :]
                overlap_lines = []
                
                for i in range(overlap):
                    l_line = last_part[i]
                    f_line = first_part[i]
                    stacked = np.stack([l_line, f_line], axis=0)
                    valid_mask = ~np.isnan(stacked).all(axis=0)
                    
                    if not np.any(valid_mask):
                        continue
                    
                    out_line = np.full(l_line.shape, np.nan)
                    if mode == 'average':
                        out_line[valid_mask] = np.nanmean(stacked[:, valid_mask], axis=0)
                    elif mode == 'max':
                        out_line[valid_mask] = np.nanmax(stacked[:, valid_mask], axis=0)
                    else:
                        raise ValueError("Invalid mode. Choose 'average', 'max', or 'delete'.")
                    
                    overlap_lines.append(out_line)
                
                if overlap_lines:
                    combined_lines.append(np.stack(overlap_lines))
    
    final_image = np.vstack(combined_lines)
    print(f"Final processed image shape: {final_image.shape}")
    
    return final_image

# def combine_bursts_with_overlap(image_1_trimmed, burst_size=46, overlap=7, mode='average'):
#     """
#     Combine debursted bursts with overlapping lines using averaging, max, or deleting overlaps.

#     Parameters:
#     - image_1_trimmed: 2D numpy array, stacked bursts
#     - burst_size: number of lines per burst
#     - overlap: number of lines at each overlap region
#     - mode: 'average', 'max', or 'delete' (how to handle overlaps)

#     Returns:
#     - combined_image: 2D numpy array after stitching bursts
#     """
#     n_lines, n_cols = image_1_trimmed.shape
#     num_bursts = n_lines // burst_size
#     print("Number of bursts:", num_bursts)
#     middle_lines = burst_size - 2 * overlap
#     print("Middle lines per burst:", middle_lines)
#     combined_lines = []

#     for b in range(num_bursts):
#         start = b * burst_size
#         end = (b + 1) * burst_size
#         burst = image_1_trimmed[start:end, :]

#         if mode == 'delete':
#             # Only keep middle lines, discard overlaps
#             middle = burst[overlap:burst_size-overlap, :]
#             combined_lines.append(middle)
#         else:
#             # Keep middle lines
#             middle = burst[overlap:burst_size-overlap, :]
#             combined_lines.append(middle)

#             if b < num_bursts - 1:
#                 next_burst = image_1_trimmed[(b+1)*burst_size:(b+2)*burst_size, :]
#                 last_part = burst[-overlap:, :]
#                 first_part = next_burst[:overlap, :]
#                 overlap_lines = []

#                 for i in range(overlap):
#                     l_line = last_part[i]
#                     f_line = first_part[i]
#                     stacked = np.stack([l_line, f_line], axis=0)
#                     valid_mask = ~np.isnan(stacked).all(axis=0)

#                     if not np.any(valid_mask):
#                         continue

#                     out_line = np.full(l_line.shape, np.nan)
#                     if mode == 'average':
#                         out_line[valid_mask] = np.nanmean(stacked[:, valid_mask], axis=0)
#                     elif mode == 'max':
#                         out_line[valid_mask] = np.nanmax(stacked[:, valid_mask], axis=0)
#                     else:
#                         raise ValueError("Invalid mode. Choose 'average', 'max', or 'delete'.")
                    
#                     overlap_lines.append(out_line)

#                 if overlap_lines:
#                     combined_lines.append(np.stack(overlap_lines))

#     combined_image = np.vstack(combined_lines)
#     print("Shape of combined_image:", combined_image.shape)
#     return combined_image


#scalloping amplitude
def scalloping_amplitude(array):
    S_min = np.nanmin(array)
    S_max = np.nanmax(array)
    return S_max/ S_min

def create_aligned_arrays(mean_bursts_im1, mean_bursts_im2, mean_bursts_im3, 
                         index_second_look, index_third_look, overlap=7):
    """
    Create three aligned arrays for the different looks with proper overlap positioning.
    
    Parameters:
    - mean_bursts_im1, mean_bursts_im2, mean_bursts_im3: 1D arrays of mean burst intensities
    - index_second_look: index where image 1 and image 2 overlap
    - index_third_look: index where image 1 and image 3 overlap
    - overlap: number of overlap lines (default: 7)
    - burst_size: size of each burst (default: 32)

    Returns:
    - tuple: (full_size_array1, full_size_array2, full_size_array3, average_array)
    """
    burst_size = len(mean_bursts_im1)
    # Calculate total array size
    total_size = index_third_look + burst_size + overlap

    # Create array 1 (reference array)
    full_size_array1 = np.zeros(total_size)
    full_size_array1[overlap:len(mean_bursts_im1)+overlap] = mean_bursts_im1
    full_size_array1[full_size_array1 == 0] = np.nan

    # Create array 2 (starts at second look index)
    full_size_array2 = np.zeros(total_size)
    end_idx_2 = min(index_second_look + overlap + len(mean_bursts_im2), total_size)
    full_size_array2[index_second_look+overlap:end_idx_2] = mean_bursts_im2[:end_idx_2-(index_second_look+overlap)]
    full_size_array2[full_size_array2 == 0] = np.nan

    # Create array 3 (starts at third look index)
    full_size_array3 = np.zeros(total_size)
    start_idx_3 = index_third_look + overlap
    full_size_array3[start_idx_3:start_idx_3+len(mean_bursts_im3)] = mean_bursts_im3
    full_size_array3[full_size_array3 == 0] = np.nan

    # Calculate average
    average_array = np.nanmean(np.array([full_size_array1, full_size_array2, full_size_array3]), axis=0)

    print(f"Total array size: {total_size}")
    print(f"Array 1 shape: {full_size_array1.shape}")
    print(f"Array 2 shape: {full_size_array2.shape}")
    print(f"Array 3 shape: {full_size_array3.shape}")

    return full_size_array1, full_size_array2, full_size_array3, average_array

#scalloping amplitude
def scalloping_amplitude(array):
    S_min = np.nanmin(array)
    S_max = np.nanmax(array)
    return S_max/ S_min


def doppler_frequency(velocity, wavelength, angle):

    """
    Calculate Doppler frequency for a given  angle.
  
    Parameters:
    - velocity: platform velocity (m/s)
    - wavelength: radar wavelength (m)
    - angle: squint angle (radians)
    Returns:
    - Doppler frequency (Hz)
    """
    return (2 * velocity* np.sin(angle)) / wavelength

def angle_from_doppler(frequency, velocity, wavelength):
    """
    Calculate squint angle (radians) for a given Doppler frequency.

    Parameters:
    - frequency: Doppler frequency (Hz)
    - velocity: platform velocity (m/s)
    - wavelength: radar wavelength (m)

    Returns:
    - angle (radians)
    """
    argument = frequency * wavelength / (2 * velocity)
 
    
    return np.arcsin(argument)


def one_way_AAP_general(l_a, phi, wl):
    return np.sinc(l_a*np.sin(phi)/wl)**2

def one_way_AAP_Bamler(f, B=1500):
    """
    Azimuth antenna pattern in Doppler frequency domain from Bamler (1995).
    
    Parameters:
    - f: Doppler frequency offset (Hz)
    - B: Antenna pattern parameter (Hz), default 1500 Hz
    
    Returns:
    - Gain pattern A(f)
    """
   
    return np.sinc((f) / B)**2

def doppler_bandwidth(delta_xi,T_e, T_s, V_sc, psi, wl):
    """
    Calculate the Doppler bandwidth for a given set of parameters.
    equation from Hawkins and Vachon (2003) 'Modeling SAR Scalloping in Burst Mode Products from Radarsat-1 and Envisat'

    Parameters:
    - delta_xi: angular 3-dB beamwidth (radians
    - T_e: earth angular rotations
    - T_s: satellite angular rotations
    - V_sc: spacecraft orbit velocity (m/s)
    - psi: inclination of orbit (radians)
    - wl: radar wavelength (m)

    Returns:
    - Doppler bandwidth (Hz)
    """
    return (2*V_sc/wl)*delta_xi*(1-(T_s/T_e)*np.cos(psi))