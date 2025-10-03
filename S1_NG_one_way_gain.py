from typing import Union, List
import numpy as np

def s1ng_two_way_gain(angles_deg: Union[np.ndarray, List[np.ndarray]]):
    """
    Calculate the two-way gain for Sentinel-1 Next Generation for all 8 subswaths.
    
    Parameters:
    -----------
    angles_deg : np.ndarray or list of np.ndarray
        Elevation angles in degrees. Can be a single array for all subswaths, or a list
        of 8 arrays (one per subswath).
    
    Returns:
    --------
    dict : Dictionary containing gain (linear) for each subswath
        Keys: 'subswath_1' through 'subswath_8'
        Values: numpy arrays of gain values (not in dB)
    """

    # SENTINEL 1NG parameters
    wavelength = 0.0555  
    L_tx = 7.5         
    N_tx = 9             
    width_tx = 2.8
    antenna_area_tx = L_tx * width_tx
    d_tx = L_tx / N_tx
    n_tx = np.arange(N_tx)
    y_tx = (n_tx - (N_tx-1)/2) * d_tx  

    L_rx = 2.5         
    N_rx = 3       
    width_rx = 2.8
    antenna_area_rx = L_rx * width_rx
    d_rx = L_rx / N_rx
    n_rx = np.arange(N_rx)
    y_rx = (n_rx - (N_rx-1)/2) * d_rx 

    # Complex weights for 8 subswaths
    tx_weights_all = np.array([
        # Subswath 1
        [-0.26589498-0.964002j, 0.11488536-0.99337876j, 0.96364607-0.26718205j,
         0.7817789+0.62355573j, 0.63147996+0.7753922j, 0.78189692+0.62340774j,
         0.96324444-0.2686264j, 0.11492133-0.9933746j, -0.26590605-0.96399895j],

        # Subswath 2
        [-0.26589498-0.964002j, 0.11488536-0.99337876j, 0.96364607-0.26718205j,
         0.7817789+0.62355573j, 0.63147996+0.7753922j, 0.78189692+0.62340774j,
         0.96324444-0.2686264j, 0.11492133-0.9933746j, -0.26590605-0.96399895j],

        # Subswath 3
        [0.27651468-0.96100969j, 0.66076869-0.75058959j, 0.91865854+0.3950525j,
         0.28809904+0.95760062j, -0.12667899+0.99194377j, 0.28554436+0.95836549j,
         0.92377131+0.38294459j, 0.66067738-0.75066997j, 0.26587306-0.96400805j],

        # Subswath 4
        [0.9996787+0.0253475j, 0.92173211-0.38782718j, -0.24776729-0.96881958j,
         -0.78826767-0.6153325j, -0.85860162-0.5126434j, -0.72259624-0.69127033j,
         -0.12809788-0.99176153j, 0.90396111-0.42761469j, 0.99393634+0.10995704j],

        # Subswath 5
        [0.9996787+0.0253475j, 0.92173211-0.38782718j, -0.24776729-0.96881958j,
         -0.78826767-0.6153325j, -0.85860162-0.5126434j, -0.72259624-0.69127033j,
         -0.12809788-0.99176153j, 0.90396111-0.42761469j, 0.99393634+0.10995704j],

        # Subswath 6
        [0.10682402+0.99427794j, 0.58652959+0.8099278j, 0.66248715-0.74907328j,
         0.37976066-0.92508477j, 0.42366113-0.90582076j, 0.20635954-0.97847623j,
         0.52275436-0.85248336j, 0.77150448+0.63622389j, 0.38080893+0.92465375j],

        # Subswath 7
        [0.9996787+0.0253475j, 0.92173211-0.38782718j, -0.24776729-0.96881958j,
         -0.78826767-0.6153325j, -0.85860162-0.5126434j, -0.72259624-0.69127033j,
         -0.12809788-0.99176153j, 0.90396111-0.42761469j, 0.99393634+0.10995704j],

        # Subswath 8
        [0.10682402+0.99427794j, 0.58652959+0.8099278j, 0.66248715-0.74907328j,
         0.37976066-0.92508477j, 0.42366113-0.90582076j, 0.20635954-0.97847623j,
         0.52275436-0.85248336j, 0.77150448+0.63622389j, 0.38080893+0.92465375j]
    ])

    rx_weights = np.ones(N_rx, dtype=complex)

    k = 2*np.pi / wavelength

    results = {}

    for i, tx_weights in enumerate(tx_weights_all, start=1):
        # Select appropriate angles
        if isinstance(angles_deg, list):
            angles_deg_i = angles_deg[i - 1]
        else:
            angles_deg_i = angles_deg

        angles_rad = np.deg2rad(angles_deg_i)

        # Element patterns
        E_tx = np.sinc((d_tx / wavelength) * np.sin(angles_rad))
        E_rx = np.sinc((d_rx / wavelength) * np.sin(angles_rad))

        # Array factors
        AF_tx = np.mean(tx_weights[:, np.newaxis] * np.exp(1j * k * y_tx[:, np.newaxis] * np.sin(angles_rad)), axis=0)
        AF_rx = np.mean(rx_weights[:, np.newaxis] * np.exp(1j * k * y_rx[:, np.newaxis] * np.sin(angles_rad)), axis=0)

        # Power gains
        g_tx_power = np.abs(E_tx)**2 * np.abs(AF_tx)**2
        g_rx_power = np.abs(E_rx)**2 * np.abs(AF_rx)**2

        # Two-way gain
        g_two = N_rx*N_tx*(4 * np.pi * (antenna_area_rx/N_rx) / wavelength**2)*(4 * np.pi * (antenna_area_tx/N_tx) / wavelength**2) * g_tx_power * g_rx_power 
        
        results[f'subswath_{i}'] = g_two

    return results