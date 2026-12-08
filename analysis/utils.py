"""Place-cell analysis helpers for the MorphExp pipeline.

Loading of tracking and calcium data, occupancy maps, rate maps, place fields
and spatial-information statistics (built on the modified opexebo copy in ./opexebo).
"""
import glob
import math
import os

import astropy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parmap
import plotly.graph_objects as go
import scipy.stats as stats
from astropy.convolution import Gaussian2DKernel
from matplotlib.colors import ListedColormap
from scipy.signal import savgol_filter
from tqdm import trange

import opexebo as op

np.seterr(divide='ignore', invalid='ignore')


def calc_tuningmap(occupancy, x_edges, y_edges, signaltracking, params):
    '''
    Calculate tuningmap
    Parameters
    ----------
    occupancy : masked np.array
        Smoothed occupancy. Masked where occupancy low
    x_edges : np.array
        Bin edges in x 
    y_edges : np.array
        Bin edges in y
    signaltracking : dict
        # Added by Horst 10-17-2022
        keys:
        signal       # Signal (events or calcium) amplitudes
        x_pos_signal # Tracking x position for signal 
        y_pos_signal # Tracking y position for signal 
        
    params : dict
        MapParams table entry
    
    Returns
    -------
    tuningmap_dict : dict
        - binned_raw : np.array: Binned raw (unsmoothed) signal
        - tuningmap_raw: np masked array: Unsmoothed tuningmap (mask where occupancy low)
        - tuningmap    : np masked array: Smoothed tuningmap (mask where occupancy low)
        - bin_max    : tuple   : (x,y) coordinate of bin with maximum signal
        - max        : float : Max of signal 
        
    '''
    tuningmap_dict = {}
    
    binned_signal = np.zeros_like(occupancy.data)
    
    # Add one at end to not miss signal at borders
    x_edges[-1] += 1
    y_edges[-1] += 1

    # Look up signal per bin
    for no_x in range(len(x_edges)-1):
        for no_y in range(len(y_edges)-1):
            boolean_x = (signaltracking['x_pos_signal'] >= x_edges[no_x]) & (signaltracking['x_pos_signal'] < x_edges[no_x+1])
            boolean_y = (signaltracking['y_pos_signal'] >= y_edges[no_y]) & (signaltracking['y_pos_signal'] < y_edges[no_y+1])
            extracted_signal = signaltracking['signal'][boolean_x & boolean_y]
            binned_signal[no_y, no_x] = np.nansum(extracted_signal)

    tuningmap_dict['binned_raw'] = binned_signal.copy()
    binned_signal = np.ma.masked_where(occupancy.mask, binned_signal)  # Masking. This step is probably unnecessary
    
    """
    plt.imshow(binned_signal.mask)
    plt.title("line 371")
    plt.colorbar()
    plt.show()
    """ 

    tuningmap_dict['tuningmap_raw'] = binned_signal.copy() / occupancy.copy()
    
    # Instead of smoothing the raw binned events, substitute those values that are masked in occupancy map with nans.
    # Then use astropy.convolve to smooth padded version of the spikemap 
        
    binned_signal[occupancy.mask] = np.nan
    kernel = Gaussian2DKernel(x_stddev=params['sigma_signal'])

    masked_tuningmap_raw = binned_signal.copy() / occupancy.copy()

    pad_width = int(5*params['sigma_signal'])
    masked_tuningmap_padded = np.pad(masked_tuningmap_raw, pad_width=pad_width, mode='symmetric')  # as in BNT
    masked_tuningmap_smoothed = astropy.convolution.convolve(masked_tuningmap_padded, kernel, boundary='extend')[pad_width:-pad_width, pad_width:-pad_width]
    masked_tuningmap = np.ma.masked_where(occupancy.mask, masked_tuningmap_smoothed)  # Masking. This step is probably unnecessary

    #pad_width = int(5*params['sigma_signal'])
    #binned_signal_padded = np.pad(binned_signal, pad_width=pad_width, mode='symmetric')  # as in BNT
    #binned_signal_smoothed = astropy.convolution.convolve(binned_signal_padded, kernel, boundary='extend')[pad_width:-pad_width, pad_width:-pad_width]
    #binned_signal_smoothed = np.ma.masked_where(occupancy.mask, binned_signal_smoothed)  # Masking. This step is probably unnecessary

    #masked_tuningmap = binned_signal_smoothed.copy() / occupancy.copy() # binned_signal_smoothed.copy() / occupancy.copy()

    tuningmap_dict['tuningmap']       = masked_tuningmap
    tuningmap_dict['bin_max']         = np.unravel_index(masked_tuningmap.argmax(), masked_tuningmap.shape)
    tuningmap_dict['max']             = np.max(masked_tuningmap)
    
    return tuningmap_dict


def compute_overlap(fields_map):
    
    max_size = 0

    for k in range(len(fields_map)):
        idx = np.where(fields_map[k] > 0)
        fields_map[k][idx] = 1

        idx2 = np.sum(fields_map[k])
        if idx2 > max_size:
            max_size = idx2

    idx = np.logical_and(fields_map[0],
                         fields_map[1],
                         ).sum()

    overlap = idx / max_size

    return overlap

# MODIFIED FOR MORPHEXP
def load_locs_traces_running(fname_locs, fname_traces, arena_size, n_frames_per_sec=20, min_vel=2, display=False):
    # Load the data offset (returns 0 if there is no offset), meant for debugging
    try:
        start = np.loadtxt(os.path.split(fname_locs)[0]+"/start.txt", dtype=np.int)
    except:
        start = 0
    print ("OFFSET is ", start)

    # Load spikes
    data = np.load(fname_traces, allow_pickle=True)
    upphases = data['F_upphase']
    filtered_Fs = data['F_filtered']

    # Load locations
    locs = np.load(fname_locs)
    locs = locs[start:]

    # Normalize locations based on the arena size
    #xmin = np.min(locs[:,0])
    #xmax = np.max(locs[:,0])
    #n_pixels_per_cm = (xmax - xmin) / arena_size[0]
    #locs = locs / n_pixels_per_cm
    #print("Number of pixels per centimeter: ", n_pixels_per_cm)

    # Compute velocity
    dists = np.linalg.norm(locs[1:, :] - locs[:-1, :], axis=1)
    vel_all = (dists) * (n_frames_per_sec) # Calculate velocity in cm per second

    # Apply Savitzky-Golay filter to smooth the velocity data
    vel_all = savgol_filter(vel_all, n_frames_per_sec, 2) # Smooth the velocity data
    np.save(fname_locs[:-4]+'_velocity.npy', vel_all)

    # Normalize the arena (so that the upper left corner is location 0,0)
    #min_x = np.min(locs[:, 0])
    #max_x = np.max(locs[:, 0])
    #min_y = np.min(locs[:, 1])
    #max_y = np.max(locs[:, 1])
    #locs[:, 0] = (locs[:, 0] - min_x) / (max_x - min_x) * arena_size[0]
    #locs[:, 1] = (locs[:, 1] - min_y) / (max_y - min_y) * arena_size[1]
    #print("Locations in cm after normalizing the arena:")
    #print(locs)

    # Store the original locations (before removing stationary periods)
    locs_original = np.copy(locs)

    # Identify mobile periods based on the velocity threshold
    mobile = vel_all >= min_vel
    mobile = mobile.astype(int)

    # Correct short bouts of mobility or immobility
    fps = 20
    frame_threshold = fps * 2  # 2 seconds
    corrected_mobile = mobile.copy()
    movement_change_frames = np.diff(corrected_mobile)
    idx_change = np.where(movement_change_frames != 0)[0] + 1  # add 1 to get actual change points

    # Add start and end indices to capture edge bouts
    idx_change = np.concatenate(([0], idx_change, [len(corrected_mobile)]))

    # Loop over each bout
    for i in range(len(idx_change) - 1):
        start = idx_change[i]
        end = idx_change[i + 1]
        bout_length = end - start
        if bout_length < frame_threshold:
            # Use the state before the bout if possible, otherwise use the state after
            if start == 0:
                fill_value = corrected_mobile[end]
            else:
                fill_value = corrected_mobile[start - 1]
            corrected_mobile[start:end] = fill_value

    if display:
        # Interactive plot using Plotly
        fig = go.Figure()
        # Add the original mobility data
        fig.add_trace(go.Scatter(
            x=np.arange(len(mobile)),
            y=mobile,
            mode='lines',
            name='Original Mobility (before smoothing)',
            line=dict(shape='hv')
        ))
        # Add the corrected mobility data
        fig.add_trace(go.Scatter(
            x=np.arange(len(corrected_mobile)),
            y=corrected_mobile,
            mode='lines',
            name='Corrected Mobility (after smoothing)',
            line=dict(shape='hv', dash='dash')
        ))
        # Update layout with titles and axes
        fig.update_layout(
            title='Mobility States Before and After Smoothing',
            xaxis_title='Frame',
            yaxis_title='State (0 = Immobile, 1 = Mobile)',
            showlegend=True
        )
        # Show the interactive plot
        fig.show()

    # Remove stationary periods based on the corrected_mobile data
    idx_imm = np.where(corrected_mobile == 0)[0]
    locs = np.delete(locs, idx_imm, axis=0)
    upphases = np.delete(upphases, idx_imm, axis=1)
    filtered_Fs = np.delete(filtered_Fs, idx_imm, axis=1)
    vel_all_updated = np.delete(vel_all, idx_imm)

    # Delete extra imaging time
    rec_duration = locs.shape[0]
    upphases = upphases[:, :rec_duration]
    filtered_Fs = filtered_Fs[:, :rec_duration]

    # Compute the duration of moving periods
    times = np.arange(locs.shape[0])
    print("Duration of moving periods ", locs.shape[0]/fps, " # cells: ", upphases.shape[0])

    return locs_original, locs, upphases, times, filtered_Fs, vel_all, vel_all_updated, arena_size


def plot_trajectory_with_velocity(locs, vel_all, times, arena_size, title):
    """
    Helper function to plot trajectory with velocity (colored).
    """

    vel_all = np.concatenate(([0], vel_all))

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(locs[:, 0], locs[:, 1], c=vel_all, cmap='coolwarm', s=3, vmin=0, vmax=80)
    plt.colorbar(scatter, label='Velocity (cm/s)')
    plt.xlim(-45, 45)
    plt.ylim(-45, 45)
    plt.xlabel('X position (cm)')
    plt.ylabel('Y position (cm)')
    plt.title(title)
    plt.show()


def plot_comparison(locs_original, vel_all, locs, vel_all_updated, arena_size, times):
    """
    Creates two plots for comparison: one with the original trajectory and one with the updated.
    """

    # Plot the original trajectory with velocity
    plot_trajectory_with_velocity(locs_original, vel_all, times, arena_size, 
                                  title="Original Trajectory with Velocity (Before Removing Stationary Periods)")

    # Plot the updated trajectory with velocity (after removing stationary periods)
    plot_trajectory_with_velocity(locs, vel_all_updated, times, arena_size, 
                                  title="Updated Trajectory with Velocity (After Removing Stationary Periods)")


def get_rms_and_place_field_from_tunning_map_split_test(cell_id,
                                                        upphases,
                                                        filtered_Fs,
                                                        locs,
                                                        occ_map,
                                                        occ_map_inaccessible, # ADDED to remove bins out of the box
                                                        arena_size, # NOT USED
                                                        x_edges,
                                                        y_edges,
                                                        sigma=1.0, # sigma=1.0,
                                                        circular_shuffle=False,
                                                        split=True,
                                                        # limits=limits
                                                        ):

    # Load location and cell activity data for moving periods
    upphase = upphases[cell_id]
    filtered = filtered_Fs[cell_id]

    # For the shuffled data:
    if circular_shuffle:
        # temp = np.random.choice(np.arange(1000,upphase.shape[0]-1000))
        temp = np.random.choice(np.arange(upphase.shape[0] // 5, upphase.shape[0] // 5 * 4))
        upphase = np.roll(upphase, temp)
        filtered = np.roll(filtered, temp)

    # Split data for comparison of first and second half of the recording
    idxs = []
    if split:
        # Option 1: first half and second half
        if True:
            idxs.append(np.arange(0, upphase.shape[0] // 2, 1))
            idxs.append(np.arange(upphase.shape[0] // 2, upphase.shape[0], 1))

        # Option 2: 1 min chunks
        else:
            fps = 20
            n_sec = 60
            idx_temp = np.split(np.arange(upphase.shape[0]), np.arange(0, upphase.shape[0], fps * n_sec), axis=0)
            # print ("idx temp: ", idx_temp)
            idxs.append(np.hstack(idx_temp[::2]))
            idxs.append(np.hstack(idx_temp[1::2]))

    else:
        idxs.append(np.arange(upphase.shape[0]))

    # Initializations
    fields = []
    fields_map = []
    rms = []

    for k in range(len(idxs)):
        
        signaltracking_entry = {"x_pos_signal": locs[idxs[k], 0],
                                "y_pos_signal": locs[idxs[k], 1],
                                "signal": upphase[idxs[k]] * filtered[idxs[k]]
                                }

        params = {}
        params['sigma_signal'] = 2 # For performing smoothing during tuning map calculation

        # Calculate tuningmap
        tuningmap_dict = calc_tuningmap(occ_map, x_edges, y_edges, signaltracking_entry, params)

        rm = tuningmap_dict['tuningmap']

        """
        plt.figure(figsize=(12,4))
        plt.subplot(1,3,1)
        plt.imshow(rm.mask)
        plt.title("rm.mask in get_rms")
        plt.colorbar()
        plt.subplot(1,3,2)
        plt.imshow(rm)
        plt.title("rm in get_rms")
        plt.colorbar()
        plt.subplot(1,3,3)
        plt.imshow(rm.data)
        plt.title("rm.data in get_rms")
        plt.colorbar()
        plt.show()
        """

        rm = op.general.smooth(rm, sigma)

        # Run place field analysis
        init_thresh = 0.96
        min_bins = 9
        min_mean = rm.max() * 0.1  
        min_peak = rm.max() * 0.001  

        """
        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1)
        plt.imshow(rm)
        plt.title("rm smoothed (=firing_map)")
        plt.colorbar()
        plt.subplot(1,2,2)
        plt.imshow(rm.data)
        plt.title("rm.data smoothed (=firing_map)")
        plt.colorbar()
        plt.show()
        """

        field, field_map = op.analysis.place_field(rm,
                                                    occ_map_inaccessible, # ADDED to remove bins out of the box
                                                    min_bins=min_bins,
                                                    min_peak=min_peak,
                                                    min_mean=min_mean,
                                                    init_thresh=init_thresh,
                                                    search_method='sep',
                                                    debug=False
                                                    # limits=limits
                                                    )
        
        rms.append(rm)
        fields.append(field)
        fields_map.append(field_map)

    return rms, fields, fields_map

# FOR MORPH BOX EXPE
def compute_all_place_fields_parallel_MORPHEXP(n_tests,
                                    root_dir,
                                    animal_id,
                                    session_id,
                                    recording_id,  # ADDED
                                    plot_tracking,
                                    parallel=True,
                                    cell_ids=None,
                                    filter_scaling_flag=True,
                                    ):

    # Retrieve session data 

    fname_locs, _, _, fname_traces = return_all_paths(root_dir, animal_id, session_id, recording_id, display=False)
    print("= FILES PATHS = ")
    print("fname_traces:",fname_traces)
    print("fname_locs:",fname_locs,"\n")
        
    if os.path.exists(fname_traces)==False:
        print ("traces not found: ", fname_traces)
        return None

    # Make root directory for saving the cell data + occ_map
    fname = "Opexebo_cell_analysis_R" + str(recording_id)
    cells_dir = os.path.join(os.path.join(root_dir, animal_id, session_id), fname)
    try:
        os.mkdir(cells_dir)
        print(f"Cells analysis dir: {cells_dir}")
    except:
        pass

    #########################################################
    ########## ARENA AND OCCUPANCY MAP COMPUTATIONS #########
    #########################################################

    arena_size = [80, 80]
    # arena_shape = 'square'
    bin_width = 5

    locs_original, locs, upphases, times, filtered_Fs, vel_all, vel_all_updated, arena_size = load_locs_traces_running(fname_locs, fname_traces, arena_size)

    # Plot trajectories to compare the original and updated one (where stationary periods are removed)
    if plot_tracking:
        plot_comparison(locs_original, vel_all, locs, vel_all_updated, arena_size, times)

    # When you only want to use binarized data, turn off scaling by F_filtered
    if filter_scaling_flag == False:
        print("Filtered scaling off")
        filtered_Fs = filtered_Fs * 0 + 1

    # Compute spatial occupancy and create occupancy map (only requires the locations)
    occ_map_raw, coverage, bin_edges = op.analysis.spatial_occupancy(times, locs.T, arena_size, bin_width=bin_width)

    x_edges = bin_edges[0]
    y_edges = bin_edges[1]

    fname_occ_map = os.path.join(cells_dir, "occ_map.npy")
    occ_map_raw.dump(fname_occ_map)

    # MODIFIED OCC_MAP TO AVOID BIN ISSUES ON SQUARE BORDER
    occ_map = return_occ_map_symborders(root_dir, animal_id, session_id, recording_id, display=False)
    occ_map_inaccessible = compute_inaccessible_map(occ_map)
    fname_occ_map = os.path.join(cells_dir, "occ_map.npy")
    occ_map.dump(fname_occ_map)

    #########################################################
    ############### PLACE FIELD COMPUTATION #################
    #########################################################
    
    if cell_ids is None:
        cell_ids = np.arange(0, upphases.shape[0], 1)

    sigma = 1.5 # sigma = 1.5
    circular_shuffle = False

    overlaps = []
    s_info = []
    res_arrays = []
    cohs_array = []
    D_array = []
    

    if parallel:
        parmap.map(check_cell_id_field,
               cell_ids,
               cells_dir,
               upphases,
               filtered_Fs,
               locs,
               occ_map,
               occ_map_inaccessible,
               arena_size,
               sigma,
               circular_shuffle,
               n_tests,
               x_edges,
               y_edges,
               pm_pbar=True,
               )
    else:
        for cell_id in cell_ids:
            check_cell_id_field(cell_id,
                                cells_dir,
                                upphases,
                                filtered_Fs,
                                locs,
                                occ_map,
                                occ_map_inaccessible,
                                arena_size,
                                sigma,
                                circular_shuffle,
                                n_tests,
                                x_edges,
                                y_edges,
                                )
            

# ORIGINAL
def compute_all_place_fields_parallel(n_tests,
                                      root_dir,
                                      animal_id,
                                      session_id,
                                      plot_tracking,
                                      parallel=True,
                                      cell_ids=None,
                                      filter_scaling_flag=True,
                                      ):

    # Retrieve session data 

    fname_temp = os.path.join(root_dir, animal_id, session_id, '*locs.npy')
    fname_locs = glob.glob(fname_temp)[0]

    fname_test= os.path.split(fname_locs)[0] + '/*binarized_traces*'
    print(fname_test)
    fname_traces = glob.glob(fname_test)[0]
    print(fname_traces)

    if os.path.exists(fname_traces)==False:
        print ("traces not found: ", fname_test)
        return None
    
    #########################################################
    ########## ARENA AND OCCUPANCY MAP COMPUTATIONS #########
    #########################################################

    arena_size = [80, 80]
    arena_shape = 'square'
    bin_width = 5

    locs_original, locs, upphases, times, filtered_Fs, vel_all, vel_all_updated, arena_size = load_locs_traces_running(fname_locs, fname_traces, arena_size)

    # Plot trajectories to compare the original and updated one (where stationary periods are removed)
    if plot_tracking:
        plot_comparison(locs_original, vel_all, locs, vel_all_updated, arena_size, times)

    # When you only want to use binarized data, turn off scaling by F_filtered
    if filter_scaling_flag == False:
        print("Filtered scaling off")
        filtered_Fs = filtered_Fs * 0 + 1

    # Compute spatial occupancy and create occupancy map (only requires the locations)
    occ_map, coverage, bin_edges = op.analysis.spatial_occupancy(times, locs.T, arena_size, bin_width=bin_width)
    occ_map_inaccessible = compute_inaccessible_map(occ_map)

    x_edges = bin_edges[0]
    y_edges = bin_edges[1]

    fname_occ_map = os.path.join(os.path.split(fname_traces)[0], "occ_map.npy")

    occ_map.dump(fname_occ_map)

    #########################################################
    ############### PLACE FIELD COMPUTATION #################
    #########################################################
    
    if cell_ids is None:
        cell_ids = np.arange(0, upphases.shape[0], 1)

    sigma = 1.5
    circular_shuffle = False

    overlaps = []
    s_info = []
    res_arrays = []
    cohs_array = []
    D_array = []

    # Make root directory for saving the cell data
    root_dir = os.path.join(os.path.split(fname_traces)[0], "Opexebo_cell_analysis")
    
    try:
        os.mkdir(root_dir)
    except:
        pass

    if parallel:
        parmap.map(check_cell_id_field,
               cell_ids,
               root_dir,
               upphases,
               filtered_Fs,
               locs,
               occ_map,
               occ_map_inaccessible,
               arena_size,
               sigma,
               circular_shuffle,
               n_tests,
               x_edges,
               y_edges,
               pm_pbar=True,
               )
    else:
        for cell_id in cell_ids:
            check_cell_id_field(cell_id,
                                root_dir,
                                upphases,
                                filtered_Fs,
                                locs,
                                occ_map,
                                occ_map_inaccessible,
                                arena_size,
                                sigma,
                                circular_shuffle,
                                n_tests,
                                x_edges,
                                y_edges,
                                )


def check_cell_id_field(cell_id,
                        root_dir,
                        upphases,
                        filtered_Fs,
                        locs,
                        occ_map,
                        occ_map_inaccessible,
                        arena_size,
                        sigma,
                        circular_shuffle,
                        n_tests,
                        x_edges,
                        y_edges
                        ):

    fname_out = os.path.join(root_dir, str(cell_id)+'.npy')
    print(f"fname_out : {fname_out}")
    if os.path.exists(fname_out):
        return

    D = {}

    ###############################################
    ########## GET RMS FOR WHOLE DATA #############
    ###############################################

    split = False  # Do not split data
    rms_all, _, fields_map_all = get_rms_and_place_field_from_tunning_map_split_test(cell_id,
                                                                                       upphases,
                                                                                       filtered_Fs,
                                                                                       locs,
                                                                                       occ_map,
                                                                                       occ_map_inaccessible,
                                                                                       arena_size, # NOT USED
                                                                                       x_edges,
                                                                                       y_edges,
                                                                                       sigma,
                                                                                       circular_shuffle,
                                                                                       split
                                                                                       )


    ###############################################
    ########## GET RMS FOR SPLIT DATA #############
    ###############################################

    split = True # Split the data into the first and second half of the recording and compute spatial information separately
    rms_split, _, fields_map_split = get_rms_and_place_field_from_tunning_map_split_test(cell_id,
                                                                                       upphases,
                                                                                       filtered_Fs,
                                                                                       locs,
                                                                                       occ_map,
                                                                                       occ_map_inaccessible,
                                                                                       arena_size, # NOT USED
                                                                                       x_edges,
                                                                                       y_edges,
                                                                                       sigma,
                                                                                       circular_shuffle,
                                                                                       split
                                                                                       )


    ###############################################
    ########## GET RMS FOR SHUFFLE DATA ###########
    ###############################################

    # Run the shuffle condition 
    rms_shuffle = []
    fields_map_shuffle = []
    circular_shuffle = True
    parallel_flag = False
    cell_ids = np.zeros(n_tests, dtype=np.int32) + cell_id
    split = False

    res = []

    for cell_id in cell_ids:
        res.append(get_rms_and_place_field_from_tunning_map_split_test(cell_id,
                                                                     upphases,
                                                                     filtered_Fs,
                                                                     locs,
                                                                     occ_map,
                                                                     occ_map_inaccessible,
                                                                     arena_size, # NOT USED
                                                                     x_edges,
                                                                     y_edges,
                                                                     sigma,
                                                                     circular_shuffle,
                                                                     split
                                                                         ))

    for re in res:
        rms_shuffle.append(re[0])
        fields_map_shuffle.append(re[2])

    ###############################################
    ###### COMPUTE SPATIAL INFO OVER ALL DATA #####
    ###############################################
    
    spatial_infos = []
    res_array = []

    # Add the SI
    res = op.analysis.rate_map_stats(rms_all, occ_map, debug=False)
    res_array.append(res)
    spatial_infos.append(res['spatial_information_content'])

    # Add the SI for the split data
    for p in range(len(rms_split)):
        res = op.analysis.rate_map_stats(rms_split[p], occ_map, debug=False)
        res_array.append(res)
        spatial_infos.append(res['spatial_information_content'])

    # Add the SI for the shuffled data
    for p in range(len(rms_shuffle)):
        res = op.analysis.rate_map_stats(rms_shuffle[p], occ_map, debug=False)
        res_array.append(res)
        spatial_infos.append(res['spatial_information_content'])

    spatial_info_zscores = stats.zscore(np.hstack(spatial_infos), nan_policy='omit')

    ###############################################
    ############### COMPUTE OVERLAPS ##############
    ###############################################

    # Compute the overlap between spatial fields in the split data (Is the place field(s) in same location during first and second half of the recording?)
    overlaps = []
    overlaps.append(compute_overlap(fields_map_split))

    ###############################################
    ################## COHERENCE ##################
    ###############################################

    cohs = []
    for k in range(2):
        temp = op.analysis.rate_map_coherence(rms_split[k])
        cohs.append(temp)

    # Save all metrics
    D = {}
    D['cell_id'] = cell_id
    D["overlaps"] = overlaps
    D["spatial_info"] = spatial_infos
    D["spatial_info_zscores"] = spatial_info_zscores
    D["coherence"] = cohs
    D["fields_map_split"] = fields_map_split
    D["res_array"] = res_array
    D["rms_split"] = rms_split
    D['rms_all'] = rms_all
    D['fields_map_all'] = fields_map_all

    if False:
        if n_tests > 0:
            print(cell_id, "overlap: ", overlaps[0], ", zscore: ", rms_zscores[0])
            print("       spatial infos: ", spatial_infos[0], ", zscore: ", spatial_info_zscores[0])

    print(f"fname_out : {fname_out}")
    np.save(fname_out, D, allow_pickle=True)


def plot_cell_3d(ax, rms, zmax=None):

    x = []
    y = []
    z = []

    x = np.arange(rms.shape[0])
    y = np.arange(rms.shape[1])
    x, y = np.meshgrid(x, y)

    for k in range(rms.shape[0]):
        for p in range(rms.shape[1]):
            z.append(rms[k, p])

    z = np.hstack(z).reshape(rms.shape[0], rms.shape[1])

    ax.contour3D(x, y, z, 300, cmap='viridis')

    if zmax is not None:
        ax.set_zlim(0, zmax)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')


def plot_fields(cell, occ_map):

    fig = plt.figure(figsize=(15,10))

    cell_id = cell['cell_id']
    fields_map = cell["fields_map_split"]
    rms = cell["rms_split"]
    rms_all = cell['rms_all'][0]
    spatial_info_zscores = cell["spatial_info_zscores"]
    #print ("SI zscores: ", spatial_info_zscores)
    spatial_info = cell['spatial_info']

    fields_map_all = cell['fields_map_all'][0] #.squeeze()

    # Plot data full session
    ax = fig.add_subplot(231, projection='3d')
    ax.azim = 250
    ax.dist = 8
    ax.elev = 30

    plot_cell_3d(ax, rms_all)
    ax.zaxis.set_rotate_label(False)  # disable automatic rotation

    ax.set_zlabel('Smooth Rate Map', fontsize=10, rotation=90)

    z_max = np.max(rms_all)

    plt.title("all (moving) times, SI Zscore: "+str(round(spatial_info_zscores[0],2)), fontsize=10, pad=0.9)

    res = op.analysis.rate_map_stats(rms_all, occ_map, debug=False)

    coh = op.analysis.rate_map_coherence(rms_all)

    text = "SI_rate: " + str(round(res['spatial_information_rate'], 2)) + \
           "  SI_cont: " + str(round(res['spatial_information_content'], 2)) + \
           "  Sparse: " + str(round(res['sparsity'], 2)) + ' \n ' + \
           "Select: " + str(round(res['selectivity'], 2)) + \
           "  Peak_r: " + str(round(res['peak_rate'], 2)) + \
           "  Mean_r: " + str(round(res['mean_rate'], 2)) + \
           "  Coh: " + str(round(coh, 2))

    ax2 = plt.subplot(2, 3, 4)
    plt.imshow(fields_map_all, extent=[0,fields_map_all.shape[0], fields_map_all.shape[1],0])
    plt.xlim(0,fields_map_all.shape[0])
    plt.ylim(0,fields_map_all.shape[1])

    plt.ylabel("Opexebo place fields")
    plt.suptitle("cell " + str(cell_id) + "\n" + str(text), fontsize=10)

    # Plot the split data
    texts = ['first half', 'second half']
    for k in range(2):
        ax2 = fig.add_subplot(2,3,k+2, projection='3d')
        ax2.azim = 250
        ax2.dist = 8
        ax2.elev = 30
        
        plot_cell_3d(ax2, rms[k], z_max)

        ax2.set_xlabel('')
        ax2.set_ylabel('')
        ax2.set_zlabel('')

        plt.title(texts[k] + ", SI Zscore: " + str(round(spatial_info_zscores[k+1],2)), fontsize=10, pad=0.9)

        ax2 = plt.subplot(2, 3, k + 5)
        plt.xlim(0, fields_map[k].shape[0])
        plt.ylim(0, fields_map[k].shape[1])
        plt.imshow(fields_map[k], extent=[0, fields_map_all.shape[0], fields_map_all.shape[1], 0])


def return_cells_MORPHEXP(root_dir, animal_id, session_id, recording_id):
    

    fname_locs, root_dir,fname_occ_map, fname_traces = return_all_paths(root_dir, animal_id, session_id, recording_id, display=False)
    
    if os.path.exists(fname_occ_map):
        occ_map = np.load(fname_occ_map, allow_pickle=True)
    
    else:
        arena_size = [80, 80]
        #arena_shape = 'square'
        bin_width = 5

        locs, _, times, _ = load_locs_traces_running(fname_locs, fname_traces, arena_size)

        occ_map, _, _ = op.analysis.spatial_occupancy(times, locs.T, arena_size, bin_width=bin_width)

        occ_map.dump(fname_occ_map)

    cell_id = 0
    cells = []

    for k in trange(2000):

        cell = load_cell(root_dir,k)

        if cell is not None:
            cells.append(cell)
            cell_id += 1

    print(" Done... found: ", len(cells), " cells")

    return cells, occ_map


def load_cell(root_dir, cell_id):
    
    try:
        fname = os.path.join(root_dir, str(cell_id) + '.npy')
        cell = np.load(fname, allow_pickle=True)
    except:
        return None

    return cell.item()


# Function to check out-of-field events for any segment of the event
def check_start_event(locs, event_start, event_end, fields_map_all, bin_size):
    out_of_field_count = 0
    for t in range(event_start, event_end):
        cm_x, cm_y = locs[t]
        # Convert cm coordinates to bin indices
        bin_x = int(np.round(cm_x / bin_size)) # bin_x = int(cm_x // bin_size) | int(np.round(cm_x / bin_size))
        bin_y = int(np.round(cm_y / bin_size)) # bin_y = int(cm_y // bin_size) | int(np.round(cm_y / bin_size))
        # Ensure that the bin indices are within bounds (0-15 for a 16x16 matrix)
        bin_x = min(bin_x, 15)
        bin_y = min(bin_y, 15)
        # Check if the corresponding bin is inside a place field
        if fields_map_all[bin_y][bin_x] == 0:
            out_of_field_count += 1
    return out_of_field_count


# Function to check if the whole event is in out-of-field bins
def check_entire_event(locs, event_start, event_end, fields_map_all, bin_size): 
    for t in range(event_start, event_end): 
        cm_x, cm_y = locs[t]
        # Convert cm coordinates to bin indices
        bin_x = int(np.round(cm_x / bin_size)) # bin_x = int(cm_x // bin_size)
        bin_y = int(np.round(cm_y / bin_size)) # bin_y = int(cm_y // bin_size)
        # Ensure that the bin indices are within bounds (0-15 for a 16x16 matrix)
        bin_x = min(bin_x, 15)
        bin_y = min(bin_y, 15)
        # Check if any part of the event is in a non-zero bin
        if fields_map_all[bin_y][bin_x] != 0:
            return False # As soon as one non-zero bin is found, the event is not out of field
        
    # test plot 
    if False:
        plt.figure()
        plt.subplot(121)
        plt.imshow(fields_map_all)
        #plt.plot(bin_x, bin_y, 'r-o', markersize=5)
        locs_x = (locs[event_start:event_end,0]/bin_size)
        locs_y = (locs[event_start:event_end,1]/bin_size)
        testx = np.round(locs_x).astype(int)
        testy = np.round(locs_y).astype(int)
        plt.plot(testx,testy, 'r.', markersize=2)
        plt.subplot(122)
        plt.imshow(fields_map_all)
        plt.plot(locs_x,locs_y, 'r.', markersize=2)
        plt.show()
    return True # All bins during the event were 0, so the event is out of field


def calculate_out_of_field_events(root_dir, animal_id, session_id, recording_id, std_threshold, arena_size, bin_size, plot=False, **kwargs): 
    
    # Retrieve session data  
    fname_locs, fname_opexebo, fname_opexebo_occ_map, fname_traces = return_all_paths(root_dir, animal_id, session_id, recording_id, display=False)

    locs_original, locs, upphases, times, filtered_Fs, vel_all, vel_all_updated, arena_size = load_locs_traces_running(fname_locs, fname_traces,arena_size) # Get animal coordinates and calcium events
    
    cells = kwargs.get('cells', None)
    occ_map = kwargs.get('occ_map', None)
    if cells is None or occ_map is None:
        cells, occ_map = return_cells_MORPHEXP(root_dir,animal_id,session_id,recording_id) # Get cell information that came out of opexebo

    # Change real/centered locs to real/positive locs
    min_locs_x = locs[:,0].min()
    min_locs_y = locs[:,1].min()
    if min_locs_x < 0:
        locs[:,0] = locs[:,0] - min_locs_x
    if min_locs_y < 0:
        locs[:,1] = locs[:,1] - min_locs_y  

    # Find out of field events for each place cell in the session
    num_place_cells = 0
    processed_cell_ids = []
    total_events = []
    out_of_field_start_events = []
    out_of_field_events = []

    # Loop over all the cells and count the number of out of field events
    for cell in cells:
        if cell["spatial_info_zscores"][0] < std_threshold:
            continue
        if math.isnan(cell["spatial_info_zscores"][0]):
            continue
    
        num_events = 0
        num_out_of_field_starts = 0
        num_out_of_field = 0

        fields_map_all = cell["fields_map_all"][0] # Retrieve place field
        cell_idx = cell["cell_id"]

        if np.sum(fields_map_all) == 0:
            print(f"Skipping cell {cell_idx} as it has no defined place fields")
            continue

        num_place_cells += 1
        processed_cell_ids.append(cell_idx)

        for t in range(1, locs.shape[0]): 
        
            if upphases[cell_idx, t-1] == 0 and upphases[cell_idx, t] == 1:
            
                num_events += 1
                event_start = t
                event_end = None

                # Iterate frame-by-frame to find the end of the event
                for i in range(t + 1, locs.shape[0]):

                    if upphases[cell_idx, i-1] == 1 and upphases[cell_idx, i] == 0:
                        event_end = i
                        break

                # If no event end was found (when event takes place at the end of the recording), set it to the last frame
                if event_end is None: 
                    event_end = locs.shape[0] - 1  # Set event end to the last frame

                # Track the beginning of the event
                event_start_frame = event_start

                # Check out of field for the beginning of the event (first frame only)
                out_of_field_start = check_start_event(locs, event_start_frame, event_start_frame + 1, fields_map_all, bin_size)

                # Check out of field for the entire event
                if check_entire_event(locs, event_start, event_end, fields_map_all, bin_size):
                    out_of_field_total = 1 # The entire event was in out-of-field bins
                else:
                    out_of_field_total = 0 # The event was not fully in out_of_field_bins

                # Add to the counters
                num_out_of_field_starts += out_of_field_start
                num_out_of_field += out_of_field_total
                #print("num_out_of_field_starts, num_out_of_field, num_events", num_out_of_field_starts, num_out_of_field, num_events)

        total_events.append(num_events)
        out_of_field_start_events.append(num_out_of_field_starts)
        out_of_field_events.append(num_out_of_field)

        # Check if events are correctly detected and matched to animal location and place field map
        if plot == True:
            if num_place_cells <= 5: 

                print("Plotting place field and events for cell", cell_idx)

                cell_upphases = upphases[cell_idx]
                matrix_flipped = np.flip(fields_map_all, axis=0)
    
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

                # Plot place fields
                cmap = ListedColormap(['grey', (139/255, 0/255, 0/255), (139/255, 0/255, 0/255), (139/255, 0/255, 0/255)])
                ax1.imshow(matrix_flipped, cmap=cmap, interpolation='nearest')
                ax1.set_xlabel('X bin')
                ax1.set_ylabel('Y bin')
                ax1.set_xticks(np.arange(0, 16, 1))
                ax1.set_yticks(np.arange(0, 16, 1))
                ax1.set_title('Place field')

                for t in range(1, len(locs)): 
                    color = 'red' if cell_upphases[t] == 1 else 'grey'
                    linewidth = 2 if cell_upphases[t] == 1 else 1

                    ax2.plot(locs[t-1:t+1, 0], locs[t-1:t+1, 1], color=color, linewidth=linewidth)
    
                ax2.set_xlabel('X position (cm)')
                ax2.set_ylabel('Y position (cm)')
                ax2.set_title('Cell events')

                plt.tight_layout()
                plt.show()

    # Calculate the percentage of out of field events for each cell
    percentage_out_of_field_start = [(out_of_field_start_events[i] / total_events[i]) * 100 for i in range(len(total_events))]
    percentage_out_of_field_full = [(out_of_field_events[i] / total_events[i]) * 100 for i in range(len(total_events))]

    # Calculate and print median percentage
    median_percentage_start = np.median(percentage_out_of_field_start)
    median_percentage_full = np.median(percentage_out_of_field_full)

    print("Average percentage of events that start out of field:", median_percentage_start)
    print("Average percentage of events that are entirely out of field:", median_percentage_full)

    # Save all data into Excel
    data = {
        'Cell ID': processed_cell_ids,
        'Total events': total_events,
        'Out of field events (start)': out_of_field_start_events,
        'Out of field events (full)': out_of_field_events, 
        'Percentage out of field (start)': percentage_out_of_field_start,
        'Percentage out of field (full)': percentage_out_of_field_full,
    }

    df = pd.DataFrame(data)
    excel_path = os.path.join(root_dir, animal_id, session_id, 'out_of_field_event_data.xlsx')
    df.to_excel(excel_path, index = False)

    if plot:
        # Plot distributions
        plt.figure(figsize =(12, 6))

        plt.subplot(1, 2, 1)
        plt.hist(percentage_out_of_field_start, bins=10, color=(139/255, 0/255, 0/255), alpha=0.7)
        plt.title('Distribution out of field events (start)')
        plt.xlabel('Percentage of events')
        plt.ylabel('Number of cells')

        plt.subplot(1, 2, 2)
        plt.hist(percentage_out_of_field_full, bins=10, color=(139/255, 0/255, 0/255), alpha=0.7)
        plt.title('Distribution out of field events (full)')
        plt.xlabel('Percentage of events')
        plt.ylabel('Number of cells')

        plt.tight_layout()
        plt.show()

    return data


#############################################################################################
# FOR MORPH BOX ANALYSIS
#############################################################################################

def compute_inaccessible_map(occ_map, display=False):

    from skimage.measure import label, regionprops
    from skimage.morphology import remove_small_holes

    # Create a larger array to avoid border effect in blank bins counting
    occ_map_aug = np.zeros((occ_map.shape[0]+6,occ_map.shape[0]+6))
    full_mask = np.ones_like(occ_map_aug, dtype=bool)
    occ_map_aug = np.ma.array(occ_map_aug, mask=full_mask)

    occ_map_aug[3:occ_map.shape[0]+3,3:occ_map.shape[1]+3] = occ_map.copy() 

    occ_map_aug_filled = remove_small_holes(~occ_map_aug.mask, area_threshold=10)
    binary_matrix = occ_map_aug_filled.copy()
    

    # Step 2: Label connected regions
    labeled = label(binary_matrix)  # 0 is background, 1+ are regions

    # Step 3: Create empty mask for interior
    mask_inside_regions = np.zeros_like(binary_matrix, dtype=bool)

    # Step 4: Fill mask using region coordinates
    for region in regionprops(labeled):
        for (r, c) in region.coords:
            mask_inside_regions[r, c] = True


    # Create a mask for outside the contour
    mask_outside_contour = ~mask_inside_regions  # Inverse of inside mask
    inaccessible_mask = mask_outside_contour[3:occ_map.shape[0]+3,3:occ_map.shape[1]+3]

    """
    plt.subplot(1,2,1)
    plt.imshow(mask_outside_contour)
    plt.title("mask_outside_contour")
    plt.subplot(1,2,2)
    plt.imshow(binary_matrix)
    plt.title("binary_matrix")
    plt.show()
    print(mask_outside_contour.shape)
    plt.imshow(mask_outside_contour[3:occ_map.shape[0]+3,3:occ_map.shape[1]+3].T)
    plt.title("mask_outside_contour[3:occ_map.shape[0]+3,3:occ_map.shape[1]+3].T")
    plt.show()
    print(np.shape(mask_outside_contour[3:occ_map.shape[0]+3,3:occ_map.shape[1]+3].T))
    plt.imshow(mask_outside_contour[2:occ_map.shape[0]+4,2:occ_map.shape[1]+4].T)
    plt.title("mask_outside_contour[3:occ_map.shape[0]+3,3:occ_map.shape[1]+3].T")
    plt.show()
    print(np.shape(mask_outside_contour[2:occ_map.shape[0]+4,2:occ_map.shape[1]+4].T))
    
    print(np.unique(mask_inside_regions, return_counts=True))
    plt.imshow(inaccessible_mask)
    plt.title('inaccessible_mask')
    plt.show()
    """

    # Create occupancy map with inacessible bins masked
    occ_map_inaccessible = np.ma.array(occ_map.data, mask=inaccessible_mask)  

    # Check if the inaccesible mask is contained in the occupancy map mask, this allows to make sure that we are not loosing any information due to unproper masks
    if not np.all(inaccessible_mask <= occ_map.mask): 
        plt.figure(figsize=(10,2))

        plt.subplot(1,4,1)
        plt.imshow(occ_map)
        plt.title("Occupancy Map")
        plt.subplot(1,4,2)

        plt.imshow(occ_map_aug)
        plt.title("Occupancy Map Augmented")
        plt.subplot(1,4,3)

        plt.imshow(occ_map.mask)
        plt.title("Unvisited bins")
        plt.subplot(1,4,4)

        plt.imshow(inaccessible_mask)   
        plt.title("Inacessible Mask")

        plt.suptitle("Inacessible Mask vs Unvisited bins",size = 15)
        plt.tight_layout()
        plt.show()
        print("Inacessible mask is not contained in the occupancy map mask, please check the data")

        raise(ValueError) 

    if display:
        plt.figure(figsize=(16,4))

        plt.subplot(1,3,1)
        plt.imshow(occ_map)
        plt.title("Occupancy Map")

        plt.subplot(1,3,2)
        plt.imshow(occ_map.mask)
        plt.title("Unvisited bins")

        plt.subplot(1,3,3)
        plt.imshow(inaccessible_mask)
        plt.title("Inacessible Mask")

        plt.suptitle("Occupancy Bins Masking",size = 15)

        plt.tight_layout()
        plt.show()

    return occ_map_inaccessible


def return_all_paths(root_dir, animal_id, session_id, recording_id, display=True):

    locs_fname = '*R' + str(recording_id) + '.npy'
    fname_temp = os.path.join(root_dir, animal_id, session_id,'Real_centered_locs', locs_fname)
    try:
        fname_locs = glob.glob(fname_temp)[0]
    except:
        print("No locs file found, please check the path")
        print(fname_temp)
        fname_locs = None
    if display:
        print(f"Locs path: {fname_locs}")

    cell_fname = 'Opexebo_cell_analysis_R' + str(recording_id)
    fname_temp = os.path.join(root_dir, animal_id, session_id, cell_fname)
    try:
        fname_opexebo = glob.glob(fname_temp)[0]
    except:
        print("No opexebo file found, please check the path")
        print(fname_temp)
        fname_opexebo = None
    if display:
        print(f"Opexebo data path: {fname_opexebo}")

    cell_fname = 'Opexebo_cell_analysis_R' + str(recording_id)
    fname_temp = os.path.join(root_dir, animal_id, session_id, cell_fname,'occ_map.npy')
    try:
        fname_opexebo_occ_map = glob.glob(fname_temp)[0]
    except:
        print("No opexebo occupancy map file found, please check the path")
        print(fname_temp)
        fname_opexebo_occ_map = None
    if display:
        print(f"Opexebo data path: {fname_opexebo_occ_map }")

    traces_fname = '*R' + str(recording_id) + '.npz'
    fname_temp = os.path.join(root_dir, animal_id, session_id, traces_fname)
    try:
        fname_traces = glob.glob(fname_temp)[0]
    except:
        print("No traces file found, please check the path")
        print(fname_temp)
        fname_traces = None
    if display:
        print(f"Traces path: {fname_traces}")

    return fname_locs, fname_opexebo, fname_opexebo_occ_map, fname_traces


def return_all_animals(root_dir, display=False):
    """
    Retrieves all animal IDs, session IDs, and recording IDs from the specified root directory.
    The function searches for directories matching the animal ID pattern and collects session and recording IDs
    """
    animal_path_list = glob.glob(os.path.join(root_dir, "*DON*"))
    animal_id_list = [os.path.split(animal_id)[1] for animal_id in animal_path_list]
    session_id_list = []
    recording_id_list = []
    for animal_id in animal_id_list:
        session_path_list = glob.glob(os.path.join(root_dir, animal_id, "*"))
        session_id_list.append([os.path.split(session_id)[1] for session_id in session_path_list])
        recording_id_list.append([])
        for session_id in session_id_list[-1]:
            recording_path_list = glob.glob(os.path.join(root_dir, animal_id, session_id, "*locs.csv"))
            recording_id_list[-1].append([int(os.path.split(recording_id)[1][31:32]) for recording_id in recording_path_list])

    if display:
        print("Animal ID List: ", animal_id_list)
        print("Session ID List: ", session_id_list)
        print("Recording ID List: ", recording_id_list)

    return animal_id_list, session_id_list, recording_id_list

def fields_nb_size(cell, display=False):
    """
    Function to get the number of fields and their sizes in bins
    """
    fields_map_all = cell['fields_map_all']
    unique, sizes = np.unique(fields_map_all, return_counts=True)
    nb_fields = len(unique)-1
    sizes = sizes[1:]
    if display:
        print(f"Number of fields: {nb_fields}")
        print(f"Field sizes in bins: {sizes} ")
    return nb_fields, sizes

def fields_info(display=False, **kwargs):

    cells = kwargs.get("cells", None)
    cell_id = kwargs.get("cell_id", None)
    cell = kwargs.get("cell", None)

    if cells is None and cell_id is None and cell is None:
        raise ValueError('cells & cell_id args OR cell arg are MISSING')
    
    if cells is not None and cell_id is None:
        raise ValueError('cell_id arg is missing')
    if cell_id is not None and cells is None:
        raise ValueError('cells arg is missing')

    if cells is not None and cell_id is not None:
        cell = cells[cell_id]

    nb_fields, sizes = fields_nb_size(cell, display=display)

    fields_map_all = cell['fields_map_all'][0]
    firing_map_all = cell['rms_all'][0]

    _, peak_coords = op.general.peak_search(firing_map_all, fields_map_all=fields_map_all, display=display)
    if display:
        print(f"Peak Coords: {peak_coords}")

    values, counts = np.unique(fields_map_all, return_counts=True)
    field_bins = []

    for i,val in enumerate(values):

        bins_index = np.where(fields_map_all.flatten() == val)
        field_bins.append(bins_index)

    return nb_fields, sizes, peak_coords, field_bins

def return_occ_map_symborders(root_dir, animal_id, session_id, recording_id, display=False, **kwargs):

    fname_locs, fname_opexebo, fname_opexebo_occ_map, fname_traces = return_all_paths(root_dir, animal_id, session_id, recording_id, display=False)

    occ_map_original = kwargs.get("occ_map", np.load(fname_opexebo_occ_map, allow_pickle=True))
    occ_map_old = occ_map_original.copy()
    occ_map = occ_map_original.copy()
    
    small_value = 0 # 1e-6
    height, width = occ_map.shape
    changed_bins = []

    if width % 2 != 0 or height % 2 != 0:
        raise ValueError("Width and height must be even for symmetry operations.")

    # Flag if recording corresponds to square shape
    square_flag = False
    if session_id == 'P1':
        if recording_id == 1 or recording_id == 7:
            square_flag = True
    if session_id == 'T6':
        if np.abs(recording_id%2) == 1:
            square_flag = True        

    if square_flag:

        values_index_y, values_index_x = np.where(occ_map.mask==False)
        min_x, max_x = np.min(values_index_x), np.max(values_index_x)
        min_y, max_y = np.min(values_index_y), np.max(values_index_x)
        for y in range(occ_map.shape[0]):
            for x in range(occ_map.shape[1]):
                if min_x<=x<=max_x and min_y<=y<=max_y:
                    if occ_map.mask[y,x]:
                        changed_bins.append((x,y))
                        occ_map.mask[y,x] = False
                        occ_map[y,x] = small_value

        if display:

            if len(changed_bins) != 0:
                
                changed_bins_x = np.array([x for x, _ in changed_bins])
                changed_bins_y = np.array([y for _, y in changed_bins])

            plt.figure(figsize=(8,4))
            plt.subplot(121)
            plt.imshow(occ_map_old)
            plt.title("Original Occupancy Map")
            plt.subplot(122)
            plt.imshow(occ_map)
            if len(changed_bins) != 0:
                plt.scatter(changed_bins_x, changed_bins_y, color='red', s=130, marker='s', label="Added Bins")
            plt.title("New Occupancy Map")
            plt.legend()
            plt.suptitle("Map Border Processing to ensure symmetry", fontsize=10)
            plt.tight_layout()
            plt.show()

        return occ_map


    else:

        # Use inaccessible map to avoid modifying unvisited areas in the box
        inaccessible_map = compute_inaccessible_map(occ_map, display=False).copy()
        occ_map_binary = (~inaccessible_map.mask).copy().astype(int)

        #### ---- Horizontal symmetry (left-right) ---- ####
        sym_axis_x = width // 2
        left, right = np.split(occ_map_binary, 2, axis=1)
        left_flipped = np.flip(left, axis=1)
        diff_lr = left_flipped - right
        
        # Plot all matrix
        #fig, axs = plt.subplots(1, 5, figsize=(20, 5))
        #ims = [axs[i].imshow(arr, interpolation='none') for i, arr in enumerate([occ_map_binary, left, right, left_flipped, diff_lr])]
        #[fig.colorbar(im, ax=ax) for im, ax in zip(ims, axs)]
        #plt.tight_layout()
        #plt.show()
        
        # Right side missing
        ry, rx = np.where(diff_lr == 1)
        if rx.size > 0:
            rx += sym_axis_x
            for i in range(ry.shape[0]):
                changed_bins.append((rx[i],ry[i]))
            occ_map.mask[ry, rx] = False
            occ_map_binary[ry, rx] = 1
            occ_map[ry, rx] = small_value

        # Left side missing
        ly, lx = np.where(diff_lr == -1)
        if lx.size > 0:
            lx = sym_axis_x - lx - 1 
            for i in range(ly.shape[0]):
                changed_bins.append((lx[i],ly[i]))
            occ_map.mask[ly, lx] = False
            occ_map_binary[ly, lx] = 1
            occ_map[ly, lx] = small_value

        #### ---- Vertical symmetry (top-bottom) ---- ####
        sym_axis_y = height // 2
        top, bottom = np.split(occ_map_binary, 2, axis=0)
        top_flipped = np.flip(top, axis=0)
        diff_tb = top_flipped - bottom

        # Plot all matrix
        #fig, axs = plt.subplots(1, 5, figsize=(20, 5))
        #ims = [axs[i].imshow(arr, interpolation='none') for i, arr in enumerate([occ_map_binary, top, bottom, top_flipped, diff_tb])]
        #[fig.colorbar(im, ax=ax) for im, ax in zip(ims, axs)]
        #plt.tight_layout()
        #plt.show()

        # Bottom side missing
        by, bx = np.where(diff_tb == 1)
        if by.size > 0:
            by += sym_axis_y
            for i in range(by.shape[0]):
                changed_bins.append((bx[i],by[i]))
            occ_map.mask[by, bx] = False
            occ_map_binary[by, bx] = 1
            occ_map[by, bx] = small_value

        # Top side missing
        ty, tx = np.where(diff_tb == -1)
        if ty.size > 0:
            ty = sym_axis_y - ty - 1 
            for i in range(ty.shape[0]):
                changed_bins.append((tx[i],ty[i]))
            occ_map.mask[ty, tx] = False
            occ_map_binary[ty, tx] = 1
            occ_map[ty, tx] = small_value

        if display:

            if len(changed_bins) != 0:
                changed_bins_x = np.array([x for x, _ in changed_bins])
                changed_bins_y = np.array([y for _, y in changed_bins])

            plt.figure(figsize=(8,4))
            plt.subplot(121)
            plt.imshow(occ_map_old)
            plt.title("Original Occupancy Map")
            plt.subplot(122)
            plt.imshow(occ_map)
            if len(changed_bins) != 0:
                plt.scatter(changed_bins_x, changed_bins_y, color='red', s=130, marker='s', label="Added Bins")
            plt.title("New Occupancy Map")
            plt.legend()
            plt.suptitle("Map Border Processing to ensure symmetry", fontsize=10)
            plt.tight_layout()
            plt.show()

        return occ_map
