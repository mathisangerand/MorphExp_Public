"""Data loading and metrics for the MorphExp analysis.

Loads the per-session summary files, and computes remapping metrics (place-field
peak distance, angle, bin overlap, rate-map correlations), functional-group
overlaps and spatial population-vector correlations.
"""
import glob
import itertools
import os
from collections import Counter

import numpy as np
import scipy
import scipy.stats as stats
from skimage import transform

from utils import return_all_animals


# Functions to load/compute data

#################################################
###################   UTILS   ###################
#################################################

def return_place_cells_id_all_recordings(session_data):
    """
    Returns the cell IDs of place cells for each recording session.

    Arguments:
        session_data (dict): Dictionary containing experimental data with keys:
            - 'mobility' (list): List of mobility data for each recording.
            - 'place_cells' (list): List of lists, where each sublist contains
            dictionaries of place cell data (including 'cell_id').

    Returns:
        numpy.ndarray: Array of shape (8, X) containing the cell IDs of place
        cells in each recording, where X is the maximum number of place cells
        in any recording. Empty slots are padded with NaNs.
    """

    place_cells_count_per_recording = [] # List to store the number of place cells for each recording

    for i in range(len(session_data['mobility'])):
        place_cells_count_per_recording.append(len(session_data['place_cells'][i])) # Count place cells per recording

    # Create an array filled with NaNs to store cell IDs
    place_cell_ids_per_recording = np.full((8,max(place_cells_count_per_recording)), np.nan)

    # Populate the array with place cell IDs
    for recording_idx in range(len(session_data['mobility'])):
        place_cells = session_data['place_cells'][recording_idx ]
        for cell_idx, cell in enumerate(place_cells):
                place_cell_ids_per_recording[recording_idx, cell_idx] = cell['cell_id']

    return place_cell_ids_per_recording

def return_other_cells_id_all_recording(session_data, activity_rate_threshold=0.01):
    """
    Returns IDs of inactive cells and active non-place cells for each recording.

    Arguments:
        session_data (dict): Dictionary containing experimental data with keys:
            - 'mobility' (list)
            - 'cells' (list): List of lists, where each sublist contains
            dictionaries of cell data (including 'cell_id').
            - 'activity_rates_all' (list of lists): Activity rates per cell.
            - 'nb_cells_tot' (list): Total number of cells per recording.
        activity_rate_threshold (float, optional): Threshold to classify a
            cell as active. Defaults to 0.01.

    Returns:
        tuple:
            - numpy.ndarray: IDs of inactive cells (shape: 8 * max_nb_cells).
            - numpy.ndarray: IDs of active non-place cells (same shape).
    """

    # Get the IDs of place cells for all recordings
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(session_data)

    max_nb_cells = session_data['nb_cells_tot'][0]  # Maximum total number of cells
    inactive_cell_ids = np.full((8, max_nb_cells), np.nan)  # NaN-filled array for inactive cells
    active_non_pc_ids = np.full((8, max_nb_cells), np.nan)  # NaN-filled array for active non-place cells
    
    # Loop over all recordings
    for recording_idx in range(len(session_data['mobility'])):

        cells = session_data['cells'][recording_idx]
        cell_activity_rates = session_data['activity_rates_all'][recording_idx]

        # Loop over each cell in the recording
        for cell_idx,cell in enumerate(cells):
            
            # Only process if it's NOT a place cell
            if cell['cell_id'] not in place_cell_id_all_recordings[recording_idx]:
            
                if cell_activity_rates[cell_idx] > activity_rate_threshold: 
                    active_non_pc_ids[recording_idx, cell_idx] = cell['cell_id'] # Active non-place cell

                else:
                    inactive_cell_ids[recording_idx, cell_idx] = cell['cell_id'] # Inactive cell

    return inactive_cell_ids, active_non_pc_ids 

def return_functional_proportions_all_recordings(session_data, activity_rate_threshold=0.01):
    """
    Calculates the proportions and counts of place cells, active non-place cells,
    and inactive cells for each recording.

    Arguments:
        session_data (dict): Dictionary containing experimental data with keys:
            - 'mobility' (list)
            - 'cells' (list): List of lists, where each sublist contains
            dictionaries of cell data (including 'cell_id').
            - 'activity_rates_all' (list of lists): Activity rates per cell.
        activity_rate_threshold (float, optional): Threshold to classify a
            cell as active. Defaults to 0.01.

    Returns:
        tuple:
            - numpy.ndarray: Proportions of (place cells, active non-place cells,
            inactive cells) for each recording (shape: 8 * 3).
            - numpy.ndarray: Counts of each category for each recording (shape: 8 * 3).
    """

    # Get the IDs of place cells for all recordings
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(session_data)

    # Initialize arrays for proportions and counts
    functional_proportions = np.full((8, 3), np.nan)
    functional_counts = np.full((8, 3), np.nan)
        
    # Loop over each recording
    for recording_idx in range(len(session_data['mobility'])):

        cells = session_data['cells'][recording_idx]
        nb_cells = len(cells) # Total cells in this recording
        activity_rates_list = session_data['activity_rates_all'][recording_idx]

        # Counters for each cell category
        pc_proportion = 0
        non_pc_proportion = 0
        inactive_c_proportion = 0

        # Loop over each cell in the recording
        for k,cell in enumerate(cells):
            
            if cell['cell_id'] not in place_cell_id_all_recordings[recording_idx]:
            
                if activity_rates_list[k] > activity_rate_threshold:
                    non_pc_proportion += 1 # Active non-place cell

                else:
                    inactive_c_proportion += 1 # Inactive cell
            
            else:
                pc_proportion +=1 # Place cell
        
        # Store counts
        functional_counts[recording_idx, :] = np.array([pc_proportion, non_pc_proportion, inactive_c_proportion])
        # Store proportions relative to total cell count
        functional_proportions[recording_idx, :] = np.array([pc_proportion, non_pc_proportion, inactive_c_proportion])/nb_cells

    return functional_proportions, functional_counts

#


def return_shapes_pair_index_list(shape_id_list, nb_tot_shapes, display=False):
    """
    Generates all unique pairs of shapes from the given list and returns them,
    along with an index mapping from each shape to the pair indices it participates in.

    Args:
        shape_id_list (list of int): A list of shape identifiers (integers).
            Assumes identifiers start from 1.
        nb_tot_shapes (int): Total number of shapes in the dataset.
        display (bool, optional): If True, prints the generated shape pairs
            and index mappings. Defaults to False.

    Returns:
        tuple:
            - shape_pairs (list of tuple): A list of all unique shape pairs (2-tuples).
            - shape_pairs_index (list of list): A list where each sublist at index i contains
            the indices of `shape_pairs` in which shape `i+1` appears.
            - nb_pairs (int): The total number of unique shape pairs.
    """

    # Number of shapes in the dataset
    nb_shapes = nb_tot_shapes

    # Calculate the number of possible unique shape pairs: "n choose 2"
    nb_pairs  = int(scipy.special.binom(nb_shapes,2))

    # Generate all possible unique shape pairs from the provided shape list
    shape_pairs = list(itertools.combinations(shape_id_list, 2))

    # Initialize a list for each shape to store the indices of shape_pairs it appears in
    shape_pairs_index = [[] for k in range(nb_shapes)]

    # Loop over each pair and record its index in the mapping
    for i,pair in enumerate(shape_pairs):
        x,y = pair
        # Subtract 1 from shape IDs to convert to zero-based list indexing
        shape_pairs_index[x-1].append(i)
        shape_pairs_index[y-1].append(i)

    # Optionally display the generated pairs and index mapping
    if display:
        print("shape_pairs: ",shape_pairs)
        print("shape_pairs_index: ",shape_pairs_index)

    return shape_pairs, shape_pairs_index, nb_pairs


# the 'NEW' version is the final version and the only used.
def return_shapes_pair_index_list_NEW(shape_id_list, nb_tot_shapes, display=False, redundancy=False):
    """
    Generates all shape pairs (including self-pairs) from the given list.

    If redundancy is False, only unique combinations are included (e.g., (1,3), not (3,1)).
    If redundancy is True, all ordered pairs including reversed pairs are included (e.g., both (1,3) and (3,1)),
    and the shape_pairs_index tracks only indices where the shape is the first element in the pair.

    Args:
        shape_id_list (list of int): A list of shape identifiers (integers). Assumes identifiers start from 1.
        nb_tot_shapes (int): Total number of shapes expected.
        display (bool, optional): If True, prints the generated shape pairs and index mappings.
        redundancy (bool, optional): If True, generates all ordered pairs including reversed pairs. Defaults to False.

    Returns:
        tuple:
            - shape_pairs (list of tuple): A list of shape pairs (2-tuples), including self-pairs.
            - shape_pairs_index (list of list): For each shape index (0-based), a list of indices into
            `shape_pairs` where that shape appears. If redundancy=True, only pairs where the shape
            is the first element are indexed; otherwise, all pairs containing the shape.
            - nb_pairs (int): The total number of generated pairs.
    """

    # Total number of shapes
    nb_shapes = nb_tot_shapes

    if redundancy: # usefull if the following analysis depends on the order of the elements in each pair (ex: for functional remapping)
        # Generate all ordered pairs including reversed pairs and self-pairs
        shape_pairs = list(itertools.product(shape_id_list, repeat=2))  # all (x, y) including (y, x)
    else:
        # Generate unique pairs including self-pairs (combinations with replacement)
        shape_pairs = list(itertools.combinations_with_replacement(shape_id_list, 2))  # only unique pairs

    # Initialize list of lists to store indices of pairs for each shape
    shape_pairs_index = [[] for _ in range(nb_shapes)]

    # Populate the index mapping
    for pair_index, (x, y) in enumerate(shape_pairs):
        if redundancy:
            # Only index pairs where shape is first element (order matters)
            shape_pairs_index[x - 1].append(pair_index)  # only first element gets the index
        else:
            # Index pairs for both shapes (order does not matter)
            shape_pairs_index[x - 1].append(pair_index)
            if x != y:
                shape_pairs_index[y - 1].append(pair_index)

    if display:
        print("shape_pairs:", shape_pairs)
        print("shape_pairs_index:", shape_pairs_index)

    # Number of generated pairs
    nb_pairs = len(shape_pairs)

    return shape_pairs, shape_pairs_index, nb_pairs

#

def return_shapes_pair_element_index(shape_1,
                                    shape_2, 
                                    shape_pairs):
    """
    Returns the index of the pair (shape_1, shape_2) in the list of shape pairs.

    Args:
        shape_1 (int): The first shape identifier.
        shape_2 (int): The second shape identifier.
        shape_pairs (list of tuple): A list of shape pairs (2-tuples), typically from `return_shapes_pair_index_list`.

    Returns:
        int: The index in `shape_pairs` corresponding to the pair (min(shape_1, shape_2), max(shape_1, shape_2)).

    Raises:
        ValueError: If the specified shape pair is not found in the list.
    """

    # Ensure the pair is ordered (smallest first) to match how pairs are stored
    x = np.min([shape_1, shape_2])
    y = np.max([shape_1, shape_2])

    # Loop through all shape pairs to find the matching one
    for i,pair in enumerate(shape_pairs):
        if (x,y) == pair:
            return i

    # If pair is not found, raise an error
    raise ValueError("No pair found, check shape nums")

def return_max_nb_of_placefields_per_cell(place_cells):
    """
    Finds the maximum number of place fields for any single cell across all shapes,
    and returns the maximum number along with the corresponding shape index and cell ID.

    Args:
        place_cells (list of list of dict): A nested list where each outer list corresponds to a shape,
            and each inner element is a cell dictionary containing:
            - 'fields_map_all': list where the first element is a 2D array representing field mappings.
            - 'cell_id': identifier of the cell.

    Returns:
        tuple:
            - max_nb (int): Maximum number of place fields found for any cell.
            - shape_index (int): Index of the shape where the cell with the most fields was found.
            - cell_id (int or str): Identifier of the cell with the maximum number of place fields.
    """

    max_nb = 0              # Tracks the highest number of place fields found
    shape_index = None      # Tracks the shape index of the cell with the max fields
    cell_id = None          # Tracks the cell ID of the cell with the max fields

    # Iterate over each shape's place cells
    for i, shape_place_cells in enumerate(place_cells):
        # Iterate over each cell in the current shape
        for j, cell in enumerate(shape_place_cells):
            # Extract unique field labels from the first 2D array in fields_map_all
            values = np.unique(cell['fields_map_all'][0])
            # Number of fields is unique values minus 1 (usually zero is background)
            nb_fields = len(values) - 1

            # Update max trackers if this cell has more fields
            if nb_fields > max_nb:
                shape_index = i
                cell_id = cell["cell_id"]
                max_nb = nb_fields

    return max_nb, shape_index, cell_id

def get_cell_index_in_place_cells_list(cell_id, 
                                        recording_id, 
                                        place_cell_id_all_recordings):
    """
    Finds the index/indices of a specific cell within the `place_cell_id_all_recordings` array 
    for a given recording (shape).

    Args:
        cell_id (int or str): The identifier of the cell to search for.
        recording_id (int): The 1-based index of the recording (shape) in which to search.
        place_cell_id_all_recordings (numpy.ndarray): 2D array where each row corresponds to a 
            recording and each column corresponds to a place cell ID.

    Returns:
        numpy.ndarray or None: The index/indices (column positions) where the cell appears in 
        the specified recording's row. Returns None if the cell ID is not found.
    """

    # Check if the given cell_id is present in the specified recording's row
    if cell_id in place_cell_id_all_recordings[recording_id-1, :]:

        # np.where returns a tuple of arrays; here, we get the indices where condition is True
        index = np.where(place_cell_id_all_recordings[recording_id - 1, :] == cell_id)

        return index # return matching indices
    
    else:
        return None # if no match is found, return None

def return_analysed_sessions(root_dir, **kwargs):
    """
    Scans the root directory for animal/session subfolders and checks for the existence of
    specific INFO and PV session files. Returns the found paths.

    Args:
        root_dir (str): Path to the root directory containing animal folders.
        different_file_name_INFO (str, optional): Override for INFO filename. Defaults to 'all_info_session.npy'.
        different_file_name_PV (str, optional): Override for PV filename. Defaults to 'all_pv_session.npy'.

    Returns:
        tuple:
            - sessions_info_paths_checked (list of str): Paths to found INFO session files.
            - sessions_pv_paths_checked (list of str): Paths to found PV session files.
    """

    # Get filenames from kwargs or set defaults
    different_file_name_INFO = kwargs.get("different_file_name_INFO", None) # for info_session
    if different_file_name_INFO is not None:
        if isinstance(different_file_name_INFO, str):
            session_info_file_name = different_file_name_INFO
        else:
            raise ValueError(f"different_file_name must be a 'str' and not {type(different_file_name_INFO)}")
    else:
        session_info_file_name = 'all_info_session.npy'
    #
    different_file_name_PV = kwargs.get("different_file_name_PV", None) # for pv_session
    if different_file_name_PV is not None:
        if isinstance(different_file_name_PV, str):
            session_PV_file_name = different_file_name_PV
        else:
            raise ValueError(f"different_file_name must be a 'str' and not {type(different_file_name_PV)}")
    else:
        session_PV_file_name = 'all_pv_session.npy'
    
    animal_path_list = glob.glob(os.path.join(root_dir, "*DON*"))
    animal_id_list = [os.path.split(animal_id)[1] for animal_id in animal_path_list]
    session_id_list = []

    #
    sessions_info_paths_checked = []
    sessions_names_checked = []

    for i,animal_id in enumerate(animal_id_list):
        # Get all session directories for this animal
        session_path_list = glob.glob(os.path.join(root_dir, animal_id, "*"))
        session_id_list.append([os.path.split(session_id)[1] for session_id in session_path_list])
        for session_id in session_id_list[-1]:  # loop over the current animal's sessions
            all_info_session_fname = os.path.join(root_dir,animal_id,session_id, session_info_file_name)
            if os.path.isfile(all_info_session_fname): # check if file exists
                sessions_info_paths_checked.append(all_info_session_fname) # add valid file path
                sessions_names_checked.append(animal_id+' | '+session_id) # add session name for reporting

    # Print all found 'info' session files
    if len(sessions_info_paths_checked) != 0:
        print(f"# of 'All Info' session data found: {len(sessions_info_paths_checked)} \u2193")
        for path in sessions_info_paths_checked:
            print(path)
    else:
        print(f"NO data found")

    #
    sessions_pv_paths_checked = []
    sessions_names_checked = []

    for i,animal_id in enumerate(animal_id_list):
        # Get all session directories for this animal
        session_path_list = glob.glob(os.path.join(root_dir, animal_id, "*"))
        session_id_list.append([os.path.split(session_id)[1] for session_id in session_path_list])
        for session_id in session_id_list[-1]: # loop over the current animal's sessions
            all_info_session_fname = os.path.join(root_dir,animal_id,session_id, session_PV_file_name)
            if os.path.isfile(all_info_session_fname): # check if PV file exists
                sessions_pv_paths_checked.append(all_info_session_fname)  # add valid PV file path
                sessions_names_checked.append(animal_id+' | '+session_id)  # add session name for reporting
    
    # Print all found 'PV' session files
    if len(sessions_pv_paths_checked) != 0:
        print(f"# of 'All PV' session data found: {len(sessions_pv_paths_checked)} \u2193")
        for path in sessions_pv_paths_checked:
            print(path)
    else:
        print(f"NO data found")


    return sessions_info_paths_checked, sessions_pv_paths_checked

######################################################################################################################################################################################################
######################################################################################################################################################################################################
######################################################################################################################################################################################################

#################################################
## FUNCTIONS TO COMPUTE PEAK COORDS COMPARISON ##
#################################################

def compute_peak_coords_distance(
                                cell_id, 
                                recording_id_1, 
                                recording_id_2, 
                                place_field_peaks_coords, 
                                place_cell_id_all_recordings, 
                                max_nb_place_fields
                                ):
    """
    Computes the pairwise absolute distance between the peak coordinates of place fields 
    for a given cell across two different recordings.

    Args:
        cell_id (int or str): Identifier of the place cell.
        recording_id_1 (int): Index (1-based) of the first recording/session.
        recording_id_2 (int): Index (1-based) of the second recording/session.
        place_field_peaks_coords (list of list of arrays): Nested list where each outer list 
            corresponds to a recording, and each inner list contains arrays of peak coordinates 
            for each place cell.
        place_cell_id_all_recordings (list): Flattened list of all cell IDs for all recordings, 
            used to identify the index of the cell in each recording.
        max_nb_place_fields (int): Maximum number of place fields per cell. Used to define 
            the shape of the distance matrix.

    Returns:
        np.ndarray: A matrix of shape (max_nb_place_fields, max_nb_place_fields) filled with 
        the absolute distances between each pair of peak coordinates for the cell across the 
        two recordings. Entries are NaN where no valid comparison exists.
    """
    # Utils:
    #values, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    #nb_shapes_where_cell_is_place_cell = counts[np.where(values == cell_id)]

    distance_matrix = np.full((max_nb_place_fields,max_nb_place_fields), np.nan)

    index_1 = get_cell_index_in_place_cells_list(cell_id, recording_id_1, place_cell_id_all_recordings)
    index_2 = get_cell_index_in_place_cells_list(cell_id, recording_id_2, place_cell_id_all_recordings)

    if index_1 is not None and index_2 is not None:

        peak_coords_1 = place_field_peaks_coords[recording_id_1-1][index_1[0][0]]
        peak_coords_2 = place_field_peaks_coords[recording_id_2-1][index_2[0][0]]

        for i,peak_1 in enumerate(peak_coords_1):
            for j,peak_2 in enumerate(peak_coords_2):

                distance_matrix[i,j] = np.linalg.norm(np.array(peak_1) - np.array(peak_2))

        return distance_matrix

    else:

        return distance_matrix

def compute_distance_full_matrix(session_id, data, display=False):
    """
    Computes a full 4D distance matrix of peak coordinate distances for all place cells 
    across all pairwise combinations of recordings in a session.

    Args:
        root_dir (str): Root directory path containing session data.
        animal_id (str): Identifier for the animal.
        session_id (str): Identifier for the session (e.g., 'P1' or 'T6').
        display (bool, optional): If True, prints the number of place cells found. Defaults to False.

    Returns:
        np.ndarray: A 4D matrix of shape 
            (number of unique place cells, number of recording pairs, 
            max number of fields per cell, max number of fields per cell), 
            containing pairwise absolute distances of peak coordinates.
            NaN values are for padding (having homogenous dims)
    """
    # Define recordings list
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    """
    # Load data
    data_file = np.load(os.path.join(root_dir, animal_id, session_id, 'all_info_session.npy'), allow_pickle=True)
    data = data_file[0] 
    """
    place_cells = data['place_cells']
    place_field_peaks_coords = data['place_field_peaks_coords']
    

    # Load place cells id
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # Load shapes infos
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # nb of different cells that are place cells in at least 1 one of the recordings
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))
    max_nb_place_fields, _, _ = return_max_nb_of_placefields_per_cell(place_cells) 
    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # Create output matrix
    distance_matrix_shape = (nb_tot_place_cells, nb_pairs, max_nb_place_fields, max_nb_place_fields)
    if display:
        print("distance_matrix_shape: ",distance_matrix_shape)
    distance_matrix = np.full(distance_matrix_shape, np.nan)  

    # Distance Computation Loops
    for i, cell_id in enumerate(cell_id_list):

        for j, pair in enumerate(shape_pairs):

            shape_1 = pair[0]
            shape_2 = pair[1]

            distance_matrix[i, j, :, :] = compute_peak_coords_distance(cell_id, shape_1, shape_2, place_field_peaks_coords, place_cell_id_all_recordings, max_nb_place_fields)

    return distance_matrix


# SHUFFLE 
def compute_distance_full_matrix_SHUFFLE(session_id, data, nb_shuffle=3, display=True):
    """
    Compute full distance matrices between place field peak coordinates,
    after shuffling the coordinates within each recording.

    Parameters
    ----------
    session_id : str
        Identifier of the session (e.g., 'P1' or 'T6').
    data : dict
        Dictionary containing:
            - 'place_cells': lists (1 list for per recording) of place cells
            - 'place_field_peaks_coords': peak coordinates per recording
    nb_shuffle : int, optional
        Number of random shuffles to perform (default = 3).
    display : bool, optional
        Whether to print summary info (default = True).

    Returns
    -------
    distance_matrix : np.ndarray
        4D array with shape
        (nb_place_cells * nb_shuffle, nb_shape_pairs, max_nb_fields, max_nb_fields).
        Stores distance matrices for all shuffled iterations.
    """

    # Define recordings list
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    # Extract place cell data
    place_cells = data['place_cells']
    place_field_peaks_coords = data['place_field_peaks_coords']

    # Get all place cell IDs across recordings
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # Get unique cells (appearing at least once in session)
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # number of unique place cells

    # Build all shape pairs (combinations of recordings)
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))

    # Build all shape pairs (combinations of recordings)
    max_nb_place_fields, _, _ = return_max_nb_of_placefields_per_cell(place_cells) 

    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # Define output matrix shape:
    #   (nb_cells * nb_shuffles, nb_pairs, max_fields, max_fields)
    distance_matrix_shape = (
                                nb_tot_place_cells * nb_shuffle, 
                                nb_pairs, 
                                max_nb_place_fields, 
                                max_nb_place_fields
                                )
    if display:
        print("distance_matrix_shape: ",distance_matrix_shape, nb_tot_place_cells * nb_shuffle, nb_shuffle)

    # Initialize with NaNs (since some entries may remain empty)
    distance_matrix = np.full(distance_matrix_shape, np.nan)  

    # ---- Main Loop over shuffles ----
    for e in range(nb_shuffle):

        # Copy the peak coordinates so shuffling does not affect original data
        place_field_peaks_coords_copy = place_field_peaks_coords.copy()

        # Shuffle peak coords independently in each recording
        for lst in place_field_peaks_coords_copy:
            np.random.shuffle(lst)

        # ---- Loop over cells ----
        for i, cell_id in enumerate(cell_id_list):

            # ---- Loop over shape pairs ----
            for j, pair in enumerate(shape_pairs):

                shape_1 = pair[0]
                shape_2 = pair[1]

                # Compute distance matrix between peak coords of the same cell
                # across the two shapes (recordings)
                distance_matrix[i + e*nb_tot_place_cells, j, :, :] = compute_peak_coords_distance(
                                                                                                    cell_id, 
                                                                                                    shape_1, 
                                                                                                    shape_2, 
                                                                                                    place_field_peaks_coords_copy, 
                                                                                                    place_cell_id_all_recordings, 
                                                                                                    max_nb_place_fields
                                                                                                    )

    return distance_matrix

####################################################
# FUNCTIONS TO COMPUTE PEAK ANGLE SHIFT COMPARISON #
####################################################

def compute_peak_coords_angle(cell_id, 
                                recording_id_1, 
                                recording_id_2, 
                                place_field_peaks_coords, 
                                place_cell_id_all_recordings, 
                                max_nb_place_fields):

    """
    Compute the angle differences between all place field peaks of a given cell
    across two recordings. Returns a matrix of angles (in degrees) between each
    pair of peaks from the two recordings.

    Args:
        cell_id (int or str): Identifier of the cell to analyze.
        recording_id_1 (int): First recording (shape) index.
        recording_id_2 (int): Second recording (shape) index.
        place_field_peaks_coords (list of list of array): Nested list with peak coordinates per cell per recording.
        place_cell_id_all_recordings (np.ndarray): Array of cell IDs per recording.
        max_nb_place_fields (int): Maximum number of place fields for any cell, used to initialize the output.

    Returns:
        np.ndarray: A matrix of shape (max_nb_place_fields, max_nb_place_fields) containing
                    the absolute angle (degrees) between each peak in recording 1 and each peak in recording 2.
                    Entries remain NaN if no corresponding peaks exist.
    """

    # Utils:
    #values, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    #nb_shapes_where_cell_is_place_cell = counts[np.where(values == cell_id)]

    # Initialize output matrix with NaNs
    angle_matrix = np.full((max_nb_place_fields,max_nb_place_fields), np.nan)

    # Get the indices of the cell in each recording's place_cells list
    index_1 = get_cell_index_in_place_cells_list(cell_id, recording_id_1, place_cell_id_all_recordings)
    index_2 = get_cell_index_in_place_cells_list(cell_id, recording_id_2, place_cell_id_all_recordings)

    # Proceed only if the cell exists in both recordings
    if index_1 is not None and index_2 is not None:

        # Extract peak coordinates for the cell in both recordings
        peak_coords_1 = place_field_peaks_coords[recording_id_1-1][index_1[0][0]]
        peak_coords_2 = place_field_peaks_coords[recording_id_2-1][index_2[0][0]]

        # Compute angles between each combination of peaks
        for i,peak_1 in enumerate(peak_coords_1):
            for j,peak_2 in enumerate(peak_coords_2):

                peak_1 = np.array(peak_1)
                peak_2 = np.array(peak_2)
                #print(peak_1.shape, peak_2.shape)

                # Difference vector between the two peaks
                peak_diff = peak_1 - peak_2
                #print(peak_diff.shape)

                # Compute angle in radians relative to vertical axis
                theta_rad = np.arctan2(peak_diff[0],peak_diff[1]) # x first, y second

                # Convert angle to degrees
                theta_deg = np.degrees(theta_rad) 

                # Store absolute angle in matrix
                angle_matrix[i,j] = np.abs(theta_deg)
        
        return angle_matrix

    else:

        # If the cell is missing in either recording, return the NaN matrix
        return angle_matrix

def compute_angle_full_matrix(session_id, data, display=False):
    """
    Compute a full matrix of angles between place field peaks for all cells
    across all pairs of recordings (shapes) in a session.

    Args:
        session_id (str): Identifier of the session ('P1' or 'T6').
        data (dict): Session data containing:
            - 'place_cells': lists (1 list for per recording) of place cells
            - 'place_field_peaks_coords': peak coordinates per recording
        display (bool, optional): If True, prints info about cells and matrix shapes.

    Returns:
        np.ndarray: 4D array with shape
                    (nb_tot_place_cells, nb_pairs, max_nb_place_fields, max_nb_place_fields),
                    containing angles (degrees) between peaks of each cell across all shape pairs.
                    Entries are NaN if no peaks exist for the cell in a recording.
    """

    # ---- Define recordings list depending on session ----
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    
    # Load data
    #data_file = np.load(os.path.join(root_dir, animal_id, session_id, 'all_info_session.npy'), allow_pickle=True)
    #data = data_file[0] 

    # ---- Extract data from session dictionary ----
    place_cells = data['place_cells']
    place_field_peaks_coords = data['place_field_peaks_coords']
    
    # ---- Get all place cell IDs across recordings ----
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # ---- Compute unique cells and basic parameters ----
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # total unique place cells
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))
    max_nb_place_fields, _, _ = return_max_nb_of_placefields_per_cell(place_cells) 
    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # ---- Initialize output angle matrix ----
    angle_matrix_shape = (nb_tot_place_cells, nb_pairs, max_nb_place_fields, max_nb_place_fields)
    if display:
        print("angle_matrix_shape: ",angle_matrix_shape)
    angle_matrix = np.full(angle_matrix_shape, np.nan)  

    # ---- Compute angles for each cell across all shape pairs ----
    for i, cell_id in enumerate(cell_id_list):

        for j,pair in enumerate(shape_pairs):

            shape_1 = pair[0]
            shape_2 = pair[1]

            # Compute angle matrix for this cell and this pair of shapes
            angle_matrix[i, j, :, :] = compute_peak_coords_angle(cell_id, shape_1, shape_2, place_field_peaks_coords, place_cell_id_all_recordings, max_nb_place_fields)

    return angle_matrix

# SHUFFLE
def compute_angle_full_matrix_SHUFFLE(session_id, data, nb_shuffle=10, display=False):
    """
    Compute full matrices of angles between place field peaks for all cells
    across all pairs of recordings, with shuffled peak coordinates.
    Each shuffle creates a new set of peak coordinates for randomization.

    Args:
        session_id (str): Identifier of the session (e.g., 'P1' or 'T6').
        data (dict): Session data containing:
            - 'place_cells': lists (1 list for per recording) of place cells
            - 'place_field_peaks_coords': peak coordinates per recording
        nb_shuffle (int, optional): Number of shuffles to perform (default = 10)
        display (bool, optional): If True, prints info about cells and matrix shapes.

    Returns:
        np.ndarray: 4D array with shape
                    (nb_tot_place_cells * nb_shuffle, nb_pairs, max_nb_place_fields, max_nb_place_fields),
                    containing angles (degrees) between peaks of each cell across all shape pairs.
                    Entries are NaN if no peaks exist for the cell in a recording.
    """

    # ---- Define recordings list depending on session ----
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    # ---- Extract place cell data and peak coordinates ----
    place_cells = data['place_cells']
    place_field_peaks_coords = data['place_field_peaks_coords']
    
    # ---- Get all place cell IDs across recordings ----
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # ---- Compute unique cells and basic parameters ----
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # nb of different cells that are place cells in at least 1 one of the recordings
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))
    max_nb_place_fields, _, _ = return_max_nb_of_placefields_per_cell(place_cells) 
    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # ---- Initialize output angle matrix ----
    angle_matrix_shape = (
                                nb_tot_place_cells * nb_shuffle, 
                                nb_pairs, 
                                max_nb_place_fields, 
                                max_nb_place_fields
                                )
    if display:
        print("angle_matrix_shape: ",angle_matrix_shape)
    angle_matrix = np.full(angle_matrix_shape, np.nan) 

    # ---- Main Loop: iterate over number of shuffles ----
    for e in range(nb_shuffle):

        # Make a copy of peak coordinates to shuffle without altering the original data
        place_field_peaks_coords_copy = place_field_peaks_coords.copy()

        # Shuffle peak coordinates independently in each recording
        for list in place_field_peaks_coords_copy:
            np.random.shuffle(list)

        # ---- Loop over all cells ----
        for i, cell_id in enumerate(cell_id_list):

            # ---- Loop over all shape pairs ----
            for j, pair in enumerate(shape_pairs):

                shape_1 = pair[0]
                shape_2 = pair[1]

                # Compute angle matrix for this cell and shape pair using shuffled coordinates
                angle_matrix[i + e*nb_tot_place_cells, j, :, :] = compute_peak_coords_angle(
                                                                                                    cell_id, 
                                                                                                    shape_1, 
                                                                                                    shape_2, 
                                                                                                    place_field_peaks_coords_copy, 
                                                                                                    place_cell_id_all_recordings, 
                                                                                                    max_nb_place_fields
                                                                                                    ) 

    return angle_matrix

##################################################
# FUNCTIONS TO COMPUTE FIELDS OVERLAP COMPARISON #
##################################################

def compute_fields_bins_overlap(cell_id, 
                                recording_id_1, 
                                recording_id_2, 
                                place_fields_bins, 
                                place_cell_id_all_recordings, 
                                max_nb_place_fields):
    """
    Compute the overlap of place field bins between two recordings for a given cell.
    Returns a matrix where each element [i, j] contains the number of overlapping bins
    between the i-th place field in recording 1 and the j-th place field in recording 2.

    Args:
        cell_id (int or str): Identifier of the cell to analyze.
        recording_id_1 (int): First recording (shape) index.
        recording_id_2 (int): Second recording (shape) index.
        place_fields_bins (list of list of arrays): Nested list of bin indices for each cell per recording.
        place_cell_id_all_recordings (np.ndarray): Array of cell IDs per recording.
        max_nb_place_fields (int): Maximum number of place fields for any cell, used to initialize the output.

    Returns:
        np.ndarray: Matrix of shape (max_nb_place_fields, max_nb_place_fields) containing
                    the number of overlapping bins for each pair of place fields.
                    Entries remain NaN if the cell is not present in a recording.
    """
    
    # Utils:
    #values, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    #nb_shapes_where_cell_is_place_cell = counts[np.where(values == cell_id)]

    # Initialize the overlap matrix with NaNs
    bins_overlap_matrix = np.full((max_nb_place_fields,max_nb_place_fields), np.nan)
    #print("max nb fields = ",max_nb_place_fields)

    # Get the indices of the cell in each recording's place_cells list
    index_1 = get_cell_index_in_place_cells_list(cell_id, recording_id_1, place_cell_id_all_recordings)
    index_2 = get_cell_index_in_place_cells_list(cell_id, recording_id_2, place_cell_id_all_recordings)

    # Proceed only if the cell exists in both recordings
    if index_1 is not None and index_2 is not None:

        # Extract bin indices for all place fields of the cell in both recordings
        fields_bins_1 = place_fields_bins[recording_id_1-1][index_1[0][0]]
        fields_bins_2 = place_fields_bins[recording_id_2-1][index_2[0][0]]
        #print("fields_bins_1: ",fields_bins_1)
        #print("fields_bins_2: ",fields_bins_2,"\n")

        # Compute overlap for every combination of place fields between the two recordings
        for i,bins_1 in enumerate(fields_bins_1):
            for j,bins_2 in enumerate(fields_bins_2):

                # Count the number of shared bins between these two place fields
                bins_overlap_matrix[i,j] = len(np.intersect1d(bins_1, bins_2))
                #print(bins_1,bins_2,"\n",len(np.intersect1d(bins_1, bins_2)),"\n\n")
        
        return bins_overlap_matrix

    else:

        # If the cell is missing in either recording, return the NaN matrix
        return bins_overlap_matrix

def compute_overlap_bins_full_matrix(session_id, data, display=False):
    """
    Compute full 4D matrix of place field bin overlaps for all cells
    across all pairs of recordings in a session.

    Args:
        session_id (str): Session identifier (e.g., 'P1' or 'T6').
        data (dict): Session data containing:
            - 'place_cells': lists (1 list for per recording) of place cells
            - 'place_fields_bins': list of bin indices for each place field per cell per recording
        display (bool, optional): If True, prints info about number of cells and matrix shape.

    Returns:
        np.ndarray: 4D array with shape 
                    (nb_tot_place_cells, nb_pairs, max_nb_place_fields, max_nb_place_fields)
                    containing the number of overlapping bins for each place field pair.
                    NaNs remain where cells or fields are missing.
    """

    # ---- Define recordings list depending on session ----
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]
    
    # Load data
    #data_file = np.load(os.path.join(root_dir, animal_id, session_id, 'all_info_session.npy'), allow_pickle=True)
    #data = data_file[0] 
    
    # ---- Extract place cell data and place field bins ----
    place_cells = data['place_cells']
    place_fields_bins = data['place_fields_bins']
    
    # ---- Get all place cell IDs across recordings ----
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # ---- Compute unique cells and basic parameters ----
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list)  # total number of unique place cells

    # Generate all shape pairs (including self-pairs)
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))

    # Determine maximum number of place fields any cell has
    max_nb_place_fields, _, _ = return_max_nb_of_placefields_per_cell(place_cells) 
    
    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # ---- Initialize output overlap matrix ----
    bins_overlap_matrix_shape = (nb_tot_place_cells, nb_pairs, max_nb_place_fields, max_nb_place_fields)
    if display:
        print("bins_overlap_matrix_shape: ",bins_overlap_matrix_shape)
    bins_overlap_matrix = np.full(bins_overlap_matrix_shape, np.nan)  

    # ---- Loop over all cells ----
    for i, cell_id in enumerate(cell_id_list):

        # ---- Loop over all shape pairs ----
        for j,pair in enumerate(shape_pairs):

            shape_1 = pair[0]
            shape_2 = pair[1]

            # Compute overlap matrix for this cell and shape pair
            bins_overlap_matrix[i, j, :, :] = compute_fields_bins_overlap(cell_id, shape_1, shape_2, place_fields_bins, place_cell_id_all_recordings, max_nb_place_fields)

    return bins_overlap_matrix

# SHUFFLE
def compute_overlap_bins_full_matrix_SHUFFLE(session_id, data, nb_shuffle=10, display=False):
    """
    Compute full 4D matrix of place field bin overlaps with shuffling.
    Performs multiple random shuffles of the place fields for statistical comparison.

    Args:
        session_id (str): Session identifier (e.g., 'P1' or 'T6').
        data (dict): Session data containing:
            - 'place_cells': info about place cells
            - 'place_fields_bins': list of bin indices for each place field per cell per recording
        nb_shuffle (int): Number of shuffle iterations.
        display (bool): If True, prints information about matrix shape and cell counts.

    Returns:
        np.ndarray: 4D array of shape 
                    (nb_tot_place_cells * nb_shuffle, nb_pairs, max_nb_place_fields, max_nb_place_fields)
                    containing number of overlapping bins for each cell, shape pair, and shuffle.
    """
    
    # ---- Define recordings list depending on session ----
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    # ---- Extract place cell data and place field bins ----
    place_cells = data['place_cells']
    place_fields_bins = data['place_fields_bins']

    # ---- Get all place cell IDs across recordings ----
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # ---- Compute unique cells and basic parameters ----
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # nb of different cells that are place cells in at least 1 one of the recordings

    # Generate all shape pairs (including self-pairs)
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))

    # Determine maximum number of place fields any cell has
    max_nb_place_fields, _, _ = return_max_nb_of_placefields_per_cell(place_cells) 
    
    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # ---- Initialize output overlap matrix for all shuffles ----
    bins_overlap_matrix_shape = (
                                nb_tot_place_cells * nb_shuffle, 
                                nb_pairs, 
                                max_nb_place_fields, 
                                max_nb_place_fields
                                )
    if display:
        print("bins_overlap_matrix_shape: ",bins_overlap_matrix_shape)
    bins_overlap_matrix = np.full(bins_overlap_matrix_shape, np.nan)  

    # ---- Loop over shuffle iterations ----
    for e in range(nb_shuffle):

        # Make a copy to shuffle without affecting original data
        place_fields_bins_copy = place_fields_bins.copy()

        # Shuffle the place fields independently for each recordin
        for lst in place_fields_bins_copy:
            np.random.shuffle(lst)

        # ---- Loop over all cells ----
        for i, cell_id in enumerate(cell_id_list):

            # ---- Loop over all shape pairs ----
            for j, pair in enumerate(shape_pairs):

                shape_1 = pair[0]
                shape_2 = pair[1]

                # Compute overlap for this cell and shape pair in this shuffle
                bins_overlap_matrix[i + e*nb_tot_place_cells, j, :, :] = compute_fields_bins_overlap(
                                                                                                        cell_id, 
                                                                                                        shape_1, 
                                                                                                        shape_2, 
                                                                                                        place_fields_bins_copy, 
                                                                                                        place_cell_id_all_recordings, 
                                                                                                        max_nb_place_fields
                                                                                                        )

    return bins_overlap_matrix

###################################################
# FUNCTIONS TO COMPUTE FIELDS PEARSON CORRELATION #
###################################################

def return_place_field_restricted(cell):
    """
    Restrict a cell's firing rate map to individual place fields.

    Args:
        cell (dict): Dictionary for a single place cell containing:
            - 'rms_all': list/array with full firing rate map
            - 'fields_map_all': list/array with field labels (same shape as firing map)

    Returns:
        list of np.ndarray: Each element is a restricted firing rate map for one field,
                            with firing values kept only inside that field,
                            and zeros elsewhere.
    """
    
    # Full firing rate map of the cell (2D array, e.g., spatial bins)
    full_firing_field = cell['rms_all'][0]

    # Field label map (same shape as firing field)
    # Each bin has a number: 0 = outside any field, 1 = field 1, 2 = field 2, etc.
    full_place_fields = cell['fields_map_all'][0] 

    # Get all unique field labels and their counts
    vals, counts = np.unique(full_place_fields, return_counts=True)

    # List to hold the restricted maps for each field
    fields_out_list = []

    # Loop through field labels (skip 0 because that's "outside any field")
    for k in range(1,len(vals)):
        v = vals[k]

        # Get indices (bins) that belong to this field
        field_bins = np.where(full_place_fields==v)

        # Initialize a zeroed map of same shape
        restricted_field = np.zeros(full_place_fields.shape)

        # Copy firing rates only in the bins belonging to this field
        restricted_field[field_bins] = full_firing_field[field_bins].copy()

        # Save this restricted field map
        fields_out_list.append(restricted_field)

    return fields_out_list

def compute_fields_pearson_correl(cell_id, 
                                recording_id_1, 
                                recording_id_2, 
                                place_cells, 
                                place_cell_id_all_recordings, 
                                max_nb_place_fields):
    """
    Compute pairwise Pearson correlation between restricted place fields
    of the same cell across two recordings.

    Returns:
        correl_matrix: (max_nb_place_fields, max_nb_place_fields) matrix of correlations
                        NaN if fields are missing or correlation cannot be computed
    """
    
    correl_matrix = np.full((max_nb_place_fields,max_nb_place_fields), np.nan)

    # Get cell indices in each recording
    index_1 = get_cell_index_in_place_cells_list(cell_id, recording_id_1, place_cell_id_all_recordings)
    index_2 = get_cell_index_in_place_cells_list(cell_id, recording_id_2, place_cell_id_all_recordings)

    if index_1 is not None and index_2 is not None:

        # Get restricted fields for this cell in both recordings
        restricted_fields_list_1 = return_place_field_restricted(place_cells[recording_id_1-1][index_1[0][0]]) # place_field_peaks_coords[recording_id_1-1][index_1[0][0]]
        restricted_fields_list_2 = return_place_field_restricted(place_cells[recording_id_2-1][index_2[0][0]])

        for i,field_1 in enumerate(restricted_fields_list_1):
            for j,field_2 in enumerate(restricted_fields_list_2):

                statistic, pvalue = stats.pearsonr(field_1,field_2, axis=None)
                correl_matrix[i,j] = statistic
                #plt.subplot(1,2,1)
                #plt.imshow(field_2)
                #plt.subplot(1,2,2)
                #plt.imshow(field_1)
                #plt.suptitle(statistic)
                #plt.show()
        
        return correl_matrix

    else:

        return correl_matrix

def compute_pearson_correl_matrix(session_id, data, display=False):
    """
    Compute the full Pearson correlation matrix for all place cells across all shape pairs in a session.

    Args:
        session_id (str): Identifier of the session ('P1', 'T6', etc.).
        data (dict): Session data containing 'place_cells' and other relevant info.
        display (bool): If True, print progress and shapes of matrices.

    Returns:
        np.ndarray: 4D correlation matrix with shape
                    (nb_tot_place_cells, nb_pairs, max_nb_place_fields, max_nb_place_fields)
    """
    
    # Define recordings list
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    # Load data
    #data_file = np.load(os.path.join(root_dir, animal_id, session_id, 'all_info_session.npy'), allow_pickle=True)
    #data = data_file[0] 
    
    place_cells = data['place_cells']

    # Get place cell IDs for each recording
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # Compute total number of unique place cells across recordings
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # nb of different cells that are place cells in at least 1 one of the recordings

    # Compute all unique shape pairs
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))

    # Get max number of place fields per cell
    max_nb_place_fields, _, _ = return_max_nb_of_placefields_per_cell(place_cells) 
    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # Initialize output correlation matrix with NaNs
    correl_matrix_shape = (nb_tot_place_cells, nb_pairs, max_nb_place_fields, max_nb_place_fields)
    if display:
        print("correl_matrix_shape: ",correl_matrix_shape)
    correl_matrix = np.full(correl_matrix_shape, np.nan)  

    # Compute correlations for each cell and shape pair
    for i, cell_id in enumerate(cell_id_list):

        for j,pair in enumerate(shape_pairs):

            # 
            shape_1 = pair[0]
            shape_2 = pair[1]

            correl_matrix[i, j, :, :] = compute_fields_pearson_correl(cell_id, shape_1, shape_2, place_cells, place_cell_id_all_recordings, max_nb_place_fields)

    return correl_matrix

def compute_pearson_correl_matrix_SHUFFLE(session_id, data, nb_shuffle=10, display=False):
    """
    Compute Pearson correlation matrices over multiple shuffles of place cells.
    Useful for creating a null distribution of correlations.

    Args:
        session_id (str): Session identifier ('P1', 'T6', etc.).
        data (dict): Session data containing 'place_cells' and other relevant info.
        nb_shuffle (int): Number of shuffles to perform.
        display (bool): If True, print progress and matrix shapes.

    Returns:
        np.ndarray: 4D correlation matrix of shape
                    (nb_tot_place_cells * nb_shuffle, nb_pairs, max_nb_place_fields, max_nb_place_fields)
    """

    # --- Define recording IDs based on session ---
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    place_cells = data['place_cells']

    # --- Load place cell IDs for all recordings ---
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # --- Determine unique place cells ---
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # nb of different cells that are place cells in at least 1 one of the recordings

    # --- Generate all shape pairs ---
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))

    # --- Determine maximum number of place fields across all cells ---
    max_nb_place_fields, _, _ = return_max_nb_of_placefields_per_cell(place_cells) 
    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # --- Initialize output matrix ---
    correl_matrix_shape = (
                            nb_tot_place_cells * nb_shuffle, 
                            nb_pairs, 
                            max_nb_place_fields, 
                            max_nb_place_fields
                            )
    if display:
        print("correl_matrix_shape: ",correl_matrix_shape)
    correl_matrix = np.full(correl_matrix_shape, np.nan)  

    # --- Loop over each shuffle iteration ---
    for e in range(nb_shuffle):

        # Copy the place_cells to avoid modifying original data
        place_cells_copy = place_cells.copy()

        # Shuffle the list of place fields in each recording independently
        for lst in place_cells_copy:
            np.random.shuffle(lst)

        # --- Compute correlations for each cell and shape pair ---
        for i, cell_id in enumerate(cell_id_list):

            for j, pair in enumerate(shape_pairs):

                shape_1 = pair[0]
                shape_2 = pair[1]

                correl_matrix[i + e*nb_tot_place_cells, j, :, :] = compute_fields_pearson_correl(
                                                                            cell_id, 
                                                                            shape_1, 
                                                                            shape_2, 
                                                                            place_cells_copy, 
                                                                            place_cell_id_all_recordings, 
                                                                            max_nb_place_fields
                                                                            )

    return correl_matrix

##################
# Colgin et al. Spatial Correlation (entire rate map of place cells kept instead of putting to 0 outside place fields bins)

def compute_fields_pearson_correl_Colgin(cell_id, 
                                recording_id_1, 
                                recording_id_2, 
                                place_cells, 
                                place_cell_id_all_recordings, 
                                ):
    """
    Compute the Pearson correlation coefficient between the full firing rate maps 
    of a single cell across two recordings (Colgin-style, i.e., whole-rate-map correlation).

    Args:
        cell_id (int): Identifier of the cell.
        recording_id_1 (int): First recording index (1-based).
        recording_id_2 (int): Second recording index (1-based).
        place_cells (list of list of dict): Data structure containing cells and their rate maps.
        place_cell_id_all_recordings (np.ndarray): Array mapping cells to recordings.

    Returns:
        float: Pearson correlation coefficient between the rate maps.
                Returns np.nan if the cell is not present in one of the recordings.
    """

    # --- Get the indices of the cell in each recording ---
    index_1 = get_cell_index_in_place_cells_list(cell_id, recording_id_1, place_cell_id_all_recordings)
    index_2 = get_cell_index_in_place_cells_list(cell_id, recording_id_2, place_cell_id_all_recordings)

    if index_1 is not None and index_2 is not None:
        # --- Extract the rate maps of the cell in each recording ---
        rate_map_1 = place_cells[recording_id_1-1][index_1[0][0]]['rms_all'][0] # place_field_peaks_coords[recording_id_1-1][index_1[0][0]]
        rate_map_2 = place_cells[recording_id_2-1][index_2[0][0]]['rms_all'][0]

        # --- Compute Pearson correlation across the flattened rate maps ---
        statistic, pvalue = stats.pearsonr(rate_map_1,rate_map_2, axis=None)
        
        return statistic

    else:
        # Cell not present in one of the recordings
        return np.nan

def compute_pearson_correl_matrix_Colgin(session_id, data, display=False):
    """
    Computes a matrix of Pearson correlation coefficients between all pairs of recordings 
    for each cell, using the Colgin-style full rate map correlation.

    Args:
        session_id (str): Session identifier ('P1' or 'T6').
        data (dict): Dictionary containing session data, including 'place_cells'.
        display (bool, optional): If True, prints progress and matrix shapes. Defaults to False.

    Returns:
        np.ndarray: Matrix of shape (nb_tot_place_cells, nb_pairs), where each entry is 
                    the Pearson correlation coefficient between two recordings for a given cell.
    """

    # --- Define list of recordings depending on the session ---
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    # Load data
    #data_file = np.load(os.path.join(root_dir, animal_id, session_id, 'all_info_session.npy'), allow_pickle=True)
    #data = data_file[0] 
    
    place_cells = data['place_cells']

    # --- Load place cell IDs for all recordings ---
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # --- Identify unique cells and their counts ---    
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # nb of different cells that are place cells in at least 1 one of the recordings

    # --- Generate all shape pairs (recording pairs) ---
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))
    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # --- Initialize correlation matrix ---
    correl_matrix_shape = (nb_tot_place_cells, nb_pairs)
    if display:
        print("correl_matrix_shape: ",correl_matrix_shape)
    correl_matrix = np.full(correl_matrix_shape, np.nan)  

    # --- Compute correlations for each cell and each recording pair ---
    for i, cell_id in enumerate(cell_id_list):

        for j,pair in enumerate(shape_pairs):

            shape_1 = pair[0]
            shape_2 = pair[1]

            # Compute Colgin-style Pearson correlation for the current cell & recording pair
            correl_matrix[i, j] = compute_fields_pearson_correl_Colgin(cell_id, shape_1, shape_2, place_cells, place_cell_id_all_recordings)

    return correl_matrix

def compute_pearson_correl_matrix_SHUFFLE_Colgin(session_id, data, nb_shuffle=10, display=False):
    """
    Computes shuffled Pearson correlation coefficients for each cell across all pairs of recordings 
    using Colgin-style full rate map correlation.

    Args:
        session_id (str): Session identifier ('P1' or 'T6').
        data (dict): Dictionary containing session data, including 'place_cells'.
        nb_shuffle (int, optional): Number of shuffle iterations. Defaults to 10.
        display (bool, optional): If True, prints progress and matrix shapes. Defaults to False.

    Returns:
        np.ndarray: Matrix of shape (nb_tot_place_cells * nb_shuffle, nb_pairs) with shuffled Pearson correlations.
    """

    # --- Define list of recordings based on the session ---
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    place_cells = data['place_cells']

    # --- Load place cell IDs for all recordings ---
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # --- Identify unique cells and number of recording pairs ---
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # nb of different cells that are place cells in at least 1 one of the recordings
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list))
    if display:
        print(f"# of different place cells for the whole session: {nb_tot_place_cells}") 

    # --- Initialize the shuffled correlation matrix ---
    correl_matrix_shape = (
                            nb_tot_place_cells * nb_shuffle, 
                            nb_pairs
                            )
    if display:
        print("correl_matrix_shape: ",correl_matrix_shape)
    correl_matrix = np.full(correl_matrix_shape, np.nan)  

    # --- Shuffle loop ---
    for e in range(nb_shuffle):

        # Create a copy of the place_cells list to shuffle without affecting original data
        place_cells_copy = place_cells.copy()

        # Shuffle the order of place cells in each recording
        for lst in place_cells_copy:
            np.random.shuffle(lst)

        # --- Compute correlations for each cell and each recording pair ---
        for i, cell_id in enumerate(cell_id_list):

            for j, pair in enumerate(shape_pairs):

                shape_1 = pair[0]
                shape_2 = pair[1]

                # Compute Colgin-style Pearson correlation for the shuffled data
                correl_matrix[i + e*nb_tot_place_cells, j] = compute_fields_pearson_correl_Colgin(
                                                                            cell_id, 
                                                                            shape_1, 
                                                                            shape_2, 
                                                                            place_cells_copy, 
                                                                            place_cell_id_all_recordings, 
                                                                            )

    return correl_matrix

######################################################
# FUNCTIONS TO RETURN ALL PEAK REMAPPING COMPARISONS #
######################################################

def return_remapping_stats(shape_1, shape_2, shape_pairs, distance_matrix, overlap_bins_matrix, angle_matrix, correl_matrix, display=False):
    """
    Computes statistics for a given pair of shapes across multiple metrics:
    distances between peak coords, field overlap, angular shifts, and Pearson correlations.

    Args:
        shape_1, shape_2 (int): Shape indices to compare.
        shape_pairs (list of tuples): List of all shape pairs.
        distance_matrix, overlap_bins_matrix, angle_matrix, correl_matrix (np.ndarray): 
            Full 4D matrices with shape (nb_cells, nb_pairs, max_fields, max_fields).
        display (bool): Whether to print summary statistics.

    Returns:
        tuple: For each metric, returns average per cell and standard deviation per cell.
    """

    # --- Identify the index corresponding to the (shape_1, shape_2) pair ---
    pair_index = return_shapes_pair_element_index(shape_1, shape_2, shape_pairs)

    # --- Extract the relevant slice of each matrix for this pair ---
    pair_distance_matrix = distance_matrix[:,pair_index,:,:]
    pair_overlap_bins_matrix = overlap_bins_matrix[:,pair_index,:,:]
    pair_angle_matrix = angle_matrix[:,pair_index,:,:]
    pair_correl_matrix = correl_matrix[:,pair_index,:,:]

    # --- Take only the upper triangle elements for each cell's matrix ---
    # This avoids redundant comparisons (e.g., distance(i,j) == distance(j,i))
    _, N, M = pair_distance_matrix.shape
    tri_indices = np.triu_indices(N) # np.triu_indices(N)
    pair_distance_matrix = np.array([matrix[tri_indices] for matrix in pair_distance_matrix])
    pair_overlap_bins_matrix = np.array([matrix[tri_indices] for matrix in pair_overlap_bins_matrix])
    pair_angle_matrix = np.array([matrix[tri_indices] for matrix in pair_angle_matrix])
    pair_correl_matrix = np.array([matrix[tri_indices] for matrix in pair_correl_matrix])

    # --- Compute overall mean and std across all cells ---
    mean_val_distance = np.nanmean(pair_distance_matrix)
    std_val_distance = np.nanstd(pair_distance_matrix)
    mean_val_overlap = np.nanmean(pair_overlap_bins_matrix)
    std_val_overlap = np.nanstd(pair_overlap_bins_matrix)
    mean_val_angle = np.nanmean(pair_angle_matrix)
    std_val_angle = np.nanstd(pair_angle_matrix)
    mean_val_correl = np.nanmean(pair_correl_matrix)
    std_val_correl = np.nanstd(pair_correl_matrix)

    # --- Compute per-cell averages and standard deviations ---
    average_distances = np.nanmean(pair_distance_matrix, axis=1)
    std_distances = np.nanstd(pair_distance_matrix, axis=1)
    average_overlap = np.nanmean(pair_overlap_bins_matrix, axis=1)
    std_overlap = np.nanstd(pair_overlap_bins_matrix, axis=1)
    average_angles = np.nanmean(pair_angle_matrix, axis=1)
    std_angles = np.nanstd(pair_angle_matrix, axis=1)
    average_correl = np.nanmean(pair_correl_matrix, axis=1)
    std_correl = np.nanstd(pair_correl_matrix, axis=1)

    # --- Optional: display overall stats ---
    if display:
        print("== ALL CELLS, Peak Coords Distances ==")
        print(f"Mean: {mean_val_distance:.3f}")
        print(f"Std: {std_val_distance:.3f}")
        print("== ALL CELLS, Field Overlap Bins ==")
        print(f"Mean: {mean_val_overlap:.3f}")
        print(f"Std: {std_val_overlap:.3f}")
        print("== ALL CELLS, Peak Angles Shift ==")
        print(f"Mean: {mean_val_angle:.3f}")
        print(f"Std: {std_val_angle:.3f}")
        print("== ALL CELLS, Field Pearson Correl ==")
        print(f"Mean: {mean_val_correl:.3f}")
        print(f"Std: {std_val_correl:.3f}")

    # --- Return per-cell statistics for all metrics ---
    return average_distances, std_distances, average_overlap, std_overlap, average_angles, std_angles, average_correl, std_correl

######################################################################################################################################################################################################
######################################################################################################################################################################################################
######################################################################################################################################################################################################

###############################################
# FUNCTIONS TO COMPUTE REPRESENTATIONAL DRIFT #
###############################################


def compare_list(list_1, list_2):
    """
    Compare two lists and return counts of common and unique elements.

    Args:
        list_1, list_2 (list or array-like): Lists to compare.

    Returns:
        tuple: (number of common elements, number only in list_1, number only in list_2)
    """

    # Number of elements that exist in both lists
    nb_common_elements = len(np.intersect1d(list_1, list_2))

    # Number of elements in list_1 that are not in list_2
    nb_only_in_1_elements = len(np.setdiff1d(list_1, list_2))

    # Number of elements in list_2 that are not in list_1
    nb_only_in_2_elements = len(np.setdiff1d(list_2, list_1))

    # Return counts as a tuple
    return nb_common_elements, nb_only_in_1_elements, nb_only_in_2_elements


def compute_drift_full_matrix(session_id, data, activity_rate_threshold, display=False):
    """
    Compute a full representational drift matrix across all pairs of shapes for a session,
    considering place cells, active non-place cells, and inactive cells.

    Args:
        session_id (str): Session identifier, e.g., 'P1' or 'T6'.
        data (dict): Session data containing cell info.
        activity_rate_threshold (float): Threshold to distinguish active non-place cells.
        display (bool): If True, prints matrix shapes.

    Returns:
        np.ndarray: Drift matrix of shape (nb_pairs, 3, 3) containing normalized overlaps.
    """

    # Define recordings list based on session
    if session_id == 'P1':
        recording_id_list = [k for k in range(1,9)]
    if session_id == 'T6':
        recording_id_list = [k for k in range(1,7)]

    # Get the IDs of all place cells for all recordings
    place_cell_id_all_recordings = return_place_cells_id_all_recordings(data)

    # Get the IDs of inactive cells and active non-place cells per recording
    inactive_cells_all_recordings, active_non_place_cells_all_recordings = return_other_cells_id_all_recording(data, activity_rate_threshold)

    # Count total number of unique place cells
    cell_id_list, counts = np.unique(place_cell_id_all_recordings, return_counts=True)
    nb_tot_place_cells = len(cell_id_list) # nb of different cells that are place cells in at least 1 one of the recordings

    # Get all pairs of shapes (including redundancy)
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list), redundancy=True)

    # Initialize output drift matrix: shape (nb_pairs, 3, 3)
    # 3x3 corresponds to (place cells, active non-place, inactive) vs (same categories)
    drift_matrix_shape = (nb_pairs,3,3)
    if display:
        print("distance_matrix_shape: ",drift_matrix_shape)
    drift_matrix = np.full(drift_matrix_shape, np.nan)  

    # Loop over all shape pairs
    for j,pair in enumerate(shape_pairs):

            shape_ref = pair[0]
            shape_2 = pair[1]

            # Reference lists for place cells, active non-place cells, and inactive cells
            ref_cell_id_lists = [
                                    place_cell_id_all_recordings[shape_ref-1,:], 
                                    active_non_place_cells_all_recordings[shape_ref-1,:], 
                                    inactive_cells_all_recordings[shape_ref-1,:]
                                    ]
            
            # Corresponding lists for the other shape in the pair
            other_cell_id_lists = [
                                    place_cell_id_all_recordings[shape_2-1,:], 
                                    active_non_place_cells_all_recordings[shape_2-1,:], 
                                    inactive_cells_all_recordings[shape_2-1,:]
                                    ]

            # Compute normalized overlaps for each category combination
            for k, ref_id_list in enumerate(ref_cell_id_lists):

                for l, other_id_list in enumerate(other_cell_id_lists):

                    # Number of common elements between reference and other list
                    nb_common_elements, _, _ = compare_list(ref_id_list, other_id_list)

                    # Normalize by number of valid (non-NaN) reference elements
                    drift_matrix[ j, k, l] = nb_common_elements / np.sum(~np.isnan(ref_id_list))
                
    return drift_matrix

def compute_drift_full_matrix_SHUFFLE(session_id, data, activity_rate_threshold, nb_shuffle=10, display=False):
    """
    Compute shuffled representational drift matrices across shape pairs.
    Cells are randomly reassigned to functional categories while keeping proportions fixed.

    Args:
        session_id (str): Session identifier ('P1' or 'T6').
        data (dict): Session data.
        activity_rate_threshold (float): Threshold to classify cells.
        nb_shuffle (int): Number of shuffles.
        display (bool): If True, prints debug info.

    Returns:
        np.ndarray: Drift matrix with shape (nb_shuffle, nb_pairs, 3, 3).
    """

    # Fixed number of recordings (assuming 'P1')
    recording_id_list = [k for k in range(1,9)]
    nb_shape = len(recording_id_list)
    nb_cells = data['nb_cells_tot'][0]
    cell_id_list = [k for k in range(nb_cells)]

    # Functional proportions per recording
    func_porportions, func_nb = return_functional_proportions_all_recordings(data, activity_rate_threshold)

    # Shape pairs (with redundancy)
    shape_pairs, shape_pairs_index, nb_pairs = return_shapes_pair_index_list_NEW(recording_id_list, nb_tot_shapes=len(recording_id_list), redundancy=True)

    # Initialize drift matrix
    drift_matrix_shape = (nb_shuffle,nb_pairs,3,3)
    if display:
        print("drift_matrix_SHUFFLE_shape: ",drift_matrix_shape)
    drift_matrix = np.full(drift_matrix_shape, np.nan)

    # Shuffle loop
    for e in range(nb_shuffle):

        if e%10==0:
            print('Drift shuffle: ',e)

        # Allocate lists for shuffled categories
        place_cell_id_all_recordings = [[] for k in range(nb_shape)]
        active_non_place_cells_all_recordings = [[] for k in range(nb_shape)]
        inactive_cells_all_recordings = [[] for k in range(nb_shape)]

        # Shuffle assignment per shape
        for i in range(nb_shape):

            nb_pc = int(func_nb[i,0])
            nb_non_pc = int(func_nb[i,1])
            nb_inactive_c = int(func_nb[i,2])

            cell_id_list_shuffled = cell_id_list.copy()
            np.random.shuffle(cell_id_list_shuffled)

            place_cell_id_all_recordings[i] = cell_id_list_shuffled[:nb_pc].copy()
            active_non_place_cells_all_recordings[i] = cell_id_list_shuffled[nb_pc:nb_pc+nb_non_pc].copy()
            inactive_cells_all_recordings[i] = cell_id_list_shuffled[nb_pc+nb_non_pc:nb_pc+nb_non_pc+nb_inactive_c].copy()

            # Safety check
            if len(place_cell_id_all_recordings[i])+len(active_non_place_cells_all_recordings[i])+len(inactive_cells_all_recordings[i]) != len(cell_id_list):
                raise ValueError(f"LEN LISTS \nlen_cell:{len(cell_id_list)}\n{len(place_cell_id_all_recordings[i])} + {len(active_non_place_cells_all_recordings[i])} + {len(inactive_cells_all_recordings[i])}")    

        # Drift computation
        for j,pair in enumerate(shape_pairs):

            shape_ref = pair[0]
            shape_2 = pair[1]

            ref_cell_id_lists = [
                                    place_cell_id_all_recordings[shape_ref-1], 
                                    active_non_place_cells_all_recordings[shape_ref-1], 
                                    inactive_cells_all_recordings[shape_ref-1]
                                    ]
            other_cell_id_lists = [
                                    place_cell_id_all_recordings[shape_2-1], 
                                    active_non_place_cells_all_recordings[shape_2-1], 
                                    inactive_cells_all_recordings[shape_2-1]
                                    ]

            for k, ref_id_list in enumerate(ref_cell_id_lists):

                for l, other_id_list in enumerate(other_cell_id_lists):

                    nb_common_elements, _, _ = compare_list(ref_id_list, other_id_list)

                    # Normalize by number of reference elements
                    drift_matrix[e, j, k, l] = nb_common_elements / np.sum(~np.isnan(ref_id_list))

    return drift_matrix

######################################################################################################################################################################################################
######################################################################################################################################################################################################
######################################################################################################################################################################################################

###########################################
# FUNCTIONS TO COMPUTE POPULATION VECTORS #
###########################################

def compute_population_vector(data):
    """
    Build a population vector (PV) map across all shapes and cells.
    
    Args:
        data (dict): Session data, must contain 'cells', 'mobility', 'nb_cells_tot'.
    
    Returns:
        np.ndarray: PV map with shape (nb_shapes, height, width, nb_cells).
    """

    nb_shape = len(data['mobility'])
    nb_cells = data['nb_cells_tot'][0]

    # Initialize with NaNs instead of zeros
    pv_map = np.zeros((nb_shape, 16, 16, nb_cells))

    for i in range(nb_shape):

        cells = data['cells'][i] 

        for j, cell in enumerate(cells):

            pv_map[i,:,:,j] = cell['rms_all'][0]

    return pv_map

def compute_correl_pv(shape_1, shape_2, pv_map, locs_type = 'square_transformed'):
    """
    Compute population vector correlations between two shapes.
    
    Args:
        shape_1 (int): First shape index (1-based).
        shape_2 (int): Second shape index (1-based).
        pv_map (np.ndarray): PV map, shape (n_shapes, h, w, n_cells).
        locs_type (str): 'square_transformed' (default) removes empty bins on edges.
    
    Returns:
        tuple: (correl_map, correl_tot, correl_mean, correl_median, correl_std)
    """

    pv_1 = pv_map[shape_1-1,:,:,:].copy()
    pv_2 = pv_map[shape_2-1,:,:,:].copy()

    correl_map = np.zeros((16,16))
    correl_tot = 0

    for i in range(16):
        for j in range(16):
            
            r_pearson, p_value = stats.pearsonr(pv_1[i,j,:], pv_2[i,j,:])
            correl_map[i,j] = r_pearson
            correl_tot += r_pearson

    # Optionally remove outer bins
    if locs_type == 'square_transformed':
        correl_map = correl_map[1:15,1:15].copy() # remove bins that are always empty since animal doesn't reach them with ST locs.
    else: # absolute locs -> no map cutting
        correl_map = correl_map

    correl_mean = np.mean(correl_map.flatten())
    correl_median = np.median(correl_map.flatten())
    correl_std = np.std(correl_map.flatten())

    return correl_map, correl_tot, correl_mean, correl_median, correl_std


######################
# COMPUTE PV SHUFFLE #
######################

def compute_PV_SHUFFLE(data, nb_shuffle=10, display=False):
    """
    Generate shuffled PV maps by randomizing cell identities while preserving spatial structure.
    
    Args:
        data (dict): Contains 'pv_maps' with shape (n_shapes, 16, 16, n_cells).
        nb_shuffle (int): Number of shuffles.
        display (bool): Print debug info.

    Returns:
        np.ndarray: Shuffled PV maps of shape (nb_shuffle, n_shapes, 16, 16, n_cells).
    """

    pv_maps = data['pv_maps'] # 8, 16, 16, nb_cells
    nb_shapes, nb_bins, _, nb_cells = pv_maps.shape

    # Create output matrix
    pv_maps_SHUFFLE_shape = (nb_shuffle, nb_shapes, nb_bins, nb_bins, nb_cells)
    if display:
        print("pv_maps_SHUFFLE_shape: ",pv_maps_SHUFFLE_shape)
    pv_maps_SHUFFLE = np.full(pv_maps_SHUFFLE_shape, np.nan)

    # Loop over the # of shuffle
    for e in range(nb_shuffle):

        if e%10==0:
            print('PV Maps Shuffle: ',e)

        # Shuffle Cells in PV Maps
        for i in range(nb_shapes):

            # Load PV Map
            pv_map_1_shape = pv_maps[i,:,:,:]

            # Shuffle
            idx = np.random.rand(*pv_map_1_shape.shape).argsort(axis=2)
            pv_map_shuffled = np.take_along_axis(pv_map_1_shape, idx, axis=2)

            pv_maps_SHUFFLE[e,i,:,:,:] = pv_map_shuffled.copy()

    return pv_maps_SHUFFLE

def compute_PV_Cross_SHUFFLE(data, pv_maps_SHUFFLE, nb_shuffle=10, display=False, **kwargs):
    """
    Compute population vector (PV) cross-correlation maps on shuffled data.

    This function generates a null distribution of PV cross-correlations by using 
    previously shuffled PV maps. For each shuffle, each reference shape is compared 
    to all shapes, and the cross-correlation is computed across different spatial 
    displacements of the PV maps.

    Parameters
    ----------
    data : dict
        Dictionary containing experimental data. Must include 'pv_maps' of shape 
        (nb_shapes, 16, 16, nb_cells).
    pv_maps_SHUFFLE : ndarray
        Shuffled PV maps of shape (nb_shuffle, nb_shapes, 16, 16, nb_cells), 
        typically obtained from `compute_PV_SHUFFLE`.
    nb_shuffle : int, optional (default=10)
        Number of shuffles.
    display : bool, optional (default=False)
        If True, prints progress and output array shapes.
    **kwargs :
        Additional parameters:
            - ref_shape_pv_correl_list (list of int): list of reference shapes 
                (1-based indices). If not provided, all shapes are used.
            - max_displacement_pv_correl (int): maximum translation (in bins) 
                applied in both x and y directions when computing cross-correlation. 
                Default is 16.

    Returns
    -------
    pv_all_cross_correls_SHUFFLE : ndarray
        Array of shape (nb_shuffle, nb_ref_shapes, nb_shapes, 2*max_displacement+1, 2*max_displacement+1).
        Each entry is the mean cross-correlation value for a given shuffle, 
        reference shape, comparison shape, and displacement.

    Notes
    -----
    - The cross-correlation is computed by displacing one PV map relative to the 
        reference map using 2D translations. For each displacement, Pearson correlations 
        are computed across all non-empty spatial bins, and the mean correlation is stored.
    - This function is computationally heavy because it loops over shuffles, shapes, 
        displacements, and spatial bins.
    """

    pv_maps = data['pv_maps'] # 8, 16, 16, nb_cells
    nb_shapes, nb_bins, _, nb_cells = pv_maps.shape

    # Get params
    if "ref_shape_pv_correl_list" in kwargs:
        ref_shape_list = kwargs['ref_shape_pv_correl_list']
        if not isinstance(ref_shape_list, list):
            raise ValueError("Param: ref_shape_pv_correl_list should be a list of ref_shape (nb between 1 and nb_of_recordings)")
    else:
        ref_shape_list = [k+1 for k in range(nb_shapes)] 

    max_displacement = kwargs.get("max_displacement_pv_correl", 16)
    nb_bins_cross = 2*nb_bins + 1

    # Create output matrix
    pv_all_cross_correls_SHUFFLE_shape = (nb_shuffle, len(ref_shape_list), nb_shapes, nb_bins_cross, nb_bins_cross)
    if display:
        print("pv_all_cross_correls_SHUFFLE_shape: ",pv_all_cross_correls_SHUFFLE_shape)
    pv_all_cross_correls_SHUFFLE = np.full(pv_all_cross_correls_SHUFFLE_shape, np.nan)

    # Loop over the # of shuffle
    for e in range(nb_shuffle):

        print('Shuffle: ',e)

        # Compute All Cross-Correl for each recording ref
        for i, shape_ref in enumerate(ref_shape_list):
            
            # Compute all recordings | this takes a long time to run (~4min30 / animal)
            for j in range(nb_shapes):

                pv_map_1 = pv_maps_SHUFFLE[e, shape_ref-1,:,:,:].copy()
                pv_map_2 = pv_maps_SHUFFLE[e, j,:,:,:].copy()

                x_displacement_list = np.arange(-max_displacement,max_displacement+1)
                y_displacement_list = np.arange(-max_displacement,max_displacement+1)

                cross_correl_map_mean = np.zeros((2*max_displacement+1, 2*max_displacement+1))
                #cross_correl_map_sum = np.zeros((2*max_displacement+1, 2*max_displacement+1))
                
                for k,x in enumerate(x_displacement_list):
                    for l,y in enumerate(y_displacement_list):

                        # Translate non-ref PV map
                        tform = transform.AffineTransform(translation=(x, y))
                        pv_map_2_displaced = transform.warp(pv_map_2, tform.inverse, mode='constant', cval=np.nan) # out of box vectors filled with nans

                        r_list = []
                        for m in range(nb_bins):
                            for n in range(nb_bins):
                                if np.isnan(pv_map_2_displaced[m,n,:]).all(): # skip the bin if the vector is outside the box
                                    continue
                                else:
                                    r, _ = stats.pearsonr(pv_map_1[m,n,:], pv_map_2_displaced[m,n,:])
                                    r_list.append(r)
                        
                        #cross_correl_map_sum[k,l] = np.sum(r_list)
                        cross_correl_map_mean[k,l] = np.mean(r_list)

                # Store in output matrix
                pv_all_cross_correls_SHUFFLE[e,i,j,:,:] = cross_correl_map_mean.copy()

    return pv_all_cross_correls_SHUFFLE

############################
# COMPUTE PV CONTRIBUTIONS #
############################

#

###############################
# COMPUTE REMAPPING STABILITY #
###############################

def compute_remapping_stability(all_info_session_list, all_pv_session_list, session_id, activity_threshold = 1):
    """
    Compute remapping stability of hippocampal cells across shapes for session T6.

    This function evaluates how individual place cells remap across different
    environmental shapes (SC, SS, CC comparisons) by calculating correlations 
    between rate maps or, when activity is too low, using normalized peak firing rates. 
    It then determines the proportion of "stable remapping cells" in each animal.

    Parameters
    ----------
    all_info_session_list : list of dict
        List containing session-specific metadata for each animal. Each dict must 
        include keys such as 'activity_rates_mobile' (per shape) and 'cells' (with rate maps).
    all_pv_session_list : list of dict
        List containing PV map data for each animal. Each dict must include 
        'pv_maps' of shape (nb_shapes, 16, 16, nb_cells).
    session_id : str
        Must be "T6". Other session IDs are not supported.
    activity_threshold : float, optional (default=1)
        Minimum activity rate (Hz). If a cell’s activity rate is below this 
        threshold in both shapes being compared, the correlation is replaced 
        with the normalized minimum-to-mean peak rate (see Wills et al., 2005).

    Returns
    -------
    r_SC_list : list of ndarray
        List of arrays (one per animal) containing cell-by-comparison 
        correlations for Shape-Change (SC) pairs. Shape: (nb_cells, 9).
    r_SS_list : list of ndarray
        List of arrays (one per animal) for Same-Shape (SS) comparisons. 
        Shape: (nb_cells, 3).
    r_CC_list : list of ndarray
        List of arrays (one per animal) for Circle-Circle (CC) comparisons. 
        Shape: (nb_cells, 3).
    proportions_stable_remapping_cells : list of float
        Proportion of stable remapping cells per animal, defined as cells where:
        mean(SC correlations) < 0.5*(mean(SS correlations) + mean(CC correlations)) - 0.5

    Notes
    -----
    - SC, SS, and CC refer to specific sets of shape comparisons:
        * SC: Shape-Circle comparisons
        * SS: Same-shape comparisons
        * CC: Circle-Circle comparisons
    - For low-activity cells (< activity_threshold), stability is estimated using 
        normalized peak rates instead of spatial correlations.
    - This method implements a stability criterion based on Wills et al. (2005).
    """

    if session_id != 'T6':
        raise ValueError("session_id must be 'T6'.")

    SC_comparisons = [(1,2), (1,4), (1,6), (3,2), (3,4), (3,6), (5,2), (5,4), (5,6)]
    SS_comparisons = [(1,3), (1,5), (3,5)]
    CC_comparisons = [(2,4), (2,6), (4,6)]

    # List of correlations for each animals
    r_SC_list = []
    r_SS_list = []
    r_CC_list = []
    proportions_stable_remapping_cells = []

    for i, all_pv_session in enumerate(all_pv_session_list): # pv_maps: (nb_shape, 16, 16, nb_cells)

        all_info_session = all_info_session_list[i]
        nb_stable_remapping_cells = 0

        nb_shape, _, _, nb_cells = all_pv_session['pv_maps'].shape
        
        r_SC = np.full((nb_cells,9,), np.nan)
        r_SS = np.full((nb_cells,3,), np.nan)
        r_CC = np.full((nb_cells,3,), np.nan)

        c_list = []

        for j in range(nb_cells):

            c = 0

            # Loop for SC comparisons
            for k, pair in enumerate(SC_comparisons):
            
                shape_1, shape_2 = pair

                # Get activity rate for all cells in specified shapes
                rates_shape_1 = all_info_session['activity_rates_mobile'][shape_1-1] # 'activity_rates_all' 'activity_rates_mobile'
                rates_shape_2 = all_info_session['activity_rates_mobile'][shape_2-1]
                # Get cell activity rate
                cell_rate_shape_1 = rates_shape_1[j]
                cell_rate_shape_2 = rates_shape_2[j]

                # If both rates are below 1Hz, use peak rate (see Wills et al. 2005 methods)
                if cell_rate_shape_1 < activity_threshold and cell_rate_shape_2 < activity_threshold:
                    c += 1
                    peak_rate_shape_1 = np.max(all_info_session['cells'][shape_1-1][j]['rms_all'][0])
                    peak_rate_shape_2 = np.max(all_info_session['cells'][shape_2-1][j]['rms_all'][0])
                    r_SC[j,k] = np.min([peak_rate_shape_1, peak_rate_shape_2]) / np.mean([peak_rate_shape_1, peak_rate_shape_2])

                else:
                    rate_map_shape_1 = all_pv_session['pv_maps'][shape_1-1,:,:,j].flatten()
                    rate_map_shape_2 = all_pv_session['pv_maps'][shape_2-1,:,:,j].flatten()
                    r_pearson, p_value = stats.pearsonr(rate_map_shape_1, rate_map_shape_2)
                    r_SC[j,k] = r_pearson
            
            # Loop for SS comparisons
            for k, pair in enumerate(SS_comparisons):
            
                shape_1, shape_2 = pair

                # Get activity rate for all cells in specified shapes
                rates_shape_1 = all_info_session['activity_rates_mobile'][shape_1-1]
                rates_shape_2 = all_info_session['activity_rates_mobile'][shape_2-1]
                # Get cell activity rate
                cell_rate_shape_1 = rates_shape_1[j]
                cell_rate_shape_2 = rates_shape_2[j]

                # If both rates are below 1Hz, use peak rate (see Wills et al. 2005 methods)
                if cell_rate_shape_1 < activity_threshold and cell_rate_shape_2 < activity_threshold:
                    c += 1
                    peak_rate_shape_1 = np.max(all_info_session['cells'][shape_1-1][j]['rms_all'][0])
                    peak_rate_shape_2 = np.max(all_info_session['cells'][shape_2-1][j]['rms_all'][0])
                    r_SS[j,k] = np.min([peak_rate_shape_1, peak_rate_shape_2]) / np.mean([peak_rate_shape_1, peak_rate_shape_2])

                else:
                    rate_map_shape_1 = all_pv_session['pv_maps'][shape_1-1,:,:,j].flatten()
                    rate_map_shape_2 = all_pv_session['pv_maps'][shape_2-1,:,:,j].flatten()
                    r_pearson, p_value = stats.pearsonr(rate_map_shape_1, rate_map_shape_2)
                    r_SS[j,k] = r_pearson

            # Loop for SS comparisons
            for k, pair in enumerate(CC_comparisons):
            
                shape_1, shape_2 = pair

                # Get activity rate for all cells in specified shapes
                rates_shape_1 = all_info_session['activity_rates_mobile'][shape_1-1]
                rates_shape_2 = all_info_session['activity_rates_mobile'][shape_2-1]
                # Get cell activity rate
                cell_rate_shape_1 = rates_shape_1[j]
                cell_rate_shape_2 = rates_shape_2[j]

                # If both rates are below 1Hz, use peak rate (see Wills et al. 2005 methods)
                if cell_rate_shape_1 < activity_threshold and cell_rate_shape_2 < activity_threshold:
                    c += 1
                    peak_rate_shape_1 = np.max(all_info_session['cells'][shape_1-1][j]['rms_all'][0])
                    peak_rate_shape_2 = np.max(all_info_session['cells'][shape_2-1][j]['rms_all'][0])
                    r_CC[j,k] = np.min([peak_rate_shape_1, peak_rate_shape_2]) / np.mean([peak_rate_shape_1, peak_rate_shape_2])

                else:
                    rate_map_shape_1 = all_pv_session['pv_maps'][shape_1-1,:,:,j].flatten()
                    rate_map_shape_2 = all_pv_session['pv_maps'][shape_2-1,:,:,j].flatten()
                    r_pearson, p_value = stats.pearsonr(rate_map_shape_1, rate_map_shape_2)
                    r_CC[j,k] = r_pearson

            c_list.append(c)
        
            # Compute cell remapping stability criteria
            if np.nanmean(r_SC[j,:]) < 0.5*(np.nanmean(r_SS[j,:]) + np.nanmean(r_CC[j,:])) - 0.5:
                nb_stable_remapping_cells += 1
    
        print('mean c per cell: ',np.mean(c_list))

        proportions_stable_remapping_cells.append(nb_stable_remapping_cells/nb_cells)

        # Store animal correlations to all animals lists
        r_SC_list.append(r_SC)
        r_SS_list.append(r_SS)
        r_CC_list.append(r_CC)

    return r_SC_list, r_SS_list, r_CC_list, proportions_stable_remapping_cells


######################################################################################################################################################################################################
######################################################################################################################################################################################################
######################################################################################################################################################################################################

###########################################
# COMPUTE/RETURN ALL ANIMALS ALL MATRICES #
###########################################

def compute_all_matrices_all_animals(root_dir, session_id, animal_id_list, all_data_list, display=False, **kwargs):

    distance_matrices_list = []
    overlap_bins_matrices_list = []
    angles_matrices_list = []
    representational_drift_matrices_list = []
    correl_matrices_list = []
    correl_matrices_Colgin_list = []

    shape_ref_for_drift = kwargs.get("shape_ref_for_drift", 1)

    for i,data in enumerate(all_data_list):

        distance_matrices_list.append(compute_distance_full_matrix(session_id, data, display).copy())
        overlap_bins_matrices_list.append(compute_overlap_bins_full_matrix(session_id, data, display).copy())
        angles_matrices_list.append(compute_angle_full_matrix(session_id, data, display).copy())
        correl_matrices_list.append(compute_pearson_correl_matrix(session_id, data).copy())
        correl_matrices_Colgin_list.append(compute_pearson_correl_matrix_Colgin(session_id, data).copy())
        representational_drift_matrices_list.append(compute_drift_full_matrix(session_id, data, 0.01).copy())

    return distance_matrices_list, overlap_bins_matrices_list, angles_matrices_list, correl_matrices_list, correl_matrices_Colgin_list, representational_drift_matrices_list

# SHUFFLE 
def compute_all_matrices_all_animals_SHUFFLE(root_dir, session_id, animal_id_list, all_data_list, nb_shuffle=10, display=False, **kwargs):

    distance_matrices_list = []
    overlap_bins_matrices_list = []
    angles_matrices_list = []
    representational_drift_matrices_list = []
    correl_matrices_list = []
    correl_matrices_Colgin_list = []

    shape_ref_for_drift = kwargs.get("shape_ref_for_drift", 1)

    for i,data in enumerate(all_data_list):

        print(f"\n=== Animal {i} ===")
        distance_matrices_list.append(compute_distance_full_matrix_SHUFFLE(session_id, data, nb_shuffle, display).copy())
        overlap_bins_matrices_list.append(compute_overlap_bins_full_matrix_SHUFFLE(session_id, data, nb_shuffle, display).copy())
        angles_matrices_list.append(compute_angle_full_matrix_SHUFFLE(session_id, data, nb_shuffle, display).copy())
        correl_matrices_list.append(compute_pearson_correl_matrix_SHUFFLE(session_id, data, nb_shuffle, display).copy())
        correl_matrices_Colgin_list.append(compute_pearson_correl_matrix_SHUFFLE_Colgin(session_id, data).copy())
        representational_drift_matrices_list.append(compute_drift_full_matrix_SHUFFLE(session_id, data, 0.01, nb_shuffle, display).copy())

    return distance_matrices_list, angles_matrices_list, overlap_bins_matrices_list, correl_matrices_list, correl_matrices_Colgin_list, representational_drift_matrices_list

# SHUFFLE
def return_all_PV_all_animals_SUFFLE(root_dir, session_id, animal_id_choice, all_PV_list, nb_shuffle=10, display=False, **kwargs):

    print("== ALL RAW DATA AVAILABLE ==")
    animal_id_list, session_id_list, recording_id_list = return_all_animals(root_dir, display=True)
    print("============================\n")
    #animal_id_list = [animal_id_list[i] for i in animal_id_choice]

    # Check animal_id_choice
    all_possible_animal_id_list = [k for k in range(len(animal_id_list))]
    if animal_id_choice == 'all':
        animal_id_choice = [k for k in range(len(animal_id_list))]
    else:
        # Check for invalid elements (= not in ref list)
        invalid_elements = [elem for elem in animal_id_choice if elem not in all_possible_animal_id_list]
        if invalid_elements:
            raise ValueError(f"Invalid elements found: {invalid_elements}")

        # Check for redundant elements
        counts = Counter(animal_id_choice)
        redundant_elements = [elem for elem, count in counts.items() if count > 1]
        if redundant_elements:
            raise ValueError(f"Redundant elements found: {redundant_elements}")    
    animal_id_to_proccess = [animal_id_list[k] for k in animal_id_choice]

    # Outputs
    all_pv_session_list = []
    all_PV_list_SHUFFLE = []
    all_PV_Cross_list_SHUFFLE = []

    # Computing Loop
    for i,animal_id in enumerate(animal_id_to_proccess):

        # Load all_pv_session data
        data_file_2 = np.load(os.path.join(root_dir, animal_id, session_id, 'all_pv_session_EXTENDED.npy'), allow_pickle=True)
        all_pv_session = data_file_2[0]
        all_pv_session_list.append(all_pv_session)

        print(f"\n=== Animal {i} ===")
        all_PV_list_SHUFFLE.append(compute_PV_SHUFFLE(all_pv_session, nb_shuffle, display).copy())
        all_PV_Cross_list_SHUFFLE.append(compute_PV_Cross_SHUFFLE(all_pv_session, all_PV_list_SHUFFLE[-1], nb_shuffle, display).copy())

    return all_PV_list_SHUFFLE, all_PV_Cross_list_SHUFFLE


def return_all_data(root_dir, animal_id_choice, session_id, **kwargs):

    different_file_name_PV = kwargs.get("different_file_name_PV", None)
    different_file_name_INFO = kwargs.get("different_file_name_INFO", None)

    print("== ALL RAW DATA AVAILABLE ==")
    animal_id_list, session_id_list, recording_id_list = return_all_animals(root_dir, display=True)
    print("============================\n")
    #animal_id_list = [animal_id_list[i] for i in animal_id_choice]
    all_info_list = []

    print("== ALL INFO SESSION DATA AVAILABLE ==")
    sessions_info_paths_checked, sessions_pv_paths_checked = return_analysed_sessions(root_dir, different_file_name_PV=different_file_name_PV, different_file_name_INFO=different_file_name_INFO)
    print("=====================================\n")

    if different_file_name_INFO is not None:
        if isinstance(different_file_name_INFO, str):
            session_info_file_name = different_file_name_INFO
        else:
            raise ValueError(f"different_file_name must be a 'str' and not {type(different_file_name_INFO)}")
    else:
        session_info_file_name = 'all_info_session.npy'
    #
    if different_file_name_PV is not None:
        if isinstance(different_file_name_PV, str):
            session_PV_file_name = different_file_name_PV
        else:
            raise ValueError(f"different_file_name must be a 'str' and not {type(different_file_name_PV)}")
    else:
        session_PV_file_name = 'all_pv_session.npy'

    # Check animal_id_choice
    all_possible_animal_id_list = [k for k in range(len(animal_id_list))]
    if animal_id_choice == 'all':
        animal_id_choice = [k for k in range(len(animal_id_list))]
    else:
        # Check for invalid elements (= not in ref list)
        invalid_elements = [elem for elem in animal_id_choice if elem not in all_possible_animal_id_list]
        if invalid_elements:
            raise ValueError(f"Invalid elements found: {invalid_elements}")

        # Check for redundant elements
        counts = Counter(animal_id_choice)
        redundant_elements = [elem for elem, count in counts.items() if count > 1]
        if redundant_elements:
            raise ValueError(f"Redundant elements found: {redundant_elements}")    
    animal_id_to_proccess = [animal_id_list[k] for k in animal_id_choice]

    # Outputs
    all_info_session_list = []
    all_pv_session_list = []

    # Computing Loop
    for i,animal_id in enumerate(animal_id_to_proccess):

        # Load all_info_session data
        data_file_1 = np.load(os.path.join(root_dir, animal_id, session_id, session_info_file_name), allow_pickle=True)
        all_info_session = data_file_1[0]
        all_info_session_list.append(all_info_session)

        # Load all_pv_session data
        data_file_2 = np.load(os.path.join(root_dir, animal_id, session_id, session_PV_file_name), allow_pickle=True)
        all_pv_session = data_file_2[0]
        all_pv_session_list.append(all_pv_session)

    distance_matrices_list, overlap_bins_matrices_list, angles_matrices_list, correl_matrices_list, correl_matrices_Colgin_list, representational_drift_matrices_list = compute_all_matrices_all_animals(
        root_dir, 
        session_id, 
        animal_id_list, 
        all_info_session_list, 
        display=False
        )

    return all_info_session_list, all_pv_session_list, distance_matrices_list, overlap_bins_matrices_list, angles_matrices_list, correl_matrices_list, correl_matrices_Colgin_list, representational_drift_matrices_list

# SHUFFLE 
def return_all_data_SHUFFLE(root_dir, animal_id_choice, session_id, nb_shuffle=10, **kwargs):

    print("== ALL RAW DATA AVAILABLE ==")
    animal_id_list, session_id_list, recording_id_list = return_all_animals(root_dir, display=True)
    print("============================\n")
    #animal_id_list = [animal_id_list[i] for i in animal_id_choice]
    all_info_list = []

    #print("== ALL INFO SESSION DATA AVAILABLE ==")
    #sessions_info_paths_checked, sessions_pv_paths_checked = return_analysed_sessions(root_dir)
    #print("=====================================\n")

    shape_ref_for_drift = kwargs.get("shape_ref_for_drift", 1)

    # Check animal_id_choice
    all_possible_animal_id_list = [k for k in range(len(animal_id_list))]
    if animal_id_choice == 'all':
        animal_id_choice = [k for k in range(len(animal_id_list))]
    else:
        # Check for invalid elements (= not in ref list)
        invalid_elements = [elem for elem in animal_id_choice if elem not in all_possible_animal_id_list]
        if invalid_elements:
            raise ValueError(f"Invalid elements found: {invalid_elements}")

        # Check for redundant elements
        counts = Counter(animal_id_choice)
        redundant_elements = [elem for elem, count in counts.items() if count > 1]
        if redundant_elements:
            raise ValueError(f"Redundant elements found: {redundant_elements}")    
    animal_id_to_proccess = [animal_id_list[k] for k in animal_id_choice]

    # Outputs
    all_info_session_list = []
    all_pv_session_list = []

    # Computing Loop
    for i,animal_id in enumerate(animal_id_to_proccess):

        #Load all_info_session data
        data_file_1 = np.load(os.path.join(root_dir, animal_id, session_id, 'all_info_session.npy'), allow_pickle=True)
        all_info_session = data_file_1[0]
        all_info_session_list.append(all_info_session)

        #Load all_pv_session data
        data_file_2 = np.load(os.path.join(root_dir, animal_id, session_id, 'all_pv_session.npy'), allow_pickle=True)
        all_pv_session = data_file_2[0]
        all_pv_session_list.append(all_pv_session)

    distance_matrices_list, angles_matrices_list, overlap_bins_matrices_list, correl_matrices_list, correl_matrices_Colgin_list, representational_drift_matrices_list = compute_all_matrices_all_animals_SHUFFLE(
                                                                                                                                                root_dir, 
                                                                                                                                                session_id, 
                                                                                                                                                animal_id_list, 
                                                                                                                                                all_info_session_list, 
                                                                                                                                                nb_shuffle,
                                                                                                                                                shape_ref_for_drift=shape_ref_for_drift, 
                                                                                                                                                display=False
                                                                                                                                                )

    return distance_matrices_list, angles_matrices_list, overlap_bins_matrices_list, correl_matrices_list, correl_matrices_Colgin_list, representational_drift_matrices_list
