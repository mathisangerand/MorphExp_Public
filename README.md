# MorphExp: CA3 spatial coding along a square-to-circle morph continuum

Analysis code from my ESPCI Paris–PSL third-year research project (P3A, 2025), carried out in the Donato lab (Biozentrum, University of Basel). Report available on request.

Mice explore a box whose shape changes in steps between a familiar square and a familiar circle, while CA3 activity is recorded with one-photon calcium imaging (miniscope, 20 Hz). The code compares the spatial code between environments at three levels:

- **Functional groups**: in each environment, every cell is classed as a place cell, an active non-place cell or an inactive cell. The code measures how much these groups overlap between environments, compared with 500 shuffles.
- **Place-field remapping**: for cells that are place cells in two environments, the distance and angle between field peaks, the overlap of field bins and the correlation of rate maps.
- **Population vectors**: correlations and cross-correlations of spatial population vectors between environments.

The data are not included in this repository.

## Sessions

| Session | Recordings, in order |
|---|---|
| `P1` (morph test) | S1, C1, 6:2, 4:4, 5:3, 7:1, S2, C2 |
| `T6` (square/circle alternation) | S1, C1, S2, C2, S3, C3 |

S = square, C = circle. `a:b` is the number of square and circle wall panels in a morph. Each recording lasts 15 min (18,000 frames at 20 Hz).

## Repository layout

```
analysis/
├── 01_MorphExp_Compute_Opexebo_Data.ipynb   pre-processing and place-cell analysis
├── 02_MorphExp_Save_Analysis_Files.ipynb    one summary file per session
├── 03_MorphExp_Plots.ipynb                  remapping and population-vector analyses, figures
├── utils.py                                 data loading, occupancy and rate maps, place fields, statistics
├── morphexp_utils.py                        summary-file loading, remapping and population-vector metrics
├── morphexp_plots.py                        figures
└── opexebo/                                 modified copy of opexebo 0.6.1 (see opexebo/MODIFICATIONS.md)
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

- Open the notebooks from the `analysis/` folder. They import the local modules and the modified copy of opexebo in `analysis/opexebo/`.
- Do not install `opexebo` from PyPI in the same environment: the analysis depends on the modified version.
- Saving plotly figures as PDF/PNG uses `kaleido`. Recent versions of kaleido need Chrome; if it is missing, run `plotly_get_chrome`.
- `dabest` is only needed for the estimation plots in notebook 03.

## Data layout

Set `ROOT_DIR` in the settings cell at the top of each notebook. It must point to a folder organised as follows:

```
ROOT_DIR/
└── DON-XXXXXX/                       one folder per animal (the name must contain "DON")
    └── P1/                           one folder per session
        ├── ..._R<n>..._locs.csv      tracking (x, y per frame), one file per recording
        ├── ...sched_0.csv            imaging time stamps, used to find where each recording starts
        └── ...binarized_traces...npz binarized activity for the whole session
                                      (keys F_filtered, F_onphase, F_upphase, in this order; cells × frames)
```

The recording number is read from the 32nd character of the tracking file name, so names must follow the pattern `DON-000000_20240101_TR-BSL_P1_R3..._locs.csv`.

## Pipeline

Run the notebooks in order. Each one starts with a short description of its steps.

| Notebook | What it does | Files written in each session folder |
|---|---|---|
| `01` | Converts tracking to `.npy`; splits the activity into one file per recording; centres the positions and transforms them to the reference square; computes occupancy, rate maps, place fields and spatial information (500 shuffles) for every cell. | `*locs.npy`, `*binarized_traces*_R<n>.npz`, `Real_centered_locs/`, `Opexebo_cell_analysis_R<n>/` (one `.npy` per cell and `occ_map.npy`) |
| `02` | Collects behaviour, activity, place-cell and place-field statistics and spatial population vectors. About 15 min per animal. | `all_info_session.npy`, `all_pv_session_EXTENDED.npy`, Excel tables of activity rates and out-of-field events |
| `03` | Loads the summary files of all animals, computes remapping metrics, functional-group overlaps and population-vector correlations (with shuffled controls), and draws the figures. | `ROOT_DIR/figures/`, shuffled controls saved with `joblib` |

Main parameters: 80 × 80 cm arena, 5 cm bins (16 × 16 maps), speed threshold 2 cm/s, place cell = spatial-information z-score ≥ 2.326 against 500 shuffles.

## Known issues

These are left as they were when the results were produced, so that the code matches the report.

- `load_locs_traces_running` (`utils.py`) tries to read an optional `start.txt` offset with `dtype=np.int`. This alias no longer exists in NumPy ≥ 1.24, so the error is caught and the offset is always 0.
- In notebook 02, the "Load all" cells read `all_pv_session.npy`, while the save functions write `all_pv_session_EXTENDED.npy`. Change the file name in those cells if needed.
- In notebook 03, the cells that store the shuffled data and the cell that loads them use different folder names (see the note in the loading cell).
- In notebook 01, the "All Animals" pre-processing loop skips the first animal (`animal_id_list[1:]`), as noted in the cell.
- `opexebo.analysis.place_field` with `search_method="default"` raises an error. The pipeline uses `search_method="sep"`.

## Licence

MIT, see `LICENSE`. The bundled copy of opexebo keeps its own MIT licence, see `analysis/opexebo/LICENSE`.
