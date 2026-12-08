# Modified copy of opexebo 0.6.1

This folder is a copy of [opexebo](https://github.com/kavli-ntnu/opexebo) 0.6.1 (MIT licence, see `LICENSE`), modified for the MorphExp analysis. Use this copy, not the version on PyPI: the analysis code depends on the changes below, and `place_field` has a different signature.

## Changes that affect results

| File | Change |
|---|---|
| `analysis/place_field.py` | New required argument `occ_map_inaccessible` (masked array). Bins outside the arena are set to 0 before field detection. Unpacks the two values returned by the new default peak search. |
| `general/accumulate_spatial.py` | When no limits are given, limits are centred on the arena (`±arena_size/2`) instead of the min/max of the tracking data. The number of bins is `arena_size / bin_width` in each dimension. |
| `general/peak_search.py` | The `"default"` method now calls `_peak_search_morphexp`: one peak per labelled field in `fields_map_all`, returns `(nb_place_fields, peak_coords)`. `_peak_search_skimage` also returns the sub-bin peak positions. |

## Changes that do not affect results

- Diagnostic prints and plots added during the project only appear when `debug=True` (`place_field`, `sep` peak search).
- Fixed an invalid escape sequence in an error message of `general/walk_filter.py`.
- `np.float` / `np.int` replaced by `float` / `int` in `general/normxcorr2_general.py` and `analysis/grid_score.py` (the aliases were removed in NumPy 1.24).
- The upstream test suite is not included: several tests check the original behaviour of the functions changed above.
