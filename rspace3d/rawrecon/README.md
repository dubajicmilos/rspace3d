# rspace3d.rawrecon: raw-frame reciprocal-space reconstruction

`rawrecon` reconstructs a 3-D reciprocal-space volume directly from the raw rotation
frames (`.cbf`) of a CrysAlisPro dataset. The reconstruction is GPU-accelerated, and
the geometry calibration is instrument-agnostic: it is based on the CrysAlisPro
peak-hunt table.

`rawrecon` is the counterpart of the `.img`/unwarp path used in the rest of
`rspace3d`. Instead of loading the unwarp layers pre-computed by CrysAlisPro, it maps
every detector pixel of every frame to a fractional `(h,k,l)` and accumulates its
intensity in a voxel grid. The resulting volume goes through the existing
`bin_volume` / `symmetrize_volume` / `save_volume_h5` / viewer code unchanged.

---

## 1. Quick start

### GUI
```
python -m rspace3d.reconstruct_gui        # or the `rspace3d-reconstruct` console script
```
Browse to a dataset folder (raw `.cbf` + `*_cracker.par` [+ `*_peakhunt.tabbin`]),
select the Laue group, set the `h/k/l` min/max and the voxel size `dq`, and click
**Reconstruct and save**. The window reconstructs, symmetrises with the standard
averaging (`'pixel-count weights, noise limit (4 sigma)'`) and saves the
symmetrised and the raw volume. Then click **Open in viewer**. Leave
*"Geometry from the CrysAlisPro peak table"* (Advanced page) ticked; it is the
default and the more robust option (§3).

### Programmatic
```python
from rspace3d import rawrecon

# one call: geometry (from tabbin) + reconstruction
vol, info = rawrecon.reconstruct_dataset(
    folder, ranges=((-6, 6), (-6, 6), (-6, 6)), step=0.025,
    corrections=True, use_tabbin=True)

# -> vol is a rawrecon.Volume (NaN = unmeasured). Convert to an rspace3d VolumeData:
vd = rawrecon.reconstruct_to_volumedata(vol, source_folder=folder)
from rspace3d.volume_builder import symmetrize_volume, save_volume_h5
save_volume_h5("recon.h5", symmetrize_volume(vd, "m-3m", sigma=3))
```

---

## 2. What it needs from a dataset folder

| File | Used for | Required |
|------|----------|----------|
| `<stem>_NNNN.cbf` (or `_NNNNN.cbf`) | the raw rotation frames (intensities + goniometer angles) | yes |
| `*_cracker.par` | the UB matrix (cell + orientation) and wavelength | yes |
| `*_peakhunt.tabbin` | CrysAlisPro's indexed peaks, used as the geometry ground truth | for `use_tabbin=True` (recommended) |

Notes:
- Frame discovery (`find_cbf_frames`) does not depend on the folder name: the `.cbf`
  stem need not match it (e.g. folder `12345-pil3cbf-files-sample_01` holds
  `sample_01_00001.cbf`). Numbered files are grouped by prefix, the largest group
  is used, and the number of digits is arbitrary.
- Use the `*_cracker.par`, never a bare `*_0.par`. The plain par often stores a
  reduced cell (e.g. a monoclinic sub-cell) that will not index the frames, whereas
  the cracker par holds the pseudocubic UB that CrysAlisPro actually refined.
  `find_crysalis_par` prefers the cracker par and has a `recursive=True` option
  (GUI: *"Search subfolders for the .par file"*, Advanced page).

---

## 3. Two ways to get the geometry

For each frame, the reconstruction needs the map `hkl = (R_n·UB)⁻¹·r_lab` with
`R_n = R_osc(sense·(φ_n − φ₀); osc_axis)·R0`. The geometry
`(detector pose, UB, R0, osc_axis, sense)` can be obtained in two ways.

### (a) `orient_from_frame`: per-frame auto-indexing (no tabbin)
This path reads the detector geometry from the CBF header and the UB from the par,
detects Bragg peaks on frame 1, and fits `R0` with `index_frame`. The oscillation
axis is taken as lab Y. A quality
gate requires at least 6 detected peaks to lie within 0.1 rlu of integer hkl;
otherwise the function raises an error instead of returning a smeared volume.

This path works only when three conditions hold:
1. the CBF-header geometry (distance, beam centre) is correct;
2. the detector readout matches the default (fast = +x, slow = +y);
3. the frame has clean single-crystal peaks (no powder), so that indexing succeeds.

### (b) `geometry_from_tabbin`: instrument-agnostic fit (recommended)
This path fits the entire geometry to the CrysAlisPro peak-hunt table. Nothing
instrument-specific is assumed: the header is used only as a starting guess and may
be wrong. The path is intended for any flat-detector, single-axis, monochromatic
dataset (§4).

`reconstruct_dataset(..., use_tabbin=True)` uses (b); `use_tabbin=False` uses (a).

---

## 4. Instrument-agnostic calibration (`geometry_from_tabbin`)

For each indexed reflection, the tabbin gives a correspondence
(pixel px,py) ↔ (frame) ↔ (reciprocal vector dx,dy,dz). We fit the geometry to
thousands of these correspondences by least squares:

1. Read the par to obtain `UB` (columns a*,b*,c* in 1/d) and the wavelength `λ`.
2. Read the tabbin (`read_tabbin`) to obtain `px, py, frame, (dx,dy,dz)` for each
   peak. Recover `hkl = (UB·λ)⁻¹·(dx,dy,dz)`; the tabbin stores the crystal-frame
   reciprocal vector scaled by the wavelength, `dxdydz = λ·UB·hkl`. Keep the peaks
   whose hkl lie within `clean_tol` (default 0.02) of integers.
3. Ground the pixel mapping (`_ground_mapping`, §4.1): determine how the tabbin
   `px,py` map to the `(col,row)` grid of the CBF frames.
4. Fit `(beam-centre, distance, R0, oscillation-axis, sense)` with
   `scipy.optimize.least_squares` (robust `soft_l1` loss), minimising the residual
   `r_lab(pixel; detector) − R_osc(Δφ; osc_axis, sense)·R0·(UB·hkl)`. The fit is
   tried for the 8 in-plane detector orientations × 2 senses × oscillation-axis
   seeds {Y, X, Z}, and the solution with the lowest residual is kept.
5. Second fit (`refine=True`, the default; §4.2): use the sub-pixel centroids of the
   tabbin, and fit the same parameters again. Each pass selects the peaks again, from
   the strong peaks of the table that are not held out.
6. Self-validate: map the tabbin peaks back to hkl through the fitted detector and
   check that they land on integers. The median deviation is reported, and the
   function raises an error if it exceeds 0.1 rlu.

The function returns a
`FittedGeometry(detector, UB, R0, osc_axis, sense, phi0, increment, rms,
n_peaks, median_hkl_dev, ..., centroids, refined, n_peaks_refined, axis_change_deg)`.

### 4.1 The pixel-mapping ambiguity and how it is resolved

The tabbin peak positions alone cannot determine how CrysAlisPro's `(px,py)` indexing
maps to the `(col,row)` grid of the CBF frames; the two can differ by a transpose
and/or an axis flip. Every such option gives a self-consistent fit (the residual is
low and the integer-hkl self-check passes), because the fit compensates through `R0`
and the beam centre. Only one option, however, matches the physical detector that the
reconstruction reads. With the wrong option, the reconstruction is smeared
(integer-Bragg RMS ≈ 0.5 rlu) even though every internal check has passed. This
error is easy to make with a near-square detector (Eiger 2068×2162) or a flipped
readout (Pilatus).

`_ground_mapping` resolves the ambiguity with the measured data. For the strongest
peaks, it tests all 8 transpose/flip options against the actual CBF-frame intensities
and keeps the mapping under which the peaks land on bright pixels of the frame. On
both test datasets (§7) the grounding selects the mapping `TXY` (transpose + x-flip +
y-flip) relative to fabio's `(row,col)`.

### 4.2 The second fit

The first fit (step 4) selects its peaks one time, with the reciprocal vectors of the
tabbin and the UB of the par. The par UB or the instrument model of CrysAlisPro can be
wrong for a dataset. Then this selection keeps only the peaks that agree with the wrong
model, and the fit cannot find the full error of the oscillation axis. On a crystal
with split peaks below a phase transition, the first fit found only one third to one
half of an axis error of about 0.2°. The peaks of the reconstruction were then wider
and not at integer hkl.

The second fit removes this limit. It has four parts.

1. **Centroids.** The tabbin stores each peak as an integer pixel and a sub-pixel
   centroid. The first fit is done again with `px + cenx`, `py + ceny`. A centroid that
   is not a finite number gives the integer pixel. The function uses the centroids only
   if the held-out clean peaks then have a smaller residual. A table with another
   centroid convention thus cannot make the fit worse.
2. **Selection again in each pass** (`_refine_reselect`). Each pass calculates the hkl
   of each peak through the geometry of the pass before. It gives the peak the nearest
   integer hkl and fits the peaks nearer than a limit. The limits are 0.25, 0.15, 0.10,
   0.07 and 0.05 rlu (`REFINE_SCHEDULE`). The parameters are those of the first fit.
   The UB of the par does not change.
3. **Strong peaks only.** The passes use the 30 % strongest peaks of the table, by rank
   (`REFINE_STRONG_FRACTION`, `_strongest`). The weak entries of a table are tails of
   peaks and diffuse maxima. A fit with them moved the strong peaks away from integer
   hkl on one of five test datasets.
4. **Check** (`_second_fit_is_better`). The second fit does not use the held-out clean
   peaks of the first fit and each 5th peak of the table in scan order. The check peaks
   are the strong peaks among them that are within 0.1 rlu of an integer hkl after the
   fit before the second fit. Some check peaks were fitted by the first fit, so the check
   favours the first fit a little. For each geometry, the function calculates the distance of
   each check peak from its integer hkl in Å⁻¹, and the mean of these distances with
   the peak intensity as the weight. The reconstruction adds the intensity of each pixel
   to its voxel, so a strong peak far from its node blurs the volume more than a weak
   peak. The function uses the second fit only if this weighted mean is smaller in at
   least 95 % of 1000 bootstrap resamples of the check peaks (`REFINE_CONFIDENCE`). The
   seed is fixed, so the result is the same in each run.

If the second fit makes the clean peaks fail the self-check of step 6 and the fit
before passes, the fit before the second fit stays. In all other cases that do not use
the second fit, the result is the fit before the second fit: the first fit, with the
centroids if they were used. `FittedGeometry.centroids`, `FittedGeometry.refined` and
the log lines `sub-pixel centroids: ...` and `second fit: ...` tell you which fit was
used. The attribute `geometry_method` of the volume file records it: `tabbin`,
`tabbin_centroids`, `tabbin_second_fit` or `tabbin_centroids_second_fit`. If the second
fit was used, `FittedGeometry.rms` and `n_peaks` are those of its last pass.
`refine=False` gives the first fit only.

**Why a weighted mean and a bootstrap.** The rule was chosen with reconstructions of 16
datasets (I15 PILATUS3 2M and I19-2 Eiger 2X 4M). Each dataset was reconstructed with
the first fit only and with the second fit. The peak height, the peak width and the
distance of the peak centroid from the node were compared at about 400 to 1100 integer
nodes per dataset. A rule with the median distance in rlu, without weights, used the
second fit for two datasets whose volume became worse. The rule above used it for no
such dataset. It did not use the second fit for one dataset with a small gain (peaks
6 % higher).

Result on five scans of one MAPbIBr2 crystal (I15, PILATUS3 2M, 270 to 120 K). The
crystal has a superstructure and split peaks below 230 K. The distance is the
intensity-weighted mean distance of the check peaks from integer hkl.

| T (K) | peaks, first fit → last pass | axis moved (deg) | distance (Å⁻¹) | resamples with a smaller distance |
|---|---|---|---|---|
| 270 | 2867 → 723 | 0.0029 | 0.00081 → 0.00075 | 100.0 % |
| 230 | 3024 → 2629 | 0.0063 | 0.00113 → 0.00110 | 99.9 % |
| 180 | 1961 → 4150 | 0.1068 | 0.00203 → 0.00160 | 100.0 % |
| 150 | 1371 → 4999 | 0.1659 | 0.00246 → 0.00180 | 100.0 % |
| 120 | 1480 → 5967 | 0.1721 | 0.00269 → 0.00208 | 100.0 % |

At 150 K the reconstruction with the second fit has, at 984 integer nodes, peaks that
are 1.25 times higher and 4 % narrower (median). The peak centroids are 0.0073 rlu
from the nodes, against 0.0109 rlu with the first fit only. The second fit does not
make one lattice from a split crystal: the peaks of such a crystal stay wide.

In the reconstruction window the second fit is the option *Correct the rotation axis*
(Advanced page, on by default). In Python it is `reconstruct_dataset(...,
refine_geometry=True)` (the default). `info['axis_correction_deg']` gives the angle of
the correction, 0.0 if the second fit was not used.

---

## 5. The `.tabbin` format (decoded)

CrysAlisPro peak-hunt tables (`*_peakhunt.tabbin`) are binary and little-endian. The
layout below was verified on version 3. Reference implementation:
`github.com/DESY-Petra-III/CrysalisTabbiner`.

```
Header (312 bytes):
  uint32 @0   number of peaks
  uint16 @10  version (2..16)

Then N records of 168 bytes each:
  float64 @0,8,16   dx, dy, dz   reciprocal vector, CRYSTAL frame, wavelength-scaled
                                 (dxdydz = lambda * UB_1d * hkl;  |d| = lambda / d-spacing)
  float64 @24       dlength      = |d|
  uint32  @32       intensity
  uint16  @44,46    px, py       detector pixel, 0-based (add 1 for the CrysAlis GUI)
  float32 @48,52    centroid x,y (sub-pixel offset)
  int16   @160      frame        1-based frame number
```
`rawrecon.read_tabbin(path)` returns a dict of numpy arrays, with `px`,`py` converted
to 1-based. It validates the file size and version and raises an error on an
unrecognised layout, so a format change cannot be misread silently.

Miller indices are recovered as `hkl = inv(UB * wavelength) @ [dx,dy,dz]`, where `UB`
is the 1/d matrix from `read_crysalis_par` (the raw par UB divided by the wavelength).

---

## 6. Practical notes

- Header geometry can be wrong. On the I15 test dataset (PILATUS3 2M) the CBF
  header gives a distance of 370 mm, whereas the geometry that fits the
  diffraction has an effective distance of 649 mm. |Q| constrains only the ratio
  `pixel_size / distance`, and 649 mm at 172 µm is equivalent to 370 mm at 98 µm.
  A reconstruction with the header value is unusable, so the tabbin fit uses the
  header only as a starting guess.
- The detector readout can be transposed or flipped relative to the Eiger
  convention. The orientation search and the intensity grounding (§4.1) handle
  this.
- Powder rings from the sample environment can dominate the peaks found on a
  single frame, and simple threshold-and-centroid peak finding cannot separate
  them from the single-crystal spots; `orient_from_frame` then rejects the frame
  through its quality gate. CrysAlisPro's 3-D multi-frame peak hunt does separate
  them, which makes the tabbin path the more robust route.
- Strong Bragg peaks can be saturated. Do not clip them during peak finding, and
  set the reconstruction `hot` clip above the detector's real maximum or leave it
  at `None`.
- Powder rings (bright, at non-integer positions) can mislead
  `bragg_registration_rms`, which can then read about 0.5 rlu on a correct
  reconstruction. On powder-contaminated data, check the tabbin-peak to
  integer-hkl deviation and inspect the volume by eye rather than relying on this
  metric alone.

---

## 7. Validation

Both datasets are reconstructed by the same `geometry_from_tabbin` code, with no
per-instrument branches:

| Dataset | Detector | Fitted distance | Fitted beam centre | Fit rms | Bragg RMS |
|---------|----------|-----------------|--------------------|---------|-----------|
| I19-2 (MAPbBr3 215 K) | Eiger 2X 4M | 85.3 mm | (989.2, 1422.8) | 0.0012 1/Å | 0.033 rlu |
| I15 (MAPbI3 340 K) | PILATUS3 2M | 649.2 mm | (759.6, 853.7) | 0.0014 1/Å | 0.034 rlu |

I19-2 has two independent sources of geometry, which allows a cross-check. The tabbin
fit gives a beam centre of (989.2, 1422.8), within one pixel of the CBF-header value
(990.0, 1423.3), which is known to be correct. The fitted distance is 85.3 mm, against
85.0 mm in the header. The reconstructions from the tabbin geometry and from the
header with auto-indexing correlate at 0.83 on the L=0 plane, so the tabbin path
agrees with the independent route.

---

## 8. API reference

| Symbol | Module | Purpose |
|--------|--------|---------|
| `reconstruct_dataset(folder, *, ranges, step, bins, use_tabbin, refine_geometry, corrections, hot, use_gpu, nframes, ...)` | `engine` | one-call: geometry + reconstruction → `(Volume, info)`. Voxel centres are multiples of `step` × `bins`, so hkl = 0 is a voxel centre after `bin_volume(vd, *bins)` and all Laue groups stay exact |
| `geometry_from_tabbin(folder, *, par_path, tab_path, clean_tol, rms_ok, refine=True, log) -> FittedGeometry` | `calibrate` | instrument-agnostic geometry fit from the tabbin; `refine=True` adds the second fit (§4.2) |
| `orient_from_frame(par, frame1) -> (det, UB, R0, phi0, idx)` | `geometry` | per-frame auto-index (with quality gate) |
| `reconstruct_volume_gpu / reconstruct_volume(frames, phis, UB, R0, det, *, phi0, osc_axis, sense, ranges, step, bins, hot, corrections, ...)` | `engine` | the core GPU / CPU histogram engine |
| `reconstruct_to_volumedata(vol) -> VolumeData` | `engine` | wrap as an rspace3d `VolumeData` (NaN = unmeasured) |
| `read_tabbin(path)`, `find_tabbin(folder)` | `tabbin` | read / locate the peak-hunt table |
| `find_cbf_frames(folder)`, `find_crysalis_par(folder, recursive=)` | `geometry` | robust file discovery |
| `pixel_corrections(det, r_lab, *, solid_angle, polarization, polarization_fraction, horizontal)` | `corrections` | per-pixel geometric corrections |
| `bragg_registration_rms(vol)` | `engine` | reference-free integer-registration check (see caveat §6) |
| `prepare_setup(folder, ...) -> ReconSetup` | `engine` | finds the frames and the geometry without a pass over the frames. `reconstruct_dataset(..., keep_setup=True)` puts the setup in `info['setup']` |
| `reconstruct_dataset(..., frames='1-369, 901-1289')`, `prepare_setup(..., frames=...)` | `engine` | select frames by their frame numbers (the numbers of the file names): None (all), a text with numbers and ranges (both ends included), or an iterable of numbers. `nframes=n` (the first n frames) stays; give one of the two. Each frame keeps its own angle, and the geometry fit uses the full peak table. The setup holds only the selected frames, so the frame tools and the split into halves use only them. `info['frame_selection']` is the normalised text, `info['n_frames']` the count |
| `parse_frame_selection(selection, numbers) -> (positions, text)` | `engine` | the parser of `frames`. A wrong character, a part that is not a number or a range, a reversed range, a number that is not in the scan and an empty selection give a ValueError with a plain text |
| `frame_metadata(info_or_setup_meta) -> dict` | `engine` | `frame_selection`, `n_frames_used`, `n_frames_total` for `reconstruct_to_volumedata(..., extra_meta=...)`. `save_volume_h5` writes them as attributes |
| `ReconSetup.reconstruct(*, positions, groups, frame_fn, use_gpu, progress_callback, cancelled)` | `engine` | one more engine pass with the same geometry |
| `reconstruct_dataset(..., halves=True)` | `engine` | the same pass also makes the odd-frame and even-frame volumes (`vol.parts`). The frames must have odd and even numbers. The host needs about 120 bytes per voxel at the peak, against about 55 bytes per voxel without halves |
| `gpu_memory_bytes(n_voxels, halves=False) -> int` | `engine` | GPU accumulator memory of one pass in bytes (20 bytes per voxel, two times with halves) |
| `ring_statistics(setup) -> RingStats`, `detect_rings(stats) -> RingDetection` | `rings` | powder-ring detector on the frame data |
| `RingMask.from_detection(polar, det)`, `RingMask.from_bands(setup, bands, unit)` | `rings` | per-frame ring-band pixel mask (detected, or bands that you give in px, 1/d or d) |
| `predict_frame(setup, model, i) -> image` | `frames` | predicted raw counts of one frame from a model volume |
| `leave_one_out_median(vol, laue) -> array` | `frames` | median of the other orbit members of each voxel (the prediction of the frame tools) |
| `frame_statistics(setup, model, *, mask) -> FrameStats` | `frames` | pass A: residual statistics per frame, 5-degree sector and 1-pixel radial bin |
| `frame_map(setup, volume, laue)` | `frames` | observed / predicted per frame and sector (`FrameMap.normalised()`: divided by the sector median over the frames), radial residual profile |
| `frame_map_from_stats(setup, stats, rings) -> FrameMap` | `frames` | the frame map from the sums of pass A |
| `fit_frame_model(D, P, N) -> FrameModel` | `frame_model` | the additive table B and the scale table S = 1 + a of each frame |
| `frame_function(cells, model, mask)` | `frames` | the `frame_fn` of the engine for the ring mask and the frame model |
| `corrected_reconstruction(setup, *, model, mask, groups)` | `frames` | reconstruction of g (obs - B) / S with the ring mask |
| `run_frame_chain(setup, laue, *, rings, frame_model, iterations, halves, raw, options, use_gpu, keep_tables, keep_masked, progress, cancelled, log) -> FrameChainResult` | `frames` | the frame chain (checked for mmm): ring mask, frame model (3 iterations), plain orbit mean. `keep_tables=True` keeps the fitted tables in `.model`. `keep_masked=False` drops the ring-mask volume (`.masked`, with the frame model) and its halves (`.masked_halves`) |

`Volume`: `data (nh,nk,nl; NaN=unmeasured)`, `H,K,L` axes, `UB` (1/d), `counts`,
`wavelength`, `variance (nh,nk,nl; NaN=unmeasured)`, `parts` (one `Volume` per frame
group, or None). The grid may be anisotropic
(independent min/max per axis, common `dq`).

---

## 9. Output format and the measured/unmeasured distinction

A volume wrapped by `reconstruct_to_volumedata` and saved with `save_volume_h5` uses
the rspace3d HDF5 layout (`/data`, `/H`, `/K`, `/L`, `/UB`, `/M_inv`, + `wavelength`,
`cell_*`, `s` attrs), so it opens directly in `rsp_viewer` and can be passed to
`bin_volume` and `symmetrize_volume`.

Because the reconstruction records the exact number of pixels that contribute to each
voxel, the measured/unmeasured distinction is exact and needs no coverage-mask
heuristic:
- an unmeasured voxel (no contributing pixels) is NaN;
- a measured voxel with zero intensity is 0.0.

`symmetrize_volume` masks on `isfinite`, so unmeasured (NaN) voxels are excluded and
measured zeros are kept.

### Variance and `/uncertainty`

The engine also calculates the variance (σ²) of each voxel value. A voxel value is
the mean of the N pixels that contribute to it:

    I_voxel = Σ_p g_p r_p / N

Here r_p is the raw count of pixel p and g_p is its correction factor (solid angle
and polarisation, 1 without corrections). The raw counts are Poisson. Thus the
variance of the voxel value is:

    σ² = Σ_p g_p² max(r_p, 1) / N²

The floor of 1 count per pixel is the same floor as the Poisson floor of the outlier
rejection. A voxel with N = 0 has a NaN variance. The engine keeps a third float64
accumulator for Σ g² max(r, 1). The accumulation thus needs 20 bytes per voxel
(float64 sum, int32 count, float64 sum of squares).

`reconstruct_to_volumedata` puts the variance in `VolumeData.variance` and sets
`metadata['variance_model'] = 'poisson_counts'`. `save_volume_h5` writes the
dataset `/uncertainty` = √variance (float32, NaN = unmeasured). `load_volume_h5`
reads it back as `variance = uncertainty²`. The attribute `sigma` is a different
value: the outlier threshold of the symmetrisation. `bin_volume` weights each voxel
with its pixel count.
Thus a binned value is equal to the value of a reconstruction with the larger
voxel, and the binned variance is Σ N_i² σ_i² / (Σ N_i)².

The unwarp route (`load_unwarp_folder`) uses a different model,
`'poisson_stored_units'`: the stored `.img` values are treated as Poisson counts,
with the variance max(I, 1) per pixel.

> Viewer compatibility: the h5 file must carry a non-zero `wavelength` attribute and
> the UB in CrysAlisPro's λ-scaled convention (`UB_stored = UB_1d · λ`). Without the
> wavelength, the viewer computes `UB/wavelength → NaN` and shows an empty plane.
> `reconstruct_to_volumedata` followed by `save_volume_h5` takes care of both.

---

## 10. Assumptions and limitations

The calibration is instrument-agnostic only within the standard rotation experiment,
which means:
- a flat area detector (a curved detector would need a different projection);
- a single-axis rotation scan (φ or ω; a multi-axis scan would need per-frame
  orientations rather than one oscillation axis);
- a monochromatic beam.

Other caveats:
- The calibration needs the tabbin and enough cleanly indexed peaks spread over
  enough frames (I19-2: 2563, I15: 1755). A very sparse scan could leave the fit
  under-constrained.
- The tabbin binary layout can vary between CrysAlisPro versions; `read_tabbin`
  validates the layout and raises an error on a mismatch rather than misreading the
  file.
- For the polarisation correction, the E-vector is taken perpendicular to the beam and
  to the fitted oscillation axis (`beam x osc_axis`, i.e. horizontal for a vertical
  rotation axis). The lab frame of the tabbin fit is defined only up to a rotation
  about the beam, so neither the detector fast axis nor lab +X is physically anchored,
  and the polarisation factors for two orthogonal E-vector directions differ by up to
  ~2x at the detector edges. For an instrument with a horizontal rotation axis,
  override the E-vector with `corrections={'horizontal': vector}`.

Limits of the frame tools (section 12):
- The frame chain (section 12) was validated with Laue group mmm and
  0.2-degree frames (I19-2 and I15 data). Other Laue groups and frame widths
  work, but they are not validated.
- Other Laue groups were not checked on real data. The prediction uses the
  orbit members of the Laue group without the identity. A test on synthetic
  data gave a smaller error for 2/m, 4/mmm and m-3m. For Laue group -1 the
  same test showed no gain from the chain.
- Other frame widths were not checked. The method scales its frame windows
  with 0.2 / width.
- Other detectors and grids that are not symmetric about 0 were not checked.

---

## 11. Module map

```
rawrecon/
  geometry.py    FlatDetector, detect_peaks, index_frame, _axis_rot,
                 find_cbf_frames, find_crysalis_par, read_crysalis_par,
                 orient_from_frame (per-frame auto-index + quality gate)
  corrections.py pixel_corrections (solid-angle + polarisation; Lorentz via
                 count-normalisation)
  engine.py      Volume, reconstruct_volume[_gpu], reconstruct_dataset,
                 reconstruct_to_volumedata, bragg_registration_rms, has_cupy,
                 ReconSetup, prepare_setup, gpu_memory_bytes,
                 RunSpec, reconstruct_runs (several runs, one accumulator)
  bruker.py      Bruker .sfrm frames (section 13): read_sfrm, parse_header,
                 BrukerDetector, goniometer, find_sfrm_runs, discover_runs,
                 read_p4p, write_p4p, read_cap_par, read_orientation,
                 estimate_dark, prepare_bruker, reconstruct_bruker,
                 bruker_volumedata, main (command line)
  tabbin.py      read_tabbin, find_tabbin
  calibrate.py   geometry_from_tabbin, FittedGeometry, _ground_mapping
  rings.py       PixelPolar, ring_statistics, detect_rings, RingMask
  frame_model.py ModelOptions, fit_frame_model, FrameModel, interp_B, interp_S
  frames.py      FrameCells, predict_frame, leave_one_out_median,
                 frame_statistics, frame_map, frame_map_from_stats,
                 frame_function, corrected_reconstruction, run_frame_chain,
                 FrameStats, FrameMap, FrameChainResult
```

## 12. Frame tools

The frame tools use the frames again after the reconstruction. They find
contamination that changes from frame to frame, for example powder rings of
a wire or a sample holder that is in the beam for some frames, an additive
background in some frames, or a shadow. They need the `ReconSetup` of the
dataset (`reconstruct_dataset(..., keep_setup=True)` puts it in
`info['setup']`), so no new geometry fit is necessary. `prepare_setup` also
gives the setup. `info['setup']` is not a JSON value. Remove it before you
serialise `info`, for example `{k: v for k, v in info.items() if k != 'setup'}`.

With a frame selection (`frames=`), the setup holds only the selected frames.
All frame tools then see only these frames, in scan order. The ring
detection uses a running median over the frames, so it runs over the joined
groups of a selection. The rows of the frame map are the selected frames
without the omitted frames. The split into halves uses the parity of the
frame numbers of the selected frames.

The frame chain is: ring mask, frame model (3 iterations), plain orbit mean
(`run_frame_chain`).

```python
from rspace3d import rawrecon
from rspace3d.volume_builder import save_volume_h5

vol, info = rawrecon.reconstruct_dataset(folder, use_tabbin=True, halves=True,
                                         keep_setup=True)
setup = info['setup']
# Use the Laue group of your sample. Only mmm was checked on real data.
res = rawrecon.run_frame_chain(setup, 'mmm', raw=vol, halves=True, log=print)
save_volume_h5('sample_frame_tools.h5', res.volume)   # metadata: frame_tools, frame_correction
```

Only Laue group mmm was checked on real data (see the limits at the end of
section 10).

The chain has these steps:

1. Ring detection. One pass measures the trimmed mean of each 1-pixel annulus
   and of each 30-degree sector of it in each frame. Narrow peaks at 4 or more
   radii in a frame are powder rings if they have the same time course and
   show in many azimuth sectors. A ring must show in at least 5 of the 12
   sectors, or in 60 % of the valid sectors if that is fewer (minimum 2).
   The mask covers each ring band in the frames of its event. The time
   background is a running median over 201 frames (0.2-degree frames). Thus
   the detector needs frames without the rings before or after the ring event
   in the given frames. If all frames have the rings, it finds no ring. The
   ring mask depends on the frames that you give. Check the number of ring
   frames when you change the frame range.
2. The volume with the ring mask. A masked pixel is not used.
3. Three iterations of the frame model. The prediction is the median of the
   other orbit members of each voxel. Pass A compares each frame with the
   prediction in 5-degree sectors and 1-pixel radial bins. The fit finds a
   scale S = 1 + a for each frame and sector and an additive table B for each
   frame, sector and radial bin. The thresholds come from the scatter of the
   data over the frames, so clean frames get no correction. The corrected
   volume uses g (obs - B) / S for each pixel. Each iteration fits the tables
   again from the original frames.
4. The plain orbit mean (equal weights, no rejection) in the Laue group that
   you give.

The variance of a corrected pixel is g² max(obs, 1) / S² (Poisson variance of
the raw count). The error of the model is not in the variance.

`frame_map(setup, volume, laue)` gives the agreement of each frame and sector
with a first average and the radial residual profile. `FrameMap.excess` keeps
the observed / predicted sums of each frame and sector. The display value
(`FrameMap.normalised()`) is this ratio divided by its median over the frames
of the same sector: 1 means agreement with the other frames. `summary()`
counts the frames whose median normalised ratio over the sectors differs from
1 by more than 10 %. A cell without observed counts gets the value 0.001, so
an empty frame shows at the bottom of the scale and counts as off. On real
data the ratio before the normalisation is not 1. For the full frame map of
one I19-2 scan (MAPbBr3) its median was 0.94. Each effect has a direction.
Real changes between frames and sectors lower the ratio. They were the main
cause of the 0.94. The cause of the slow change in this scan is not known.
Absorption or a shadow are possible causes, not tested. The orbit median is
lower than the orbit mean. This raises the ratio (about +2.5 % in a synthetic
test). Cells at Bragg nodes have a low median ratio and a long upper tail,
because a peak is in only a few frames. The fit of the frame model first removes the median over
the frames of the residual of each cell and of the scale of each sector. Thus
an offset that is the same in all frames does not change the fit.
`RingMask.from_bands(setup, [(centre, half_width)], unit='q')` makes a mask
from ring bands that you know. The frame-window sizes of the method are for
0.2-degree frames. For another frame width the method scales them with
0.2 / width. This scaling is not validated.

Memory: pass A keeps 6 bytes per frame, sector and radial bin on the host
(about 1.3 GB for 1735 frames and 1785 radial bins). The table fit needs more
memory than the tables. Measured case (GPU, 1735 frames, 1785 radial bins,
grid 297 x 297 x 241, `keep_tables=True`, no `raw`, no halves): the peak
resident memory of the process was 6.0 GB above the memory before
`run_frame_chain`. The peak is in the table fit. Between the passes the
chain held 3.1 to 3.4 GB. The frames are streamed.
The GPU holds the model volume, the pixel vectors (12 bytes per pixel) and
the temporary arrays of one frame.

## 13. Bruker .sfrm frames

`rawrecon/bruker.py` reconstructs the frames of a Bruker APEX data collection
(PHOTON II, kappa goniometer) without CrysAlisPro or SAINT. All selected runs
`<stem>_<run>_<frame>.sfrm` of a folder go into one volume.

```bash
python -m rspace3d.rawrecon.bruker FOLDER --orient FILE --runs 14-24 \
    --range 8 --step 0.025 --substeps 4 --out vol.h5
# options: --component N (twin component of a .p4p), --dark auto|ADU,
#          --geometry header|p4p|FILE.p4p|FILE.json, --saturation N,
#          --no-corrections, --cpu, --device N, --stem STEM
```

```python
from rspace3d.rawrecon import bruker
from rspace3d.volume_builder import save_volume_h5
vol, info = bruker.reconstruct_bruker(folder, orient='x.p4p', runs='14-24',
                                      ranges=((-8, 8),) * 3, step=0.025, substeps=4)
save_volume_h5('vol.h5', bruker.bruker_volumedata(vol, info))
```

In the GUI (`rspace3d-reconstruct`), a folder with `.sfrm` frames and no `.cbf`
frames opens in Bruker mode; the settings are on the Advanced page (*Bruker
frames*). The frame tools are not available in Bruker mode.

**What comes from where.** Scan angles, scan axis, frame width, exposure time,
wavelength, image size and the detector geometry come from the `.sfrm`
headers: `ANGLES` (2theta, omega, phi, chi at the start of the frame), `AXIS`
(2 = omega, 3 = phi), `INCREME`, `CUMULAT` (exposure), `CENTER` (beam centre at
2theta = 0), `DISTANC` (second value, cm), `DETTYPE` (pixels per cm at 512 rows,
scaled by `NROWS` / 512), `DETPAR` (the SAINT detector corrections X-Cen, Y-Cen
in pixels and Dist in cm, added to the centre and the distance, then pitch,
roll, yaw in deg), `WAVELEN` (first value) and `AUTORNG` (saturation level).
The detector geometry can come from a `.p4p` instead (see *Detector geometry*
below). The angle of frame n of a run is the
`ANGLES` value of the first frame plus (n - first) x `INCREME`; the headers of
the first and last frames are checked at discovery and the header of each
frame is checked when it is read (0.01 deg tolerance), so a frame with a wrong
number stops the run. CrysAlisPro stores omega runs in reverse frame order and
flips the images, so nothing of the CrysAlisPro `.run` file is used.

**Geometry (SAINT convention).** Lab: beam +X, Z up. G = Rz(omega) Rx(-chi)
Rz(-phi). Omega scan: axis lab Z, sense +1. Phi scan: axis Rz(omega) Rx(-chi) Z,
sense -1. R0 = G at the start of frame 1. The detector swings by 2theta about
Z; XD runs along -Y and YD along +Z at 2theta = 0; the tilts rotate the
detector about the sample, Rz(yaw) Ry(pitch) Rx(-roll). fabio row 0 is the top
row of the detector, so `read_sfrm` flips the rows (row index = YD).

**Orientation.** `.p4p` / `.spin`: UB = rows ORT1, ORT2, ORT3 (component n >= 2:
ORT1n, ORT2n, ORT3n), v = UB hkl in 1/A in the goniometer frame at zero angles.
`ZEROS` of a component are not applied (a warning is given if they are not 0).
A diagonal ORT matrix (the 10 A placeholder of a CELL_NOW harvest) is refused.
CrysAlisPro `.par` of the imported frames: UB = diag(-1, -1, 1) UB_cap / lambda,
lambda from `CRYSTALLOGRAPHY WAVELENGTH` or, for `MO` and the like, the
K-alpha mean (2 A1 + A2) / 3 of its wavelength line. `write_p4p` writes a
minimal `.p4p` (1 to 8 components, no detector rows).

**Detector geometry.** The user selects it (`geometry=`, `--geometry`, GUI
*Detector geometry*):

| Choice | Source |
|---|---|
| `header` (default) | `CENTER`, `DISTANC`, `DETPAR` of each run's frames |
| `p4p` | `ADPAR` and `ADCOR` of the orientation `.p4p`, for example the geometry that SAINT refined |
| a `.p4p` / `.spin` file | `ADPAR` and `ADCOR` of that file |
| a JSON file or a dict | `dist` (cm), `xc`, `yc` (pixels), `pitch`, `roll`, `yaw` (deg), optional `ppc` (pixels/cm), at the top level or under `geometry`, for example a geometry refined with another program |

`ADPAR` holds the nominal beam centre X, Y at 2theta = 0 (pixels), the distance
(cm) and the frame size; `ADCOR` holds the SAINT "Detector corrections"
X-Cen, Y-Cen (pixels), Dist (cm), Pitch, Roll, Yaw (deg), the same layout as
`DETPAR`. SAINT refines the centre and the distance as these corrections, so
they are added: xc = X + X-Cen, yc = Y + Y-Cen, dist = distance + Dist. The
pixel size always comes from the frame header, and 2theta from each run. Refused:
the `ADPAR` placeholder 512, 512, 5.0 of a CELL_NOW harvest, a frame size that
is not the size of the frames, `ADCOR2` ... rows that differ from `ADCOR`, and a
run selection with more than one header distance (one file holds one
position). The log prints the chosen geometry next to the header geometry and
says when the two are the same (a `.p4p` that was not refined).

**Pixels.** Value = (raw - dark) / exposure x 1 / (P cos^3 alpha), with
P = (1 + cos^2 2theta) / 2 (unpolarised beam) and alpha the angle between the
ray and the normal of the swung, tilted detector (`corrections.pixel_corrections`
assumes the normal along the beam, which is wrong for a swung detector).
Pixels with 0 counts or at or above the saturation level are not used. Each
frame is read once and deposited at `substeps` angles
(j + (s + 0.5) / substeps) x `INCREME` after the start of the run. All runs go
into one accumulator (`engine.reconstruct_runs`); the variance follows the
engine rule max(raw, 1) (gain g)^2 per deposit. The raw counts are ADU with a
dark pedestal, not photons, and the sub-angle deposits of one pixel are not
independent, so this variance is a relative measure only.

**Dark level.** `dark='auto'` (default) takes, for each exposure time, the
median of the beamstop shadow (6 px around the direct beam, in 3 frames of each
run) if the shadow is darker than the ring 20-40 px around it; otherwise the
25th percentile of the pixels, which is approximate. A number overrides it.

**Validation** (MAPbBr3 100 K, lab Bruker D8, runs 14-24, pseudo-cubic UB,
+-8 r.l.u., step 0.025, 4 sub-angles): an earlier reconstruction of the same
data, made run by run with a separate script and the same geometry and dark
level, gives the same volume. The measured voxels are the same (61.8110 %,
0 voxels differ), the pixel count is the same in every voxel, and the
intensities of the 100,000 strongest voxels agree to 1.2e-7 (relative); Bragg
registration RMS 0.1008 r.l.u. in both. The single pass takes 33 s on one
RTX 3090 (the run-by-run script: 344 s).
`tests/test_bruker.py` forward-simulates spots for an omega and a phi run at
non-zero 2theta, chi and detector tilts; a wrong scan sense, a wrong chi sign
or a missing row flip each fail the test.

**Limits.** Only omega and phi scans. The tilt model (rotation about the
sample) was checked by the refinement of one dataset, not against the SAINT
code. The frame headers of the validation dataset give a beam centre 2 px
from the refined centre. With the header geometry the strongest reflections
of the six twin states are 0.006-0.018 r.l.u. (median) farther from the
positions predicted by the refined twin matrices, and their peak-to-background
contrast is 17-28 % lower. The twin matrices were refined together with that
geometry, so these two numbers favour it. Two measures without predicted
positions agree: with the header geometry the 1,000 brightest voxels are 26 %
lower, and for 2,000 peaks found in each volume the ratio of the peak maximum to
the sum of its 5 x 5 x 5 box is 20 % lower. The Bragg registration RMS is lower
with the header geometry (0.0945 against 0.1008 r.l.u.), but it measures the
distance of the brightest voxels from integer pseudo-cubic nodes, which the
twin splitting of this crystal also sets.
The detector corrections X-Cen, Y-Cen, Dist (`DETPAR`, `ADCOR`) are added to
the nominal values, as the SAINT listing names them; they are 0 in the frames
and in the SAINT `.p4p` of the validation dataset, so the sign was not checked
on real data. No `.p4p` with a SAINT-refined detector geometry was available
(the SAINT trial on these frames kept the header values, and the APEX
`work/*.p4p` files hold the CELL_NOW placeholder).
