# Technical Documentation — Existing Implementation

**Project:** TubesPCD — Food Estate Land Clearing, Wanam / Merauke (Sentinel-2, 2024–2026)
**Scope:** Only the code currently present in the repository: `src/`, `tests/`, and configuration files.
**Out of scope:** Planned or missing deliverables (`pipeline.ipynb`, final report, slides). Stage 7 analysis, ground truth points (rule-based, review sheets provided), and `notebooks/06_analysis_discussion.ipynb` are implemented (see Sections 10 and 13).
**Constraints:** No deep learning. Core algorithms are written from scratch in NumPy. OpenCV and scikit-image are used only for cross-validation.

**Environment:** Python, NumPy, rasterio, matplotlib, geopandas, shapely, pandas. OpenCV and scikit-image are optional and used only in tests and validation paths.

---

## Table of Contents

1. Repository Architecture & Data Flow
2. Stage 1 — Image Acquisition (`src/acquisition.py`)
3. Stage 2 — Dataset Exploration (`src/exploration.py`)
4. Stage 3 — Preprocessing (`src/preprocessing.py`)
5. Stage 4 — Processing & Segmentation (`src/segmentation.py`)
6. Stage 5 — Feature Extraction (`src/features.py`)
7. Stage 6 — Representation & Description (`src/representation.py`)
8. Unit Tests (`tests/`)
9. Computational Complexity
10. Known Limits of the Existing Code
11. Line-Number Index (Key Symbols)
12. Validation Status Summary
13. Gaps Against the Assignment Brief (Existing Repository)

---

## 1. Repository Architecture & Data Flow

### 1.1 Directory Layout (Existing)

```
TubesPCD/
├── data/
│   ├── raw/                              # 10 Sentinel-2 scene folders: Wanam01_YYYY-MM-DD
│   │   ├── Wanam01_2024-10-21/           # before (EDA recommendation)
│   │   ├── Wanam01_2026-08-17/           # after  (EDA recommendation)
│   │   ├── Wanam01_2024-10-26/
│   │   ├── Wanam01_2025-11-25/
│   │   ├── Wanam01_2026-07-13/
│   │   ├── Wanam01_2026-07-23/
│   │   ├── Wanam01_2026-07-28/
│   │   ├── Wanam01_2026-07-30/
│   │   ├── Wanam01_2026-08-12/
│   │   └── Wanam01_2026-10-11/
│   ├── processed/eda/                    # EDA outputs only
│   ├── ground_truth/aoi_wanam.geojson    # AOI polygon (EPSG:4326)
│   └── raw.zip
├── src/
│   ├── acquisition.py       # Stage 1   (63 lines)
│   ├── exploration.py       # Stage 2   (170 lines)
│   ├── preprocessing.py     # Stage 3   (935 lines)
│   ├── segmentation.py      # Stage 4   (1093 lines)
│   ├── features.py          # Stage 5   (1502 lines)
│   └── representation.py    # Stage 6   (1508 lines)
├── tests/
│   ├── test_stage3_4.py     # 355 lines — unit + integration, Stages 3–4
│   └── test_stage5_6.py     # 369 lines — unit + integration, Stages 5–6
├── notebooks/
│   ├── 04_preprocessing_segmentation.ipynb
│   └── 05_features_representation.ipynb
├── reports/
│   ├── proposal.md
│   ├── bibliography.md
│   ├── eda/
│   ├── stage3_4/
│   └── stage5_6/
├── logs/contribution.md
├── README.md
├── AGENTS.md
└── requirements.txt
```

### 1.2 Pipeline Orchestration

No single `run_all.py` exists. Each stage is an orchestrator function that consumes the dataclass output of the previous stage:

```
Stage 3: run_preprocessing_pipeline(before_dir, after_dir, aoi_path, ...)  -> PreprocessedPair
Stage 4: run_segmentation_pipeline(preprocessed=prep, ...)                  -> SegmentationResult
Stage 5: run_feature_extraction_pipeline(preprocessed, segmentation, ...)   -> FeatureExtractionResult
Stage 6: run_representation_pipeline(preprocessed, segmentation, features, ...) -> RepresentationResult
```

Each orchestrator accepts optional `output_dir`, `output_csv_path`, or `output_geojson_path` arguments to persist artifacts. Stage 1 and Stage 2 are invoked as library functions and are not chained by an orchestrator.

### 1.3 Data Flow Diagram

```
raw scenes (B02,B03,B04,B08,SCL) x2 dates
        │
        ▼  Stage 3  crop → align → SCL mask → percentile stretch → PIF normalization
PreprocessedPair (float32 bands, bool masks, RGB composites)
        │
        ▼  Stage 4  NDVI/NDWI → change maps → loss score → Otsu | Adaptive → morphology → CCL
SegmentationResult (labels, clean masks, comparisons)
        │
        ▼  Stage 5  per-patch shape, spectral, GLCM, LBP, separability
FeatureExtractionResult (~50 fields per patch)
        │
        ▼  Stage 6  Moore contour → Freeman → signature → Fourier → GeoJSON → maps
RepresentationResult (CSV, GeoJSON, PNG)
```

---

## 2. Stage 1 — Image Acquisition (`src/acquisition.py`)

**Purpose:** Define AOI geometry and acquisition metadata. Pure data containers, no image processing.

### 2.1 Dataclasses

**`AOI`** (frozen dataclass)

- Fields: `name`, `min_lon`, `min_lat`, `max_lon`, `max_lat` (all `float`).
- Property `.geojson` returns a GeoJSON `Feature` with a single `Polygon` ring:

```
[[min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat], [min_lon, max_lat], [min_lon, min_lat]]
```

**`Acquisition`** (frozen dataclass)

- Fields: `date: str` (YYYY-MM-DD), `satellite: str` (`"Sentinel-2"` or `"Landsat-8/9"`), `path: Path`, `bands: list[str]`.

**Instance:** `MERAUKE_AOI` (line 52) is a placeholder rectangle at lon 140.0–140.2, lat −8.5 to −8.3. The real Wanam AOI is loaded from `data/ground_truth/aoi_wanam.geojson` by Stage 3, not from this constant.

### 2.2 Notes

- Satellite download is manual (Copernicus Data Space / USGS). This module does not download anything.
- Bands of interest: B02 (Blue), B03 (Green), B04 (Red), B08 (NIR). SCL is used for cloud masking.

---

## 3. Stage 2 — Dataset Exploration (`src/exploration.py`)

**Purpose:** Per-band descriptive statistics, histograms, SCL cloud detection, and before/after visual comparison.

### 3.1 Data Structures

- **`BandStats`**: `band_name`, `min`, `max`, `mean`, `std`, `median`, `pct_2`, `pct_98`, `nodata_count`, `valid_count`.
- **`CloudStats`**: `total_pixels`, `cloud_pixels`, `cloud_percentage`, `cloud_shadow_pixels`, `cirrus_pixels`.

### 3.2 Functions

| Function | Operation |
|----------|-----------|
| `read_band(path, band_index=1)` | Opens a GeoTIFF with `rasterio`, reads as `float32`, converts nodata → `NaN`. |
| `compute_band_stats(data, band_name)` | min/max/mean/std/median/p2/p98 over non-NaN pixels; counts nodata and valid pixels. |
| `detect_cloud_from_scl(scl_path)` | Reads SCL as `int16`; returns `CloudStats`. |
| `plot_histogram(data, band_name, save_path)` | 50-bin histogram over valid pixels, saved with matplotlib. |
| `compare_temporal(before_path, after_path, band_index, band_name, save_path)` | Side-by-side `imshow` with shared `vmin`/`vmax` for radiometric comparability. |
| `explore_scene(scene_path, band_names)` | Iterates bands of one scene and returns a list of `BandStats`. |

### 3.3 SCL Cloud Logic in Stage 2

Stage 2 uses a narrower definition than Stage 3 (see Section 10).

| SCL Class | Meaning | Stage 2 Mask |
|-----------|---------|--------------|
| 3 | Cloud shadow | `scl == 3` → `shadow_pixels` |
| 8 | Cloud medium probability | `scl ∈ {8, 9}` → `cloud_pixels` |
| 9 | Cloud high probability | `scl ∈ {8, 9}` → `cloud_pixels` |
| 10 | Thin cirrus | `scl == 10` → `cirrus_pixels` |

```
cloud_pixels   = count(scl ∈ {8, 9})          # np.isin(scl, [8, 9])   exploration.py:94
cirrus_pixels  = count(scl == 10)             #                        exploration.py:95
shadow_pixels  = count(scl == 3)              #                        exploration.py:96
cloud_pct      = 100 × cloud_pixels / total_pixels
```

---

## 4. Stage 3 — Preprocessing (`src/preprocessing.py`, 935 lines)

**Purpose:** Crop to AOI, align grids, mask clouds and invalid pixels with SCL, percentile-stretch for display, and apply temporal radiometric normalization. All core math is NumPy from scratch.

### 4.1 Constants

| Constant | Line | Value |
|----------|------|-------|
| `REQUIRED_BANDS` | 49 | `("B02", "B03", "B04", "B08")` |
| `SCL_PALETTE` | 52 | 12-entry dict: class ID → RGB preview color |
| `CLOUD_CLASSES` | 82 | `(3, 8, 9, 10)` — shadow, medium/high cloud, cirrus |
| `INVALID_CLASSES` | 83 | `(0, 1, 2)` — no data, saturated/defective, dark area |
| `WATER_CLASS` | 84 | `6` |

`SCL_PALETTE` entries (RGB):

```
0 No data (0,0,0)            1 Saturated (255,0,0)        2 Dark area (47,47,47)
3 Cloud shadow (128,128,128) 4 Vegetation (0,160,0)       5 Bare soil (255,230,90)
6 Water (0,0,255)            7 Unclassified (100,50,0)    8 Cloud medium (192,192,192)
9 Cloud high (255,255,255)   10 Thin cirrus (100,200,255) 11 Snow/ice (255,150,255)
```

### 4.2 Scene Discovery

`discover_scene_files(scene_dir)` (line 151):

- Scans a folder named `Wanam01_YYYY-MM-DD`.
- Band regex: `_(B\d{2})_(Raw)\.tiff?$`. Extracts `B02`–`B08`, `B8A`, `B11`, `B12`.
- Fallback simple names: `B04.tif`, `S2_B04.tif`.
- SCL is matched by substring `scene_classification` or suffix `_scl.tiff`.
- Returns `SceneFiles(scene_id, date_str, directory, bands: dict, scl_path)`.

### 4.3 AOI Loading & Cropping

`load_aoi_geometries(aoi_path)`:

- Parses GeoJSON in any of: Feature, FeatureCollection, Polygon, MultiPolygon.
- Reads the source CRS from `crs.properties.name` (default EPSG:4326).
- Returns a list of geometry dicts and the CRS string.

`crop_raster_to_aoi(raster_path, aoi_path, nodata_value=np.nan, all_touched=False)`:

- Reprojects AOI geometry to the raster CRS with `rasterio.warp.transform_geom`.
- Calls `rasterio.mask.mask(src, geoms, crop=True, all_touched=all_touched, nodata=fill_val)`.
- Output: `(H, W)` for one band or `(C, H, W)` for multi-band, plus updated profile.
- Float bands: nodata → `NaN`.

### 4.4 Grid Alignment

`align_array_to_reference(source_array, source_profile, reference_profile, resampling="bilinear", dst_nodata=np.nan)`:

- Identity check: same CRS, same `(height, width)`, and `np.allclose(transform[:6], atol=1e-6)`.
- Identical grid → returns a copy.
- Otherwise → `rasterio.warp.reproject` per channel.
- Resampling: `bilinear` for continuous reflectance; `nearest` for SCL class labels (categorical data must not be interpolated).
- Accepts `(H, W)` and `(C, H, W)`.

### 4.5 SCL Decoding & Masks

`decode_scl_rgb(rgb, allow_nearest_fallback=False, max_color_dist=15.0)` (line 347):

- Input `(3, H, W)` or `(H, W, 3)`.
- If `max ≤ 1.5`, scales by 255 to 8-bit.
- For each `(class_id, color)` in `SCL_PALETTE`, exact RGB match assigns the class ID.
- Unmatched pixels → `-1`. If `allow_nearest_fallback`, assigns the nearest palette color by Euclidean distance when it is within `max_color_dist`.

`build_scl_masks(scl_classes, cloud_classes=CLOUD_CLASSES, invalid_classes=INVALID_CLASSES)` (line ~401):

```
cloud_mask   = isin(scl, cloud_classes)                 # {3, 8, 9, 10}     preprocessing.py:413
invalid_mask = isin(scl, invalid_classes) | (scl < 0)   # {0, 1, 2} or undecoded  :414
water_mask   = (scl == WATER_CLASS)                     # 6                  :415
valid_mask   = ¬cloud_mask & ¬invalid_mask
```

`apply_cloud_mask(band, valid_mask, fill_value=np.nan)`:

```
out[~valid_mask] = fill_value
```

### 4.6 Contrast Stretching (from scratch)

`contrast_stretch_percentile(image, p_low=2.0, p_high=98.0, valid_mask=None)`:

```
per channel C:
  low  = percentile(C[valid], p_low)
  high = percentile(C[valid], p_high)
  C_out = clip((C − low) / (high − low), 0, 1)
  C_out[~finite] = 0
```

- If `high − low ≤ 1e-12`, the output is all zeros (flat channel).
- Accepts 2D and `(H, W, C)` arrays; stretch is per channel for 3D input.

`contrast_stretch_minmax(image)`: special case with `p_low=0`, `p_high=100`.

`make_rgb_composite(red, green, blue, p_low=2, p_high=98, valid_mask=None)`:

- Stacks `(B04, B03, B02)` → `(H, W, 3)` float32 → percentile stretch → True Color in `[0, 1]`.

### 4.7 Temporal Radiometric Normalization (from scratch)

Goal: map the *after* scene onto the radiometry of the *before* scene using pixels that did not change.

#### 4.7.1 PIF (Pseudo-Invariant Feature) Selection

`select_pif_mask(before_band, after_band, valid_mask, diff_quantile=0.50, min_pif_pixels=100)` (line 509):

```
med_b    = median(before[valid])
med_a    = median(after[valid])
residual = |(after − med_a) − (before − med_b)|      # centered absolute deviation
threshold = quantile(residual[valid], diff_quantile)  # default median
pif_mask = valid & (residual ≤ threshold)
```

- If `count(pif_mask) < min_pif_pixels`, falls back to all valid pixels.
- The centered residual removes the global brightness shift between dates, so pixels whose *relative* change is small (stable land, water, forest) are kept. Land-clearing pixels have large residuals and are excluded from the fit.

#### 4.7.2 Three Normalization Methods

`normalize_temporal_band(before, after, valid_mask, method, band_name, pif_mask=None, clip_range=(0.0, 1.5))` (line 559):

| Method | Gain | Offset |
|--------|------|--------|
| `pif_linear` (default) | OLS on PIF: `gain = cov(x, y) / var(x)`, clipped to `[0.2, 5.0]` | `offset = mean_y − gain · mean_x` |
| `zscore` | `gain = std(before) / std(after)` | `offset = mean(before) − gain · mean(after)` |
| `robust` | `gain = IQR(before) / IQR(after)` | `offset = median(before) − gain · median(after)` |

Here `x` is the *after* value and `y` is the *before* value, so `gain · after + offset ≈ before`.

```
normalized = clip(after · gain + offset, clip_range[0], clip_range[1])
non-finite input → NaN
```

Quality metrics on PIF pixels (`NormalizationStats`): `rmse_before`, `rmse_after`, `corr_before`, `corr_after`.

### 4.8 Output Structure

**`PreprocessedPair`** dataclass:

| Field | Type | Shape / Notes |
|-------|------|---------------|
| `bands_before` | `dict[str, ndarray]` | float32, `H×W` |
| `bands_after_raw` | `dict[str, ndarray]` | float32, `H×W`, before normalization |
| `bands_after_norm` | `dict[str, ndarray]` | float32, `H×W`, after PIF normalization |
| `scl_before`, `scl_after` | `ndarray` or `None` | int16, `H×W` |
| `valid_mask_before`, `valid_mask_after`, `common_valid_mask` | `bool` | `H×W` |
| `water_mask` | `bool` | `H×W` |
| `rgb_before_stretched`, `rgb_after_stretched` | float32 | `(H, W, 3)` in `[0, 1]` |
| `profile` | `dict` | rasterio profile (transform, CRS, dimensions) |
| `norm_stats` | `list[NormalizationStats]` | one entry per band |

### 4.9 Orchestrator

`run_preprocessing_pipeline(before_scene_dir, after_scene_dir, aoi_path, bands=REQUIRED_BANDS, norm_method="pif_linear", output_dir=None)` (line 747):

1. Discover scene files for before and after.
2. Validate that all required bands are present.
3. Build the reference grid from before/B04, cropped to the AOI.
4. Crop and align every band to the reference grid.
5. Decode SCL, build masks, compute `common_valid_mask` and `water_mask`.
6. Apply the cloud mask to all bands.
7. Normalize after-bands against before-bands, per band (PIF-linear by default).
8. Build True Color composites (B04, B03, B02) with percentile stretching.
9. Optional: save GeoTIFFs (deflate-compressed float32, nodata = `NaN`; masks as uint8, nodata = 255).

---

## 5. Stage 4 — Processing & Segmentation (`src/segmentation.py`, 1093 lines)

**Purpose:** Spectral indices, change detection, two thresholding methods (Otsu and Adaptive, both from scratch), binary morphology (from scratch), and connected component labeling (from scratch). The library is used only for cross-checks.

### 5.1 Data Structures

- **`OtsuResult`**: `threshold_uint8`, `threshold_score`, `between_class_variance`, `mask`, `implementation`.
- **`AdaptiveResult`**: `window_size`, `offset_c`, `min_score`, `local_mean`, `mask`, `implementation`.
- **`MaskComparison`**: `name_a`, `name_b`, `pixels_a`, `pixels_b`, `area_a_ha`, `area_b_ha`, `intersection`, `union`, `iou`, `dice`, `agreement_percent`.
- **`SegmentationResult`**: `ndvi_before/after`, `ndwi_before/after`, `delta_ndvi`, `delta_ndwi`, `loss_score`, `loss_uint8`, `analysis_mask`, `otsu_scratch`, `adaptive_scratch`, `otsu_clean`, `adaptive_clean`, `otsu_labels`, `adaptive_labels`, `otsu_n_patches`, `adaptive_n_patches`, `pixel_area_m2`, `comparisons`, `library_checks`.

### 5.2 Spectral Indices

`_normalized_difference(band_a, band_b)`:

```
out = clip((a − b) / (a + b), −1, 1)     # guard |a + b| > 1e-6, NaN-safe
```

- `compute_ndvi(red, nir)` = `(B08 − B04) / (B08 + B04)`
- `compute_ndwi(green, nir)` = `(B03 − B08) / (B03 + B08)` (McFeeters, 1996)

### 5.3 Change Detection

`compute_change_maps(ndvi_before, ndvi_after, ndwi_before, ndwi_after, valid_mask, scl_water_mask, ndwi_water_threshold=0.20, min_initial_ndvi=0.30)` (line 155):

```
finite        = valid & isfinite(ndvi_b) & isfinite(ndvi_a) & isfinite(ndwi_b) & isfinite(ndwi_a)
water         = (ndwi_before > 0.20) | scl_water_mask            # SCL class 6
analysis_mask = finite & ¬water

delta_ndvi = ndvi_after − ndvi_before          (finite pixels only)
delta_ndwi = ndwi_after − ndwi_before          (finite pixels only)

raw_loss   = clip(−delta_ndvi, 0, 2)           # vegetation loss magnitude
init_veg   = ndvi_before ≥ 0.30
loss_score = where(analysis_mask & init_veg, raw_loss, 0)
loss_score = NaN outside analysis_mask
```

The loss score is high only where vegetation was present before (`NDVI_before ≥ 0.30`) and declined. Water is excluded twice: by NDWI and by the SCL water class.

`quantize_score_uint8(score, max_score=1.0, valid_mask=None)`:

```
scaled = clip(nan_to_zero(score) / max_score, 0, 1) × 255
q      = round(scaled).astype(uint8)       # invalid → 0
```

This 8-bit image is the input to Otsu, which expects a histogram over 256 levels.

### 5.4 Core Algorithm #1 — Otsu Thresholding (from scratch)

`otsu_threshold_scratch(image_uint8, valid_mask=None, max_score=1.0, ignore_zero=False)` (line 232):

**Histogram and probabilities**

```
hist = bincount(vals, minlength=256).astype(float64)
p_i  = hist / N
intensities = arange(256)
```

**Cumulative terms**

```
ω₀(t)       = cumsum(p_i)[0..t]            # background probability
ω₁(t)       = 1 − ω₀(t)                    # foreground probability
cum_mean(t) = cumsum(intensities · p_i)[0..t]
μ_T         = cum_mean[−1]                 # global mean
```

**Between-class variance** (algebraically equivalent forms)

```
σ_B²(t) = ω₀ · ω₁ · (μ₀ − μ₁)²
        = (μ_T · ω₀ − cum_mean)² / (ω₀ · ω₁)
```

**Threshold selection**

```
t* = argmax_t σ_B²(t)
```

On a flat plateau (several bins with the same maximum), the midpoint bin is used, which matches OpenCV and scikit-image.

**Segmentation:** `mask = valid & (image > t*)`.

**Cross-validation:** `cv2.threshold(vals, 0, 255, THRESH_BINARY + THRESH_OTSU)` and `skimage.filters.threshold_otsu(vals)`.

### 5.5 Core Algorithm #2 — Adaptive Thresholding (from scratch, integral image)

`adaptive_threshold_scratch(score, valid_mask=None, window_size=51, offset_c=0.08, min_score=0.15)` (line 369):

**Validation:** `window_size` must be odd and ≥ 3.

**Integral image (summed-area table)**

```
II[y+1, x+1] = Σ_{i≤y} Σ_{j≤x} I[i, j]        # built in O(H·W) with nested cumsum
S(r0:r1, c0:c1) = II[r1,c1] − II[r0,c1] − II[r1,c0] + II[r0,c0]    # O(1) box query
```

Two integral images are built:

- `clean_vals = where(mask, score, 0)` → box sums of valid values.
- `mask_float = mask.astype(float64)` → box counts of valid pixels.

Invalid pixels (NaN or cloud) inside a window contribute to neither the sum nor the count, so the local mean is not biased by invalid data.

```
local_sum(r, c)  = box sum of valid values
local_cnt(r, c)  = box count of valid pixels
local_mean(r, c) = local_sum / local_cnt      (where cnt > 0)
```

**Threshold map and foreground**

```
T(r, c) = local_mean(r, c) + offset_c
foreground = (score > T) AND (score ≥ min_score)
```

The `min_score` gate suppresses false positives in homogeneous areas where the local mean is near zero, so a small local fluctuation cannot trigger a detection.

Box queries are vectorized using advanced indexing with `np.ix_(r1, c1)` and the corresponding terms.

**Cross-validation:**

- `cv2.adaptiveThreshold(img, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, window_size, C=−offset_c)`
- `skimage.filters.threshold_local(img, block_size=window_size, method="mean", offset=−offset_c)`

### 5.6 Binary Morphology (from scratch)

`create_structuring_element(shape, radius)`:

- Disk: `{(dy, dx) : dy² + dx² ≤ r²}`
- Cross: `{(dy, dx) : |dy| + |dx| ≤ r}`
- Square: all offsets in `[−r, r]²`

Set-algebra definitions (origin at the element center):

```
A ⊖ B = { z : (B)_z ⊆ A }              # erosion: every neighbor under B is in A
A ⊕ B = { z : (B̂)_z ∩ A ≠ ∅ }          # dilation: at least one hit under reflected B
```

**Implementation:** pad the mask with `False`, iterate over the active offsets `(dy, dx)` of `B`, and combine the shifted windows with logical AND (erosion) or OR (dilation).

| Function | Definition |
|----------|------------|
| `erode_scratch(mask, se)` | erosion |
| `dilate_scratch(mask, se)` | dilation, kernel reflected as `se[::-1, ::-1]` |
| `opening_scratch(mask, se)` | `dilate(erode(mask, se), se)`: removes salt noise and thin bridges |
| `closing_scratch(mask, se)` | `erode(dilate(mask, se), se)`: fills pepper holes and narrow gaps |
| `morphological_cleanup_scratch(mask, open_radius=1, close_radius=2, se_shape="disk")` | opening then closing |

**Cross-validation:** `cv2.morphologyEx(MORPH_OPEN / MORPH_CLOSE)` and `skimage.morphology.binary_opening / binary_closing`. The test requires exact array equality.

### 5.7 Core Algorithm #3 — Connected Component Labeling (from scratch, two-pass run-length + Union-Find)

`connected_components_scratch(binary_mask, connectivity=4 | 8)` (line 617):

**Pass 1:** for each row, extract maximal horizontal runs of `True` via `np.diff` on a zero-padded row. For each run `(s, e)`:

- Search the previous row for runs that overlap or touch the interval `[s − pad, e + pad]`, where `pad = 1` for 8-connectivity and `0` for 4-connectivity.
- Assign the smallest existing label among the touching runs. If none, create a new label.
- Union all touching labels in a Disjoint Set Union with path compression.

**Pass 2:** map Union-Find roots to sequential IDs `1..K` and write a `(H, W)` int32 label matrix.

**Complexity:** `O(H·W · α(N))`, where `α` is the inverse Ackermann function. Run-based labeling avoids per-pixel BFS/DFS, which would be slow on a 2000×2000 raster.

`filter_small_components(binary_mask, min_pixels=25, connectivity=8)` (line 744):

- At 10 m resolution, 25 pixels = 2,500 m² = 0.25 ha.
- Removes components below the threshold and relabels the survivors sequentially.

**Cross-validation:** `cv2.connectedComponents` and `skimage.measure.label`. The test requires identical component counts.

### 5.8 Evaluation Metrics (Method Comparison)

`compare_binary_masks(mask_a, mask_b, name_a, name_b, valid_mask=None, pixel_area_m2=100.0)`:

```
intersection = count(A & B & valid)
union        = count((A | B) & valid)
IoU          = intersection / union
Dice         = 2 · intersection / (count(A & valid) + count(B & valid))
Agreement    = 100 · count((A == B) & valid) / count(valid)
area_ha      = count × (pixel_area_m2 / 10,000)
```

These metrics compare methods to each other (Otsu vs Adaptive, raw vs clean). They are **not** accuracy against ground truth. Ground-truth accuracy is computed separately in Stage 7 (`src/analysis.py`, `run_analysis_pipeline`) against `data/ground_truth/gt_points_wanam.geojson` and the reference rule map.

### 5.9 Orchestrator

`run_segmentation_pipeline(preprocessed, use_normalized_after=True, ndwi_water_threshold=0.20, min_initial_ndvi=0.30, adaptive_window=51, adaptive_offset_c=0.08, adaptive_min_score=0.15, morph_open_radius=1, morph_close_radius=2, min_patch_pixels=25, output_dir=None)` (line 824):

1. NDVI and NDWI for before and after. After uses `bands_after_norm` if `use_normalized_after` is true.
2. Change maps via `compute_change_maps`.
3. Quantize `loss_score` to `loss_uint8`.
4. Pixel area from the affine transform: `|transform.a × transform.e|`, default 100 m².
5. Thresholding: Otsu (scratch) on `loss_uint8`, Adaptive (scratch) on `loss_score`.
6. Morphological cleanup (scratch), then CCL filtering (scratch) → `otsu_clean`, `adaptive_clean`, labels, patch counts.
7. Comparisons: Otsu vs Adaptive (raw and clean), and raw vs clean for each method.
8. Library cross-validation: Otsu, Adaptive, morphology, and CCL (scratch vs library).
9. Optional GeoTIFF export of intermediate rasters (NDVI, NDWI, delta, loss, masks, labels).

---

## 6. Stage 5 — Feature Extraction (`src/features.py`, 1502 lines)

**Purpose:** Per-patch shape, spectral, and texture features; GLCM sensitivity analysis; class separability between cleared and intact vegetation; library validation.

### 6.1 Constants

| Constant | Line | Value |
|----------|------|-------|
| `GLCM_ANGLE_OFFSETS` | 77 | `{0: (0, 1), 45: (−1, 1), 90: (−1, 0), 135: (−1, −1)}` (E, NE, N, NW) |
| `LBP_NEIGHBOR_OFFSETS` | 85 | P=8, R=1, clockwise from top-left: `(−1,−1), (−1,0), (−1,1), (0,1), (1,1), (1,0), (1,−1), (0,−1)` |
| `SIZE_CLASS_BINS` | 92 | `(0,1,"<1 ha"), (1,5,"1–5 ha"), (5,20,"5–20 ha"), (20,100,"20–100 ha"), (100,∞,"≥100 ha")` |

### 6.2 Data Structures

- **`GLCMFeatures`**: `contrast`, `dissimilarity`, `homogeneity`, `energy`, `asm`, `correlation`, `entropy`.
- **`LBPFeatures`**: `lbp_mean`, `lbp_std`, `lbp_entropy`, `lbp_uniform_ratio`.
- **`PatchFeatureRecord`**: about 50 fields per patch. Groups: identity, area (px, m², ha), perimeter (px, m, km), shape (compactness, rectangularity, solidity, eccentricity, axes, aspect, orientation), centroid (row/col, x/y, lon/lat), bbox, spectral means, GLCM (7), LBP (4).
- **`FeatureExtractionResult`**: `method_name`, `pixel_size_m`, `pixel_area_m2`, `n_patches`, `records`, `glcm_levels`, `glcm_distances`, `glcm_angles_deg`, `texture_source_name`, `texture_image`, `lbp_map`, `library_checks`, `sensitivity_glcm`, `class_separability`.

### 6.3 Geometry Utilities

`compute_label_bboxes_scratch(labels, max_label=None)`:

- One `O(H·W)` vectorized pass using `np.minimum.at` and `np.maximum.at`.
- Returns `dict[int, (r0, c0, r1, c1)]` with exclusive upper bounds.

`extract_pixel_resolution_m(profile, fallback_pixel_area_m2=100.0)`:

```
dx = |transform.a|,  dy = |transform.e|,  area = dx · dy
```

`pixel_to_map_coords(row, col, profile)`:

- Uses the pixel center `(col + 0.5, row + 0.5)` and applies the affine transform.
- Optional reprojection to EPSG:4326 with `rasterio.warp.transform`.

### 6.4 Shape Features (from scratch)

**Perimeter: marching-squares 2×2 estimator**

- Pad the mask with zeros. A boundary pixel is an object pixel with at least one 4-neighbor equal to 0.
- For each 2×2 window, form the 4-bit code `code = a + 2b + 4c + 8d` (a = TL, b = TR, c = BL, d = BR). Codes are histogrammed with `np.bincount(minlength=16)`.
- Weights per code class (`compute_perimeter_scratch`, `features.py:314`):

| Code class | Codes | Weight (px) | Weight (m) |
|------------|-------|-------------|------------|
| Empty / full | 0, 15 | 0 | 0 |
| Single corner (convex or concave) | 1, 2, 4, 8, 7, 11, 13, 14 | `√2 / 2` | `hypot(dx, dy) / 2` |
| Horizontal edge | 3, 12 | 1 | `dx` |
| Vertical edge | 5, 10 | 1 | `dy` |
| Saddle (diagonal pair) | 6, 9 | `√2` | `hypot(dx, dy)` |

- `perim_px = n_horiz·1 + n_vert·1 + n_corner·(√2/2) + n_saddle·√2`, and `perim_m` uses `dx`, `dy` in the same way.
- The function also builds a boundary map `b_pad`, but it is discarded (`_ = b_pad`). The perimeter depends only on `code`.

**Compactness (Polsby-Popper isoperimetric quotient)**

```
C = 4π · A / P²       clipped to [0, 1]
```

A circle gives `C ≈ 1`. A square gives `C = π/4 ≈ 0.785`. A thin corridor gives `C → 0`.

**Convex hull: Andrew's monotone chain, O(N log N)**

- Sort unique outer corner points lexicographically.
- Build the lower hull, popping while the cross product ≤ 0. Build the upper hull in reverse. Concatenate to get CCW vertices.
- Corners are the outer pixel corners `(c, r), (c+1, r), (c, r+1), (c+1, r+1)`. An `S×S` block therefore has exact hull area `S²`.

**Hull area: shoelace formula**

```
A_hull = 0.5 · |Σ (x_i · y_{i+1} − y_i · x_{i+1})|
solidity = A_patch / A_hull
```

**Second-order central moments (with +1/12 pixel variance correction)**

```
μ₂₀ = mean((r − r̄)²) + 1/12
μ₀₂ = mean((c − c̄)²) + 1/12
μ₁₁ = mean((r − r̄)(c − c̄))
```

The `1/12` term is the variance of a uniform unit pixel. It keeps single-pixel and degenerate shapes from having zero variance.

**Eigen-decomposition of `[[μ₂₀, μ₁₁], [μ₁₁, μ₀₂]]`**

```
λ₁ = 0.5 · (μ₂₀ + μ₀₂ + √((μ₂₀ − μ₀₂)² + 4μ₁₁²))
λ₂ = 0.5 · (μ₂₀ + μ₀₂ − √((μ₂₀ − μ₀₂)² + 4μ₁₁²))
```

- Major axis = `4√λ₁` px; minor axis = `4√λ₂` px. The factor 4 gives the full ellipse axis length for a uniform region.
- Eccentricity = `√(1 − λ₂/λ₁)`.
- Aspect ratio = `major / minor` (≥ 1).
- Orientation = `0.5 · atan2(−2μ₁₁, μ₀₂ − μ₂₀)` in degrees, range [−90, 90].

**Oriented bounding box (OBB)**

- Project the boundary points onto the eigenvector axes. OBB = projected width × height + 1 px padding.
- OBB rectangularity = `A_patch / A_obb`.

**Regularity classification** (applied in order)

| Condition | Class |
|-----------|-------|
| `aspect ≥ 4.0` AND `compactness < 0.35` | Koridor / Memanjang |
| `obb_rect ≥ 0.65` AND `solidity ≥ 0.80` | Beraturan (Blok Geometris) |
| `obb_rect ≥ 0.48` AND `solidity ≥ 0.65` | Semi-Beraturan |
| otherwise | Tidak Beraturan / Fragmentasi |

**Size class (ha):** `<1`, `1–5`, `5–20`, `20–100`, `≥100` (from `SIZE_CLASS_BINS`).

### 6.5 Spectral Features

Per patch, computed over the patch mask (`segmentation.labels == id`) with `_safe_mean_std` / `_safe_max`:

| Field | Source |
|-------|--------|
| `ndvi_before_mean`, `ndvi_before_std` | `segmentation.ndvi_before` |
| `ndvi_after_mean`, `ndvi_after_std` | `segmentation.ndvi_after` |
| `delta_ndvi_mean`, `delta_ndvi_std` | `segmentation.delta_ndvi` |
| `ndwi_before_mean`, `ndwi_after_mean`, `delta_ndwi_mean` | NDWI maps |
| `loss_score_mean`, `loss_score_max` | `segmentation.loss_score` |
| `b02_after_mean` … `b08_after_mean` | `bands_after_norm` (B02, B03, B04, B08) |

Spectral values come from the **normalized** after scene, so they are on the same radiometric scale as the before scene.

### 6.6 Core Algorithm: GLCM (Gray-Level Co-occurrence Matrix, from scratch)

**Quantization to `levels` gray levels**

```
q = floor(clip((x − lo) / (hi − lo), 0, 1) · levels) ∈ {0, …, levels − 1}
```

`lo` and `hi` are the p2 and p98 percentiles over valid pixels (`quantize_gray_levels_scratch`, `features.py:610`). Values above `hi` saturate at `levels − 1` through `np.clip`. A flat channel (`hi − lo ≤ 1e-12`) returns all zeros.

**Co-occurrence matrix for distance `d` and angle `θ`**, with offset `(dr, dc) = d · (dr_θ, dc_θ)`:

```
C(i, j) = | { (r, c) : q(r, c) = i  AND  q(r + dr, c + dc) = j  AND  both in mask } |
```

- Only pairs where both pixels lie inside the patch mask are counted. Background pixels outside the patch do not affect the texture statistics.
- Implemented with `np.bincount` on the flattened index `i · levels + j`, which is `O(N_pairs)`.

**Options**

- `symmetric`: `G = C + Cᵀ`
- `normed`: `P = G / ΣG`, the joint probability distribution

Output shape: `(levels, levels, n_distances, n_angles)`.

**Seven Haralick features** (averaged over all distance and angle combinations)

| Feature | Formula |
|---------|---------|
| Contrast | `Σ (i − j)² · P(i, j)` |
| Dissimilarity | `Σ |i − j| · P(i, j)` |
| Homogeneity | `Σ P(i, j) / (1 + (i − j)²)` |
| ASM | `Σ P(i, j)²` |
| Energy | `√ASM` |
| Correlation | `Σ (i − μᵢ)(j − μⱼ) P(i, j) / (σᵢ σⱼ)` |
| Entropy | `−Σ_{P > 0} P · log₂ P` |

**Cross-validation:** `skimage.feature.graycomatrix` and `graycoprops`. The test requires an exact matrix match (`atol = 1e-10`) and identical features (`atol = 1e-10`).

**Sensitivity analysis** (`run_glcm_sensitivity_analysis`, line 984): GLCM is recomputed at `Ng = 8, 16, 32`. Contrast, homogeneity, energy, and correlation are reported for cleared land and for intact vegetation, to show how sensitive the texture features are to quantization.

### 6.7 Core Algorithm: LBP (Local Binary Pattern, P = 8, R = 1, from scratch)

For center pixel `(r, c)` and its 8 neighbors at radius 1:

```
b_p = 1  if I(r + dr_p, c + dc_p) ≥ I(r, c),  else 0
LBP(r, c) = Σ_{p=0}^{7} b_p · 2^p          ∈ [0, 255]
```

- Edge handling: `'edge'` padding (border replication).
- NaN pixels are set to 0 before coding.

**Features:** mean, standard deviation, Shannon entropy of the code histogram, and the uniform ratio. The uniform ratio is the fraction of codes with at most 2 circular bit transitions, computed with a precomputed 256-entry lookup table.

**Cross-validation:** `skimage.feature.local_binary_pattern(P=8, R=1, method="default")`.

### 6.8 Feature Separability & Library Validation

**Class separability** (`compute_class_separability`): for each feature `f`, compare the cleared mask `C` with the intact-vegetation mask `I`.

```
Fisher FDR = (μ_C − μ_I)² / (σ_C² + σ_I²)
Cohen's d  = (μ_C − μ_I) / √((σ_C² + σ_I²) / 2)
```

Results are sorted by FDR in descending order. Features at the top are the most discriminative. Note that FDR measures separation only; it says nothing about classification accuracy (Section 10).

**Library validation** (`validate_features_against_library`):

- GLCM: maximum absolute matrix difference and feature difference on the largest patch. `exact_match` if below `1e-6`.
- Shape: area, centroid, eccentricity, and perimeter compared with `skimage.measure.regionprops`.
- LBP: entropy and uniform ratio on the patch ROI.

**Orchestrator:** `run_feature_extraction_pipeline(...)` (line 1204) returns `FeatureExtractionResult` with records, the sensitivity table, the separability table, and library checks. An optional CSV export is available.

---

## 7. Stage 6 — Representation & Description (`src/representation.py`, 1508 lines)

**Purpose:** Outer contour extraction, boundary descriptors (Freeman chain code, centroid-distance signature, complex Fourier descriptors), a physical attribute table, AOI summaries, GeoJSON export, and cartographic plots. Contour tracing, chain code, signature, and Fourier descriptors are from scratch. OpenCV and scikit-image are used for validation.

### 7.1 Constants & Data Structures

| Constant | Line | Purpose |
|----------|------|---------|
| `FREEMAN_OFFSET_TO_CODE` | 74 | `(dr, dc)` → Freeman code 0–7 |
| `FREEMAN_CODE_TO_OFFSET` | 85 | Inverse of the above, generated from it |
| `MOORE_CLOCKWISE` | 91 | 8-neighbor search order: W, NW, N, NE, E, SE, S, SW |
| `COPERNICUS_ATTRIBUTION` | 102 | Attribution string written into every GeoJSON file |

- **`ContourDescriptor`** (line 111): holds the global contour `contour_global`, `first_difference`, `orthogonal_ratio`, `fd_low_freq_energy_ratio`, the Fourier and signature arrays, and the RMSE values.
- **`RepresentationResult`** (line 136): tables (attributes, AOI summary), descriptors per patch, and output paths.

### 7.2 Moore-Neighbor Contour Tracing (from scratch)

`trace_outer_contour_scratch(binary_patch, row_offset=0, col_offset=0)` (line 153):

1. Zero-pad the mask by 1 pixel.
2. Find the first object pixel `s = (r0, c0)` in raster-scan order (top to bottom, left to right). Its left neighbor `(r0, c0−1)` is background, so it is the initial backtrack `b`.
3. Isolated pixel check: if no 8-neighbor is set, return a single point.
4. From the current pixel `p`, scan the 8 Moore neighbors in `MOORE_CLOCKWISE` order, starting one step after the index of `b`. The first set pixel is `p_next`. The last cell checked before it becomes the new backtrack `b_next`.
5. **Jacob's stopping criterion:** stop when `p_next == s` and `b_next == b_init`.
6. Safety cap: `8 · N_pixels + 16` steps.
7. Post-check: if the walk returns to `s`, verify that the next neighbor equals `contour[1]`. If so, pop the duplicate start point. This removes the duplicate that appears on closed 1-pixel-wide loops.

Output: `(K, 2)` int32 array of global `(row, col)` coordinates, shifted by `row_offset` and `col_offset` (`_contour_to_global_array`, line 251). The padding offset is removed here.

**Cross-validation:** `extract_contour_library` (line 345) uses `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_NONE)` or `skimage.measure.find_contours`. `validate_contours_against_library` (line 543) compares perimeter. The test tolerance is under 15%.

### 7.3 Freeman 8-Direction Chain Code (from scratch)

`freeman_chain_code_scratch(contour, dx_m=10.0, dy_m=10.0)` (line 262). Direction convention:

| Code | Direction | `(dr, dc)` |
|------|-----------|-----------|
| 0 | East | (0, +1) |
| 1 | North-East | (−1, +1) |
| 2 | North | (−1, 0) |
| 3 | North-West | (−1, −1) |
| 4 | West | (0, −1) |
| 5 | South-West | (+1, −1) |
| 6 | South | (+1, 0) |
| 7 | South-East | (+1, +1) |

**Steps**

1. `diffs = roll(pts, −1) − pts` gives the cyclic step from `p_k` to `p_{k+1}`.
2. Each step is reduced to its sign: `step_r = sign(dr)`, `step_c = sign(dc)`. Steps with zero displacement are skipped. Larger jumps are reduced to unit steps.
3. The code is looked up in `FREEMAN_OFFSET_TO_CODE`.
4. **Chain length** is computed per step:
   - Codes 0 and 4 (horizontal): `+dx_m`
   - Codes 2 and 6 (vertical): `+dy_m`
   - Diagonal codes: `+hypot(dx_m, dy_m)`
   - The pixel-unit length is `1`, `1`, or `√2` in the same way.
5. **First difference:** `d_k = (c_{(k+1) mod K} − c_k) mod 8` using `np.roll`. The sequence is cyclic.
6. **Direction histogram:** 8 bins normalized by the number of codes.
7. **Orthogonal ratio** = `hist[0] + hist[2] + hist[4] + hist[6]`, which is the fraction of steps on the four axial directions.

Returned keys include `chain_code`, `first_difference`, `chain_length_px`, `chain_length_m`, `chain_length_km`, `direction_histogram`, and `orthogonal_ratio`.

**Rotation invariance.** A 90° rotation maps code `c` to `(c + 2) mod 8`. The cyclic difference `(c_{k+1} − c_k) mod 8` is unchanged by a constant shift, so the first difference is invariant. The test confirms this for a 90° rotation.

### 7.4 Boundary Signature (centroid-distance, from scratch)

`compute_boundary_signature_scratch(contour, centroid_row, centroid_col, n_samples=128)` (line 409):

1. `resample_contour_uniform(contour, n_samples)` (line 389) resamples the closed contour to `N` points spaced evenly by arc length. It uses cumulative chord length and linear interpolation over `linspace(0, total_len, N, endpoint=False)`.
2. Radius from the centroid:

```
r_i      = √((sample_r_i − r̄)² + (sample_c_i − c̄)²)
mean_r   = mean(r)
r_norm_i = r_i / mean_r
radial_CV = std(r) / mean_r
```

3. Angles: `linspace(0, 360, N, endpoint=False)`.

Returns `(angles_deg, radii_norm, radial_cv)`. A square shows four peaks at the corners and four valleys at the side midpoints. A circle has a nearly flat curve with `radial_CV < 0.03`, which is the test threshold.

### 7.5 Complex Coordinate Fourier Descriptors (from scratch)

`compute_fourier_descriptors_scratch(contour, centroid_row, centroid_col, n_samples=128, n_harmonics=32, pixel_size_m=10.0)` (line 442):

1. Resample the contour to `N = 128` points.
2. Complex representation centered on the centroid:

```
z(k) = (c_k − c̄_c) + j · (r_k − c̄_r),     k = 0 … N−1
```

Column is the real axis and row is the imaginary axis, so the contour is traversed in the image plane.

3. DFT with `np.fft.fft(z)`, which computes `Z(u) = Σ z(k) · exp(−j2πuk/N)`.
4. **Normalization.** The code does not use a single `max(|Z(1)|, |Z(N−1)|)` scale. It normalizes each harmonic pair by the fundamental:

```
fund_mag   = max(|Z(1)|, |Z(N−1)|, 1e-12)
FD_k       = hypot(|Z(k)|, |Z(N−k)|) / fund_mag      for k = 1 … min(n_harmonics, N/2 − 1)
```

Each `FD_k` combines the positive and negative frequency pair `±k`. This keeps the value independent of the traversal direction, because `|Z(k)|` and `|Z(N−k)|` swap under reversal.

5. **Low-frequency energy ratio**, using the first 16 harmonics:

```
AC_energy   = Σ_{u≥1} |Z(u)|²
LF_energy   = Σ_{u=1}^{16} |Z(u)|² + Σ_{u=N−16}^{N−1} |Z(u)|²
ratio       = min(1, LF_energy / AC_energy)      (1.0 if AC_energy ≈ 0)
```

6. **Reconstruction** (`reconstruct_contour_from_fourier`, line 506): keep the DC term and `±1 … ±M`, zero the others, then apply `ifft`. Rows are the imaginary part and columns are the real part, both shifted back by the centroid.
7. **RMSE in meters** (`_fourier_reconstruction_rmse_m`, line 525):

```
err_px = hypot(sampled_r − rec_r, sampled_c − rec_c)
RMSE_m = pixel_size_m · √(mean(err_px²))
```

Computed for `M = 8` and `M = 16` (`recon_rmse_8_m`, `recon_rmse_16_m`).

**Invariance.** Translation is removed by centering on the centroid. The magnitudes `FD_k` are invariant to scale, because they are divided by the fundamental. They are also invariant to rotation and to the choice of starting point, since only magnitudes are used. The test confirms that a rectangle and its translated, scaled copy produce normalized magnitudes that differ by less than 0.05.

**Orchestrator default:** `n_fourier_harmonics=32` in `run_representation_pipeline` (line 1397). `n_signature_samples=128` (line 1396).

### 7.6 Physical Attribute Table (`build_physical_attribute_table`, line 590)

Each patch record (`PatchFeatureRecord.to_dict()`) is extended with contour and descriptor fields:

| Field | Source |
|-------|--------|
| `contour_n_points` | `len(contour_global)` |
| `chain_code_len` | number of Freeman codes |
| `chain_perimeter_m`, `chain_perimeter_km` | chain-code length (Section 7.3) |
| `orthogonal_ratio`, `radial_cv` | Sections 7.3 and 7.4 |
| `fd_low_freq_energy_ratio` | Section 7.5 step 5 |
| `fd_recon_rmse_8_m`, `fd_recon_rmse_16_m` | Section 7.5 step 7 |
| `chain_code_preview` | first 20 Freeman codes as a string, with `...` if longer |

Patches with no descriptor get zeros and an empty preview, so the table always has the same columns.

Note that there are two perimeter values. `perimeter_m` (from `compute_perimeter_scratch`, Section 6.4) comes from the 2×2 marching-squares estimator. `chain_perimeter_m` comes from the Freeman chain walk. They are close, but not identical, because they count different things (pixel-center paths vs. boundary-edge weights).

### 7.7 AOI Summary (`build_aoi_summaries`, line 627)

Returns three objects: `aoi_summary` (dict), `size_dist` (list), and `reg_dist` (list).

**`aoi_summary` fields**

| Field | Definition |
|-------|-----------|
| `total_cleared_area_ha`, `total_cleared_area_km2` | Σ patch area (ha); divided by 100 for km² |
| `valid_analysis_area_ha` | `count(analysis_mask) · pixel_area_m² / 10 000` |
| `cleared_percent_of_valid_aoi` | `100 · total_cleared / valid_analysis` |
| `total_perimeter_km` | Σ patch perimeter (km) |
| `mean/median/largest/smallest_patch_area_ha` | Patch-area statistics |
| `mean_compactness`, `mean_solidity`, `mean_eccentricity`, `mean_obb_rectangularity`, `mean_orthogonal_ratio` | Unweighted means |
| `area_weighted_compactness`, `area_weighted_obb_rectangularity` | `Σ value · (area_i / total_area)` |

Area weighting gives large blocks more influence on the summary than small fragments.

**`size_dist`** has one row per `SIZE_CLASS_BINS` entry, with `n_patches`, `patch_pct`, `total_area_ha`, `area_pct`, and mean compactness and OBB rectangularity.

**`reg_dist`** has one row per regularity class in this order: Beraturan (Blok Geometris), Semi-Beraturan, Koridor / Memanjang, Tidak Beraturan / Fragmentasi. It also reports `mean_area_ha`.

### 7.8 GeoJSON Export (`export_patches_geojson`, line 731)

- Output: one `FeatureCollection` in EPSG:4326. The file name is `wanam_land_clearing_<method>.geojson`.
- Geometry per patch: `Polygon` with one ring.
- Coordinates: contour pixel `(row, col)` → pixel center `(row + 0.5, col + 0.5)` → map coordinates `x = c + col·a + row·b`, `y = f + col·d + row·e` → EPSG:4326 via `rasterio.warp.transform` (`rio_transform_coords`).
- If the reprojection fails, the code falls back to rounded source-CRS coordinates (3 decimals).
- A contour with more than 400 vertices (`max_vertices_per_polygon`) is subsampled with `linspace`. The ring is closed by appending the first point.
- Properties per feature: `patch_id`, `area_ha`, `area_m2`, `perimeter_m`, `perimeter_km`, `compactness`, `obb_rectangularity`, `solidity`, `eccentricity`, `major_axis_m`, `minor_axis_m`, `regularity_class`, `size_class`, `delta_ndvi_mean`, `glcm_contrast`, `glcm_homogeneity`, `lbp_entropy`, `orthogonal_ratio`, `fd_low_freq_energy_ratio`.
- Top-level keys: `type`, `name`, `attribution` (`COPERNICUS_ATTRIBUTION`), `features`.

### 7.9 Cartographic and Analytical Plots

| Function | Line | Output |
|----------|------|--------|
| `plot_land_clearing_map` | 952 | Two-panel map. Left: Before True Color. Right: After True Color with patch overlay colored by size class, Moore contour lines, and annotations for the top-N patches (ID and ha). |
| `plot_contour_descriptors_gallery` | 1108 | Per-patch gallery: original contour vs. Fourier reconstruction (M=8, M=16), boundary signature, and Freeman direction histogram. |
| `plot_feature_analysis_summary` | 1236 | Size-class distribution, shape-regularity scatter, regularity proportions, and \|Cohen's d\| separability bars. |

Map elements (`_add_scalebar_and_north_arrow`, line 849; `_compute_map_extent_km`, line 827; `_rc_to_extent_km`, line 938):

- Scale bar in km, with alternating black and white segments.
- North arrow, coordinate grid, and Easting/Northing axis labels in km.
- Copernicus attribution text.
- A shared legend below the panels.

Plotting requires matplotlib. `_require_matplotlib` (line 822) raises a clear error if it is missing.

### 7.10 Stage 6 Orchestrator

`run_representation_pipeline(preprocessed, segmentation, feature_result, n_signature_samples=128, n_fourier_harmonics=32, output_tables_dir=None, output_geojson_path=None)` (line 1392):

1. Choose the labels to trace. The method is inferred from `feature_result.method_name`: if it contains `"otsu"`, the Otsu labels are used, otherwise the Adaptive labels.
2. Pixel size from `extract_pixel_resolution_m(profile)`. `pixel_size_m = (dx + dy) / 2`.
3. For each patch: Moore contour → Freeman chain code → boundary signature → Fourier descriptors (`ContourDescriptor`).
4. Cross-validate contours against OpenCV or scikit-image (`validate_contours_against_library`).
5. Build the physical attribute table (Section 7.6) and AOI summaries (Section 7.7).
6. Optional outputs: CSV tables in `output_tables_dir` and the GeoJSON at `output_geojson_path` (Section 7.8).

The returned `RepresentationResult` holds the tables, descriptors, summaries, and paths.

---

## 8. Unit & Integration Tests (`tests/`)

Run with `python -m unittest tests/test_stage3_4.py -v` and `python -m unittest tests/test_stage5_6.py -v`. **These tests were not executed in the session that produced this document.** The test names below were verified against the source. The expected values come from the test descriptions in the earlier analysis.

### 8.1 `tests/test_stage3_4.py` (355 lines)

| Test method | Line | What it checks |
|-------------|------|----------------|
| `test_decode_scl_rgb_and_masks` | 65 | Palette decode of a synthetic 4×6 RGB SCL preview; mask booleans; cloud pixels → `NaN` |
| `test_contrast_stretch_percentile_and_minmax` | 90 | Output shape, range `[0, 1]`, NaN → 0; min-max `[[10,20],[30,50]]` → `[[0, 0.25], [0.5, 1.0]]` |
| `test_temporal_normalization_pif_recovers_gain_offset` | 108 | PIF exclusion of changed patch; PIF-linear recovers gain ≈ 1.25 and offset ≈ 0.03 |
| `test_otsu_bimodal_exact_separation` | 139 | Threshold in (80, 150); IoU vs GT > 0.99; library IoU = 1.0 on separated distributions |
| `test_integral_image_and_adaptive_threshold_with_clouds` | 170 | Box sums equal direct sums to 6 decimals; no detections on invalid pixels; no false positives on flat background; library IoU > 0.85 |
| `test_morphology_scratch_opening_and_closing` | 204 | Opening removes salt noise; closing fills pepper holes; scratch output equals library exactly |
| `test_connected_components_u_shape_and_filtering` | 226 | U shape yields one label for both posts (Union-Find); `min_pixels=10` keeps 2 components; library count matches |
| `test_end_to_end_synthetic_wanam_pipeline` | 250 | Synthetic 160×160 scene with river, two clearings, noise, and cloud: exactly 2 Otsu patches, IoU > 0.95, no detections on river, cloud, or noise |

### 8.2 `tests/test_stage5_6.py` (369 lines)

| Test method | Line | What it checks |
|-------------|------|----------------|
| `test_shape_features_square_circle_and_corridor` | 63 | Square 20×20 at 10 m: area exactly 4.00 ha, solidity 1.0, compactness ≈ π/4; circle compactness > 0.85; corridor aspect > 10 and class "Koridor / Memanjang" |
| `test_obb_rectangularity_invariant_to_45deg_rotation` | 110 | Rotated 40×16 rectangle: axis-aligned rectangularity < 0.60, OBB rectangularity > 0.90 |
| `test_glcm_scratch_matches_skimage_exact_and_respects_mask` | 128 | Matrix sums to 1 per slice; symmetry; exact match with `graycomatrix` (`atol=1e-10`); masked features behave as specified |
| `test_lbp_scratch_constant_vs_textured` | 165 | Constant image: all codes 255, entropy 0, uniform ratio 1. Random image: entropy > 4.0, uniform ratio < 0.6 |
| `test_quantize_and_label_bboxes` | 181 | 16-level quantization gives min 0 and max 15; bboxes for two patches are exact |
| `test_moore_contour_and_freeman_chain_code_square_and_rotation` | 198 | 10×6 rectangle: 28 contour steps, chain length 28 px / 280 m, orthogonal ratio 1.0; 90° rotation leaves the first-difference histogram unchanged |
| `test_fourier_descriptors_invariance_and_reconstruction` | 228 | Translated and scaled rectangle gives normalized magnitudes differing by < 0.05; RMSE(M=16) ≤ RMSE(M=8); reconstruction shape `(128, 2)` |
| `test_end_to_end_stage3_to_stage6_synthetic_wanam` | 262 | 140×140 synthetic scene with 3 blocks (20, 12.25, 4.8 ha): exactly 3 patches; total ≈ 37.05 ha (±1.5); CSV and GeoJSON written; 3 figures rendered with Agg backend |

Library checks inside the tests are conditional: they run only when OpenCV or scikit-image is installed.

---

## 9. Computational Complexity

| Module | Operation | Complexity |
|--------|-----------|------------|
| Preprocessing | Crop, mask, align | O(H·W) per band |
| Preprocessing | PIF selection and OLS | O(N_valid) per band |
| Preprocessing | Percentile stretch | O(N log N) sort, or O(N) with selection |
| Segmentation | NDVI, NDWI, delta | O(H·W) |
| Segmentation | Otsu histogram | O(N + 256) |
| Segmentation | Adaptive (integral image) | O(H·W) build, O(H·W) query |
| Segmentation | Morphology (naive) | O(H·W · \|B\|) |
| Segmentation | CCL run-based with Union-Find | O(H·W · α(N)) |
| Features | Bounding boxes, all labels | O(H·W) |
| Features | Perimeter (2×2 windows) | O(H·W) |
| Features | Convex hull (monotone chain) | O(N log N) per patch |
| Features | GLCM | O(N_pairs) per (d, θ) |
| Features | LBP | O(H·W) |
| Representation | Moore contour | O(K) per patch, K = boundary pixels |
| Representation | Resampling, Fourier (FFT) | O(N log N) per contour, N = 128 |

---

## 10. Known Limits of the Existing Code

These limits describe the implementation as it exists. They are not planned work.

1. **Stage 2 and Stage 3 use different cloud definitions.** Stage 2 (`exploration.py:94`) counts only `{8, 9}` as cloud and reports shadow (3) and cirrus (10) separately. Stage 3 (`preprocessing.py:82`) excludes `{3, 8, 9, 10}` from the valid mask. Stage 2 statistics therefore show a smaller cloud fraction than the pixels masked in Stage 3.
2. **Two perimeter definitions exist for each patch.** `perimeter_m` (Stage 5, 2×2 windows) and `chain_perimeter_m` (Stage 6, Freeman walk) are close but not equal. Reports should state which one is used.
3. **The Fourier normalization is per-harmonic-pair.** `FD_k = hypot(|Z(k)|, |Z(N−k)|) / |Z(1)|` (or `|Z(N−1)|` if larger). It is not a per-coefficient normalization. Results cannot be compared directly with formulas that use other scales.
4. **Stage 4 comparisons are method agreement, not accuracy.** IoU, Dice, and agreement in `MaskComparison` compare Otsu with Adaptive. They say nothing about correctness against ground truth.
5. **Stage 7 labels are rule-based, pending manual review.** `src/analysis.py` implements evaluation metrics, stratified area estimation, boundary/object matching, error attribution, and threshold sensitivity. The 150 ground-truth points (`data/ground_truth/gt_points_wanam.geojson`) are generated by stratified sampling and labeled with a fixed independent spectral rule (`label_source="rule"`); visual review sheets are saved under `reports/stage7/figures/review/` for group correction. The reference map uses the same rule, so agreement against it is not an independent field validation.
6. **`MERAUKE_AOI` is a placeholder.** `acquisition.py:52` defines a rectangle near Merauke at lon 140.0–140.2, lat −8.5 to −8.3. The Wanam pipeline reads its AOI from `data/ground_truth/aoi_wanam.geojson`.
7. **Pixel-size fallback.** Stage 6 uses `(dx + dy) / 2` for the Fourier RMSE. For a square 10 m grid this is exact. A non-square grid would give an averaged value.
8. **Orchestrator method selection by string.** Stage 6 chooses the Otsu or Adaptive labels with `"otsu" in method_name.lower()`. Renaming the method breaks this silently.
9. **Dead code in perimeter.** `compute_perimeter_scratch` builds `b_pad` and discards it (`_ = b_pad`). It has no effect on the result.
10. **Stage 1 and Stage 2 are not chained by an orchestrator.** The pipeline starts at Stage 3, which takes raw scene folders as input.

---

## 11. Line-Number Index (Key Symbols)

| Stage | File | Line | Symbol |
|-------|------|------|--------|
| 1 | `acquisition.py` | 52 | `MERAUKE_AOI` |
| 2 | `exploration.py` | 94–96 | SCL 8/9, 10, 3 masks |
| 3 | `preprocessing.py` | 49 | `REQUIRED_BANDS` |
| 3 | `preprocessing.py` | 52 | `SCL_PALETTE` |
| 3 | `preprocessing.py` | 82–84 | `CLOUD_CLASSES`, `INVALID_CLASSES`, `WATER_CLASS` |
| 3 | `preprocessing.py` | 151 | `discover_scene_files` |
| 3 | `preprocessing.py` | 347 | `decode_scl_rgb` |
| 3 | `preprocessing.py` | 401–415 | `build_scl_masks` |
| 3 | `preprocessing.py` | 509 | `select_pif_mask` |
| 3 | `preprocessing.py` | 559 | `normalize_temporal_band` |
| 3 | `preprocessing.py` | 747 | `run_preprocessing_pipeline` |
| 4 | `segmentation.py` | 155 | `compute_change_maps` |
| 4 | `segmentation.py` | 232 | `otsu_threshold_scratch` |
| 4 | `segmentation.py` | 369 | `adaptive_threshold_scratch` |
| 4 | `segmentation.py` | 617 | `connected_components_scratch` |
| 4 | `segmentation.py` | 744 | `filter_small_components` |
| 4 | `segmentation.py` | 824 | `run_segmentation_pipeline` |
| 5 | `features.py` | 77 / 85 / 92 | `GLCM_ANGLE_OFFSETS`, `LBP_NEIGHBOR_OFFSETS`, `SIZE_CLASS_BINS` |
| 5 | `features.py` | 314 | `compute_perimeter_scratch` |
| 5 | `features.py` | 408–413 | cross product, convex hull |
| 5 | `features.py` | 580–594 | regularity classification |
| 5 | `features.py` | 610 | `quantize_gray_levels_scratch` |
| 5 | `features.py` | 650 | `compute_glcm_scratch` |
| 5 | `features.py` | 841 | `compute_glcm_library` |
| 5 | `features.py` | 912 | `compute_lbp_scratch` |
| 5 | `features.py` | 984 | `run_glcm_sensitivity_analysis` |
| 5 | `features.py` | 1204 | `run_feature_extraction_pipeline` |
| 6 | `representation.py` | 74 / 85 / 91 | Freeman maps, `MOORE_CLOCKWISE` |
| 6 | `representation.py` | 153 | `trace_outer_contour_scratch` |
| 6 | `representation.py` | 262 | `freeman_chain_code_scratch` |
| 6 | `representation.py` | 345 | `extract_contour_library` |
| 6 | `representation.py` | 389 | `resample_contour_uniform` |
| 6 | `representation.py` | 409 | `compute_boundary_signature_scratch` |
| 6 | `representation.py` | 442 | `compute_fourier_descriptors_scratch` |
| 6 | `representation.py` | 506 / 525 | `reconstruct_contour_from_fourier`, RMSE helper |
| 6 | `representation.py` | 543 | `validate_contours_against_library` |
| 6 | `representation.py` | 590 | `build_physical_attribute_table` |
| 6 | `representation.py` | 627 | `build_aoi_summaries` |
| 6 | `representation.py` | 731 | `export_patches_geojson` |
| 6 | `representation.py` | 952 / 1108 / 1236 | Map, gallery, and summary plots |
| 6 | `representation.py` | 1392 | `run_representation_pipeline` |

Symbols marked from earlier analysis (Stage 3 `crop_raster_to_aoi`, `align_array_to_reference`, Stage 4 metric helpers) were not re-verified line by line in this pass. Use grep to confirm their lines before citing them.

---

## 12. Validation Status Summary

| Check | Status |
|-------|--------|
| Function names and key line numbers, Stages 3–6 (Section 11) | Verified against source (grep) |
| Constants: `SCL_PALETTE`, `CLOUD_CLASSES`, `INVALID_CLASSES`, `WATER_CLASS`, `GLCM_ANGLE_OFFSETS`, `SIZE_CLASS_BINS`, Freeman and Moore tables | Verified |
| Stage 3 PIF residual, PIF-linear gain clip `[0.2, 5.0]`, offset formula | Verified (sampled read) |
| Stage 4 change maps: water exclusion, `clip(−ΔNDVI, 0, 2)`, `NDVI_before ≥ 0.30` gate, 8-bit quantizer | Verified (sampled read) |
| Stage 4 Otsu plateau rule, adaptive threshold details, morphology, CCL internals | **Not re-read**; carried over from earlier analysis |
| Stage 5 perimeter weights, GLCM quantization | Verified and corrected |
| Stage 5 GLCM / LBP formulas, shape moments, convex hull, regularity thresholds | GLCM and LBP formulas **not re-read**; regularity thresholds verified |
| Stage 6 Moore contour, Freeman chain code, boundary signature | Verified against source |
| Stage 6 Fourier normalization, energy ratio, pixel-size fallback | Verified and corrected |
| Stage 6 attribute table, AOI summaries, GeoJSON export, plot elements | Verified |
| Unit test names and line numbers | Verified |
| Unit test pass or fail | **Not executed** |
| Stage 7 (analysis) | Implemented (`src/analysis.py`, `notebooks/06_analysis_discussion.ipynb`, `tests/test_stage7.py`); 15 unit tests passed; notebook executes end to end. GT labels remain rule-based pending manual review (Section 10, item 5). |

---

## 13. Gaps Against the Assignment Brief (Existing Repository)

These items are missing from the repository. They are listed to define the boundary of the implementation, not as tasks in this document.

1. **Ground-truth labels are not yet manually verified.** Stage 7 is implemented (`src/analysis.py`, `06_analysis_discussion.ipynb`, `tests/test_stage7.py`), and `data/ground_truth/gt_points_wanam.geojson` contains 150 labeled points (130 analysis + 20 diagnostic). Labels are rule-based (`label_source="rule"`) and the review sheets under `reports/stage7/figures/review/` are provided for visual correction; the reference map shares the same rule, so it is a consistency reference rather than independent field truth.
2. **`notebooks/pipeline.ipynb` is missing.** Six notebooks exist (`01`–`06`, including `04_preprocessing_segmentation.ipynb`, `05_features_representation.ipynb`, and `06_analysis_discussion.ipynb`), but there is no single end-to-end orchestration notebook.
3. **`models/` is empty.** No CNN model is included. This is an optional bonus item.
4. **`slides/` is empty.** Progress and final presentation slides are missing.
5. **The final report is missing.** The 15-page report has not been written.
6. **GitHub usernames are not filled in** in the README and AGENTS.md member table.
