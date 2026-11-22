# Proposal — Tugas Besar PCD (W12)

**Course:** Pengolahan Citra Digital (PCD), 3 SKS  
**Semester:** Gasal 2026/2027  
**Group size:** 3 students  
**Weight:** 5% of final grade  
**Max length:** 2 pages  
**Date:** 22 November 2026  
**Google Doc:** https://docs.google.com/document/d/1sZK0_6mUFePqw0F2FLdpXy4joRFK2S_sK2W6BqARCzc/edit?usp=drivesdk

---

## 1. Theme

**Food Estate Land Clearing (Wanam, Merauke)** — Theme #6 from the brief.  
Measuring the area of land cleared between 2024 and 2026 and analyzing patch shapes in the Wanam area, Merauke Food Estate, using Sentinel-2 / Landsat imagery with NDVI and NDWI indices.

---

## 2. Research Question

> How many hectares of land have been cleared in the **Wanam area, Merauke** between 2024 and 2026, and what are the characteristics (shape, size distribution) of the cleared patches?

---

## 3. Data Source

| Item | Specification |
|------|---------------|
| **Satellite** | Sentinel-2 L2A (ESA Copernicus) and/or Landsat 8/9 (USGS) |
| **Period** | At least two acquisition dates: one before (2024) and one after (2026) land clearing |
| **Channels** | Raw reflectance values (e.g., Sentinel-2 B2, B3, B4, B8 for NDVI/NDWI) |
| **AOI size** | Maximum ±20 × 20 km (≈2000 × 2000 pixels at 10 m resolution) |
| **Attribution** | Copernicus Sentinel data [2024–2026] / USGS Landsat data |

**Channels to be used:**
- NDVI = (NIR − Red) / (NIR + Red) — vegetation vs. bare land discrimination
- NDWI = (Green − NIR) / (Green + NIR) — water and moisture detection

---

## 4. Area of Interest (AOI)

**Location:** Wanam area, Merauke Food Estate, South Papua, Indonesia  
**Size:** Within ±20 × 20 km constraint  
**File:** `data/ground_truth/aoi_wanam.geojson` (to be created)

A GeoJSON polygon defining the Wanam AOI boundary will be prepared by Anggota 1 during Image Acquisition (Stage 1).

---

## 5. Methodology (7-Stage Pipeline)

| Stage | Description | Responsible |
|-------|-------------|-------------|
| 1. Image Acquisition | Download Sentinel-2/Landsat imagery, crop to AOI, record dates and channels | Anggota 1 |
| 2. Dataset Exploration | Channel statistics, histograms, cloud/blank pixel checks, temporal comparison | Anggota 1 |
| 3. Preprocessing | AOI cropping, resolution alignment, cloud masking (SCL), contrast stretching, temporal normalization | Anggota 1 |
| 4. Processing & Segmentation | NDVI/NDWI computation, change detection, thresholding (Otsu vs Adaptive), morphological cleaning | Anggota 2 |
| 5. Feature Extraction | Area, perimeter, compactness, spectral mean, texture (GLCM/LBP) | Anggota 2 & 3 |
| 6. Representation & Description | Contours, maps overlaid on imagery, attribute tables in ha/km/m | Anggota 3 |
| 7. Analysis & Discussion | IoU, precision, recall vs. ground truth (100–200 points), error analysis, real-world linkage | Anggota 3 |

**Core algorithms from scratch (minimum 2):**  
At least two algorithms will be implemented from definition (e.g., Otsu thresholding, Chain Code, or GLCM) and compared against library results (OpenCV / scikit-image).

**Ground truth:** 100–200 labeled points or polygons for accuracy evaluation (IoU, precision, recall).

**Bonus:** Small CNN model (U-Net or similar) for classification/segmentation comparison, if time permits (Anggota 3).

---

## 6. Division of Labor

- **Anggota 1:** Data collection, preprocessing, NDVI/NDWI computation, change detection
- **Anggota 2:** Core DIP algorithms (thresholding, segmentation, edge detection, morphology, feature extraction from scratch)
- **Anggota 3:** Deep learning model integration (bonus), visualization, area estimation, report writing, presentation, repository management

---

## 7. Schedule

| Week | Deliverable |
|------|-------------|
| W12 | Proposal (this document, max 2 pages) |
| W14 | Progress presentation (max 8 slides, stages 1–4) |
| W15 | Technical report (max 15 pages, Harvard style) + Git repository |
| W16 | Final presentation (15 min) + Q&A (10 min) |
| Ongoing | Contribution log (weekly, who did what) |

---

## 8. Expected Output

- Preprocessed before/after satellite imagery of Wanam area, Merauke Food Estate
- NDVI and NDWI maps
- Change detection map showing cleared land
- Segmented patches with area estimates (hectares)
- Attribute table (patch ID, area, perimeter, compactness)
- Accuracy metrics vs. ground truth
- Final report and presentation slides

---