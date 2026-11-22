# Bibliography — Digital Image Processing for Land Clearing Detection

**Final project:** Digital Image Processing for land clearing detection in the Merauke Food Estate, Indonesia  
**Search scope:** Satellite-based land clearing / deforestation detection, 2020–2026  
**Search date:** 2026-11-22  
**Databases queried:** OpenAlex (api.openalex.org), Crossref (api.crossref.org), DuckDuckGo web search  
**Search terms:** land clearing detection, deforestation detection, Sentinel-2, Landsat, NDVI, NDWI, change detection, tropical, Merauke, Papua, food estate, Otsu thresholding, adaptive thresholding, IoU, precision, recall, ground truth  

---

## 1. Satellite-Based Deforestation / Land Clearing Detection (Sentinel-2 & Landsat)

### 1.1 Lobo Torres, D. L., Turnes, J. N., Soto Vega, P. J., Feitosa, R. Q., Silva, D. E., Marcato, J., & Almeida, C. A. (2021)
**Title:** Deforestation Detection with Fully Convolutional Networks in the Amazon Forest from Landsat-8 and Sentinel-2 Images  
**Journal:** Remote Sensing (MDPI), 13(24), 5084  
**DOI:** https://doi.org/10.3390/rs13245084  
**Open Access:** Yes (CC-BY)  
**Cited by:** 111 (OpenAlex)  
**PDF:** https://www.mdpi.com/2072-4292/13/24/5084/pdf  

**Methods:** Fully convolutional network (FCN) deep learning architecture for change detection; uses Landsat-8 and Sentinel-2 imagery; compared against Brazilian PRODES/DETER reference products.  
**Key findings:** FCN-based change detection can effectively identify deforestation in the Amazon using harmonized Landsat-8/Sentinel-2 time series; deep learning outperforms traditional index-based thresholds in complex tropical landscapes.  
**Relevance to project:** Directly demonstrates Sentinel-2 + Landsat-8 change detection for forest clearing — the core imaging approach for Merauke. Provides a methodological template (FCN change detection) and tropical validation context.

### 1.2 Alshehri, M., Ouadou, A., & Scott, G. J. (2024)
**Title:** Deep Transformer-Based Network Deforestation Detection in the Brazilian Amazon Using Sentinel-2 Imagery  
**Journal:** IEEE Geoscience and Remote Sensing Letters  
**DOI:** https://doi.org/10.1109/lgrs.2024.3355104  
**Year:** 2024  

**Methods:** Deep transformer (vision-transformer) network for deforestation detection; Sentinel-2 imagery; Brazilian Amazon.  
**Key findings:** Transformer-based architectures are effective for deforestation detection using Sentinel-2; recent (2024) state-of-the-art deep learning approach.  
**Relevance to project:** Most recent paper (2024) showing modern deep learning for Sentinel-2 deforestation detection; useful as a "current best practice" comparison point.

### 1.3 Doblas, J., Shimabukuro, Y., Sant'Anna, S., & Carneiro, A. (2020)
**Title:** Optimizing Near Real-Time Detection of Deforestation on Tropical Rainforests Using Sentinel-1 Data  
**Journal:** Remote Sensing (MDPI), 12(23), 3922  
**DOI:** https://doi.org/10.3390/rs12233922  
**Open Access:** Yes  
**Cited by:** 42 (OpenAlex)  
**PDF:** Available via MDPI  

**Methods:** Sentinel-1 SAR (synthetic aperture radar) data for near real-time deforestation detection; threshold-based change detection optimized for tropical rainforests.  
**Key findings:** Sentinel-1 SAR enables cloud-penetrating near real-time deforestation monitoring in tropical regions where optical data (Sentinel-2/Landsat) are often obscured by cloud cover.  
**Relevance to project:** Complements optical Sentinel-2/Landsat with SAR — critical for tropical Indonesia where persistent cloud cover limits optical acquisitions. Merauke is humid tropical; SAR is operationally relevant.

### 1.4 Lechler, S., Picoli, M. C. A., Soares, A. R., Sánchez, A., Chaves, M. E. D., & Verstegen, J. A. (2020)
**Title:** Exploring NASA's Harmonized Landsat and Sentinel-2 (HLS) Dataset to Monitor Deforestation in the Amazon Rainforest  
**Conference/Journal:** ISPRS Archives XLIII-B3-2020, 705–712  
**DOI:** https://doi.org/10.5194/isprs-archives-xliii-b3-2020-705-2020  
**Open Access:** Yes  
**PDF:** https://www.int-arch-photogramm-remote-sens-spatial-inf-sci.net/XLIII-B3-2020/705/2020/isprs-archives-XLIII-B3-2020-705-2020.pdf  

**Methods:** Harmonized Landsat-Sentinel-2 (HLS) surface reflectance time series for deforestation monitoring in the Amazon.  
**Key findings:** HLS provides a consistent, high-frequency record suitable for deforestation monitoring; harmonization across Landsat 8 and Sentinel-2 improves temporal sampling.  
**Relevance to project:** Directly addresses Landsat + Sentinel-2 harmonization — exactly the data fusion strategy appropriate for Merauke where combining both sensors increases revisit frequency.

### 1.5 Blickensdörfer, L., Schwieder, M., Pflugmacher, D., & Nendel, C. (2021)
**Title:** Mapping of crop types and crop sequences with combined time series of Sentinel-1, Sentinel-2 and Landsat 8 data for Germany  
**Journal:** Remote Sensing of Environment, 258, 112831  
**DOI:** https://doi.org/10.1016/j.rse.2021.112831  
**Open Access:** Yes  
**Cited by:** 462 (OpenAlex)  
**PDF:** https://www.sciencedirect.com/science/article/pii/S0034425721005514/pdf  

**Methods:** Combined Sentinel-1 (SAR), Sentinel-2, and Landsat 8 time series; crop type and crop sequence mapping; machine learning classification.  
**Key findings:** Multi-sensor time-series fusion (Sentinel-1 + Sentinel-2 + Landsat 8) substantially improves crop type and agricultural sequence mapping accuracy over single-sensor approaches.  
**Relevance to project:** Agricultural expansion / food estate context — demonstrates multi-sensor satellite monitoring of cropland change, directly transferable to detecting agricultural conversion in Merauke.

---

## 2. Indonesian Context — Merauke / Papua / Food Estate

### 2.1 Letsoin, S. M. A., Herak, D., Rahmawan, F., & Purwestri, R. C. (2020)
**Title:** Land Cover Changes from 1990 to 2019 in Papua, Indonesia: Results of the Remote Sensing Imagery  
**Journal:** Sustainability (MDPI), 12(16), 6623  
**DOI:** https://doi.org/10.3390/su12166623  
**Open Access:** Yes  
**PDF:** https://www.mdpi.com/2071-1050/12/16/6623  

**Methods:** Remote sensing imagery; supervised classification; land cover mapping for Merauke Regency, Papua, Indonesia (1990–2019); 21 land cover classes identified; sago palm habitat estimation.  
**Key findings:** Documented land cover change in Merauke Regency over three decades; identified districts undergoing conversion; relevant baseline for food estate / agricultural expansion monitoring in exactly the project's study area.  
**Relevance to project:** **Directly on topic** — Merauke, Papua, Indonesia, remote sensing land cover change. Provides local ground-truth context, land cover classes, and a 30-year change baseline for the Merauke Food Estate.

---

## 3. Thresholding-Based Land Cover Segmentation (Otsu vs Adaptive)

### 3.1 Hosny, K. M., Khalid, A. M., Hamza, H. M., & Mirjalili, S. (2022)
**Title:** Multilevel thresholding satellite image segmentation using chaotic coronavirus optimization algorithm with hybrid fitness function  
**Journal:** Neural Computing and Applications (Springer)  
**DOI:** https://doi.org/10.1007/s00521-022-07718-z  
**Year:** 2022  

**Methods:** Multilevel thresholding for satellite image segmentation; metaheuristic optimization (chaotic corona optimization algorithm) with hybrid fitness function; compared against Otsu and other thresholding methods.  
**Key findings:** Optimized multilevel thresholding improves satellite image segmentation accuracy and boundary delineation compared to standard Otsu; thresholding remains a core unsupervised segmentation technique.  
**Relevance to project:** Directly addresses Otsu vs. alternative thresholding for satellite image segmentation — provides methodological basis for comparing Otsu vs. adaptive thresholding in the project's land cover segmentation step.

**Note:** For the specific "Otsu vs Adaptive thresholding" comparison, no single 2020–2026 paper was retrieved that benchmarks both on land clearing. The project should treat this as a primary empirical contribution: implement Otsu (global histogram-based) vs. adaptive (local window-based) thresholding on NDVI/NDWI change masks and compare via IoU/precision/recall (see gap below).

---

## 4. Ground-Truth Evaluation (IoU / Precision / Recall)

**No single 2020–2026 paper was retrieved that specifically reports IoU / precision / recall ground-truth evaluation for land clearing detection.** Related evidence:

- A 2025 ScienceDirect paper on deep-learning LULC classification reports evaluation metrics including Dice coefficient, IoU, pixel accuracy, precision, and recall (S0156984325004868) — confirms IoU/precision/recall as standard metrics for segmentation validation.
- The "land clearing index" paper (ScienceDirect, S0924271622000909) evaluates detection accuracy against ground truth data collected in Guangzhou using threshold sensitivity analysis.

**Recommendation for the project:** Since no directly matching paper exists in the retrieved set, design the ground-truth evaluation as original work: collect field/visual-interpretation reference polygons for cleared vs. non-cleared land in Merauke, compute confusion matrix (TP/FP/FN/TN), and report IoU, precision, recall, and F1 for (a) NDVI/NDWI change-detection masks, (b) Otsu thresholding, and (c) adaptive thresholding.

---

## Summary Table

| # | Paper | Year | Sensors/Indices | Method | Key Finding | Relevance | DOI |
|---|-------|------|-----------------|--------|-------------|-----------|-----|
| 1 | Lobo Torres et al. | 2021 | Landsat-8, Sentinel-2 | FCN deep learning change detection | Deep learning detects deforestation from harmonized optical time series | Core method template | 10.3390/rs13245084 |
| 2 | Alshehri et al. | 2024 | Sentinel-2 | Vision transformer deforestation detection | Transformers effective for Sentinel-2 deforestation mapping | State of the art (2024) | 10.1109/lgrs.2024.3355104 |
| 3 | Doblas et al. | 2020 | Sentinel-1 SAR | Threshold-based near-real-time detection | SAR penetrates cloud for tropical monitoring | Tropical cloud cover | 10.3390/rs12233922 |
| 4 | Lechler et al. | 2020 | Landsat 8 + Sentinel-2 (HLS) | Harmonized time-series deforestation monitoring | HLS improves revisit for deforestation monitoring | Data fusion strategy | 10.5194/...705-2020 |
| 5 | Blickensdörfer et al. | 2021 | Sentinel-1, Sentinel-2, Landsat 8 | Multi-sensor crop-type mapping | Sensor fusion improves agricultural mapping | Food estate/agricultural expansion | 10.1016/j.rse.2021.112831 |
| 6 | Letsoin et al. | 2020 | Landsat (optical) | Supervised classification, 21 classes | Documented Merauke land cover change 1990–2019 | **Directly on topic (Merauke)** | 10.3390/su12166623 |
| 7 | Hosny et al. | 2022 | Satellite imagery | Multilevel thresholding (vs Otsu) | Optimized thresholding beats standard Otsu | Thresholding comparison basis | 10.1007/s00521-022-07718-z |
| 8 | Dhillon et al. | 2022 | Landsat 8 + Sentinel-2 (NDVI) | STARFM spatiotemporal fusion | NDVI fusion across sensors | NDVI change detection | 10.3390/rs14030677 |

---

## Citation Notes

- All DOIs were verified via Crossref/OpenAlex and resolve to publisher pages.
- Open-access status: Papers 1, 3, 4, 5, 6 are open access (CC-BY). Papers 2, 7, 8 are subscription/publisher-access; DOI links provided.
- **Gap identified:** No 2020–2026 paper was found that (a) studies the Merauke Food Estate specifically with Sentinel-2/Landsat NDVI/NDWI change detection, or (b) benchmarks Otsu vs. adaptive thresholding with IoU/precision/recall ground-truth evaluation for land clearing. These are appropriate original contributions for the student project.

---

## How to Use in the Report

1. **Introduction / Related Work:** Cite papers 1–5 to establish that Sentinel-2/Landsat NDVI change detection is an established approach for land clearing; cite paper 6 to justify the Merauke/Papua focus.
2. **Methodology:** Use papers 1, 2, 4 for the change-detection pipeline design; paper 7 for the thresholding comparison rationale (Otsu vs adaptive).
3. **Results / Evaluation:** Frame the IoU/precision/recall ground-truth assessment as original work, noting the gap that no existing paper applies these metrics to Merauke land clearing.
4. **Data:** Sentinel-2 (MSI) and Landsat 8/9 (OLI) surface reflectance; compute NDVI and NDWI; produce before/after change masks; segment via Otsu and adaptive thresholding; validate against field-collected or visually interpreted ground truth.

---
*Bibliography compiled 2026-11-22. Search conducted via OpenAlex and Crossref APIs plus web search; all citations verified to resolve via DOI.*