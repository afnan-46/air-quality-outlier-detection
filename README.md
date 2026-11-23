# Error, Event, or Anomaly? Hunting Outliers in Urban Air-Quality Sensor Data

CSE477 Data Mining, Final Project. **Group 7: The Outlier Hunters**
Instructor: Sanzana Karim Lora, Lecturer, CSE, East West University

| Member | ID |
|---|---|
| Nafiz Ibna Mahobub | 2022-3-60-126 |
| Mohammed Afnan Ahmad Bhuiyan | 2024-1-60-228 |
| Esrat Jahan Urmi | 2023-1-60-056 |

## 1. Dataset source

**Air Quality** dataset, UCI Machine Learning Repository (dataset id 360), donated by S. De Vito, ENEA, Italy.
https://archive.ics.uci.edu/dataset/360/air+quality

- 9,357 hourly records, 15 attributes (date, time, 5 metal-oxide sensor responses, 4 reference-analyzer pollutant values, temperature, relative and absolute humidity)
- 10 March 2004 to 4 April 2005, a road-level device in an Italian city
- Missing values are coded as **-200**
- License: CC BY 4.0

Reference: De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008). On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario. *Sensors and Actuators B: Chemical*, 129(2), 750-757.

## 2. Installation requirements

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

In **Google Colab**, everything except `mlxtend` is preinstalled. Uncomment and run the first code cell of the notebook (`!pip install -q mlxtend`).

## 3. How to run

**Option A: notebook (recommended)**
```bash
jupyter notebook notebooks/project_analysis.ipynb
```
Then choose *Run All*. In Colab, upload or mount this whole folder, set the path in the first code cell, and choose *Runtime > Run all*.

**Option B: script**
```bash
python src/analysis.py
```
Both read `data/original/AirQualityUCI.csv` and write everything into `data/cleaned/` and `results/`. A full run takes about 20 seconds. All random steps use `random_state = 42`, so the results are reproducible.

## 4. Main experiments

1. **Data quality and cleaning:** count the -200 codes, check duplicates, timestamp gaps and stuck sensors; drop NMHC(GT) (90% missing) and the 366 device-off hours.
2. **EDA:** summary statistics, distributions, boxplots, daily profile, correlation heatmap, time series.
3. **Feature selection and PCA:** keep 8 standardized features (5 sensors + T, RH, AH); drop C6H6(GT) (r = 0.98 with PT08.S2).
4. **Similarity:** Euclidean vs Manhattan vs Cosine nearest neighbours.
5. **Outlier detection with 5 methods:** Z-score, IQR, Isolation Forest, LOF, DBSCAN; agreement measured with the Jaccard index; consensus = flagged by at least 3 of 5.
6. **Interpretation:** each consensus outlier is labelled sensor error, real pollution event, clean-air episode, or unusual combination, using transparent rules checked against the reference analyzer.
7. **Clustering:** k-Means (k chosen by elbow + silhouette) with vs without outliers; Ward hierarchical and DBSCAN for comparison.
8. **Classification:** CO level (Low/Medium/High) predicted from sensors only, with a Decision Tree and Naive Bayes, on random and chronological splits; effect of removing outliers from training; sensor-drift check.
9. **Association rules:** Apriori on discretized hours (support, confidence, lift).

## 5. Expected outputs

| Location | Content |
|---|---|
| `data/cleaned/AirQuality_cleaned.csv` | 8,991 cleaned hours with engineered time features |
| `data/cleaned/AirQuality_with_outlier_labels.csv` | the same plus each detector's flag, votes, outlier type and cluster |
| `results/figures/` | 21 figures (`01_missing_values.png` ... `21_sensor_drift.png`) |
| `results/tables/` | 21 CSV tables (data quality, statistics, detector agreement, cluster profiles, classification results, association rules, ...) |
| `results/results.json` | every number quoted in the report |
| `report/project_report.pdf` | research-style report |
| `presentation/` | final presentation slides |

Headline results: 216 consensus outliers (2.4% of hours), of which 102 are real pollution events, 62 clean-air episodes, 52 unusual combinations, and 0 sensor errors. k-Means (k = 3) silhouette is 0.264 with and without outliers. The Decision Tree reaches 0.850 accuracy / 0.848 macro F1 on a random split and 0.736 on a chronological split, a drop explained by a 34% drift in the NOx sensor.

## Folder structure

```
CSE477_Group7_Outlier_Hunters/
├── data/
│   ├── original/AirQualityUCI.csv
│   └── cleaned/
├── notebooks/project_analysis.ipynb
├── src/analysis.py
├── results/
│   ├── figures/
│   ├── tables/
│   └── results.json
├── report/project_report.pdf
├── presentation/
├── requirements.txt
└── README.md
```

## Acknowledgements

Libraries: pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn, mlxtend. AI assistance (Claude) was used for learning, code drafting and debugging, as allowed by the course guideline; all members have reviewed and can explain the analysis.
