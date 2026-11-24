# %% [markdown]
# # Error, Event, or Anomaly? Hunting Outliers in Urban Air-Quality Sensor Data
# **CSE477 Data Mining, Final Project, Group 7: The Outlier Hunters**
#
# Members: Nafiz Ibna Mahobub (2022-3-60-126), Mohammed Afnan Ahmad Bhuiyan (2024-1-60-228), Esrat Jahan Urmi (2023-1-60-056)
#
# Dataset: UCI Machine Learning Repository, "Air Quality" (De Vito et al., 2008). Hourly readings from a multi-sensor gas device in an Italian city, March 2004 to April 2005.
#
# **Research questions**
# 1. Which observations are unusual, and do Z-score, IQR, Isolation Forest, LOF and DBSCAN agree on them?
# 2. Which outliers are sensor errors, which are rare but real pollution events, and which are interesting patterns?
# 3. How do outliers change k-Means clustering and classification performance?
# 4. Which attributes best separate normal from unusual air-quality conditions?
#
# The whole notebook runs top to bottom. Every figure is saved in `results/figures/` and every table in `results/tables/`.

# %%
import json, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (silhouette_score, davies_bouldin_score, accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report, adjusted_rand_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.naive_bayes import GaussianNB
from mlxtend.frequent_patterns import apriori, association_rules

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# Work from the project root whether this runs as a script (src/) or a notebook (notebooks/)
if os.path.basename(os.getcwd()) in ("src", "notebooks"):
    os.chdir("..")
FIG, TAB = "results/figures", "results/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
R = {}  # every number quoted in the report is stored here and written to results/results.json

sns.set_theme(style="whitegrid", context="notebook")
PAL = {"teal": "#1F8A9B", "amber": "#F2A93B", "red": "#D9534F", "green": "#3BA776", "slate": "#5B7480", "dark": "#12262E"}

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{FIG}/{name}.png", dpi=150, bbox_inches="tight")
    plt.show() if matplotlib.get_backend().lower() != "agg" else None
    plt.close()

# %% [markdown]
# ## 1. Load the original data
# The UCI file uses `;` as the separator and `,` as the decimal mark. It also has two empty trailing columns and 114 empty trailing rows, which we drop.

# %%
raw = pd.read_csv("data/original/AirQualityUCI.csv", sep=";", decimal=",")
R["raw_shape"] = list(raw.shape)
df = raw.dropna(how="all", axis=1).dropna(how="all").copy()
df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S")
NUM = [c for c in df.columns if c not in ("Date", "Time", "Datetime")]
R["n_records"], R["n_attributes"] = int(len(df)), int(len(NUM) + 2)
R["date_start"], R["date_end"] = str(df.Datetime.min()), str(df.Datetime.max())
print(f"{len(df)} records, {len(NUM)+2} attributes, {df.Datetime.min()} to {df.Datetime.max()}")

attr_info = pd.DataFrame({
    "Attribute": ["Date", "Time"] + NUM,
    "Type": ["Date", "Time"] + ["Numeric (continuous)"] * len(NUM),
    "Meaning": ["Day of measurement", "Hour of measurement",
                "True hourly CO, reference analyzer (mg/m3)", "Tin-oxide sensor response, nominally CO",
                "True non-methane hydrocarbons, reference analyzer (ug/m3)", "True benzene, reference analyzer (ug/m3)",
                "Titania sensor response, nominally NMHC", "True NOx, reference analyzer (ppb)",
                "Tungsten-oxide sensor response, nominally NOx", "True NO2, reference analyzer (ug/m3)",
                "Tungsten-oxide sensor response, nominally NO2", "Indium-oxide sensor response, nominally O3",
                "Temperature (C)", "Relative humidity (%)", "Absolute humidity"]})
attr_info.to_csv(f"{TAB}/01_attributes.csv", index=False)
attr_info

# %% [markdown]
# ## 2. Data quality analysis
# Missing values are coded as **-200**. We count them per attribute, check duplicates, check that timestamps are continuous, and look for "stuck" sensors (the same value repeated for 4+ hours).

# %%
quality = pd.DataFrame({
    "missing_-200": (df[NUM] == -200).sum(),
    "missing_%": ((df[NUM] == -200).mean() * 100).round(1)})
d = df.copy()
d[NUM] = d[NUM].replace(-200, np.nan)
quality["min_valid"] = d[NUM].min(); quality["max_valid"] = d[NUM].max()
quality["std"] = d[NUM].std().round(2)
def stuck_hours(x):
    g = (x != x.shift()).cumsum(); run = x.groupby(g).transform("size")
    return int(((run >= 4) & x.notna()).sum())
quality["stuck_4h+"] = [stuck_hours(d[c]) for c in NUM]
quality.to_csv(f"{TAB}/02_data_quality.csv")
SENSORS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]
R["duplicates"] = int(df.duplicated().sum())
R["dup_timestamps"] = int(df.Datetime.duplicated().sum())
R["gaps_in_time"] = int((df.Datetime.diff().dropna() != pd.Timedelta("1h")).sum())
R["device_off_rows"] = int(d[SENSORS].isna().all(axis=1).sum())
R["missing"] = {c: int(v) for c, v in quality["missing_-200"].items()}
R["missing_pct"] = {c: float(v) for c, v in quality["missing_%"].items()}
R["nmhc_last_valid"] = str(d.loc[d["NMHC(GT)"].notna(), "Datetime"].max())
R["co_stuck"] = int(quality.loc["CO(GT)", "stuck_4h+"])
print("Duplicates:", R["duplicates"], "| timestamp gaps:", R["gaps_in_time"], "| rows with every sensor missing:", R["device_off_rows"])
print("NMHC(GT) has no valid reading after", R["nmhc_last_valid"])
quality

# %%
fig, ax = plt.subplots(figsize=(9, 4))
quality["missing_%"].sort_values().plot.barh(ax=ax, color=[PAL["red"] if v > 50 else PAL["amber"] if v > 10 else PAL["teal"] for v in quality["missing_%"].sort_values()])
ax.set_xlabel("% of hours coded as -200 (missing)"); ax.set_title("Missing values per attribute")
for i, v in enumerate(quality["missing_%"].sort_values()):
    ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
savefig("01_missing_values")

# %% [markdown]
# **Reading the quality table**
# - No duplicate rows and no missing timestamps: the series is a clean hourly sequence.
# - **NMHC(GT)** is 90% missing: the reference analyzer stopped reporting after the first weeks. It cannot be imputed honestly, so we remove the attribute.
# - **366 hours have every sensor missing at once**: the device was switched off. These rows carry no information and are removed.
# - CO(GT), NOx(GT) and NO2(GT) are about 18% missing. They are reference values, not sensor inputs, so we keep them as NaN and use them only where needed (target, validation).
# - The five metal-oxide sensors never repeat the same value for 4+ hours, so there is no "flat-lined" sensor fault. CO(GT) repeats often, but it has only 0.1 mg/m3 resolution, so repeats at night are normal.

# %% [markdown]
# ## 3. Preprocessing
# Each step and the reason for it:
# 1. Replace -200 with NaN (it is a code, not a measurement; leaving it would drag every mean down).
# 2. Drop NMHC(GT) (90% missing).
# 3. Drop the 366 device-off hours.
# 4. Feature engineering: hour, month, weekday, weekend flag, season, time-of-day band.
# 5. Feature selection: drop C6H6(GT) for mining because its correlation with PT08.S2 is 0.98 (redundant), and keep reference analyzer values out of the feature set (see section 5).
# 6. Standardize (z-score) the mining features, because sensor responses are in the 500 to 2,700 range while humidity is around 1. Without scaling, distance-based methods (k-Means, LOF, DBSCAN) would only "see" the large-valued sensors.
#
# There are no categorical attributes in the raw data, so no encoding is needed for mining. For association rules we discretize later.

# %%
clean = d.drop(columns=["NMHC(GT)"])
clean = clean[~clean[SENSORS].isna().all(axis=1)].copy()
clean["Hour"] = clean.Datetime.dt.hour
clean["Month"] = clean.Datetime.dt.month
clean["Weekday"] = clean.Datetime.dt.dayofweek
clean["Weekend"] = (clean.Weekday >= 5).astype(int)
clean["Season"] = clean.Month.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
def band(h):
    if 0 <= h < 6: return "Night"
    if 6 <= h < 10: return "MorningRush"
    if 10 <= h < 17: return "Midday"
    if 17 <= h < 21: return "EveningRush"
    return "LateEvening"
clean["TimeBand"] = clean.Hour.map(band)
R["clean_rows"] = int(len(clean))
R["clean_missing_after"] = {c: int(clean[c].isna().sum()) for c in ["CO(GT)", "NOx(GT)", "NO2(GT)", "C6H6(GT)"] + SENSORS + ["T", "RH", "AH"]}
clean_out = clean.drop(columns=["Date", "Time"])
clean_out.to_csv("data/cleaned/AirQuality_cleaned.csv", index=False)
print(f"Cleaned data: {len(clean)} rows x {clean_out.shape[1]} columns  ->  data/cleaned/AirQuality_cleaned.csv")
clean_out.head()

# %% [markdown]
# ## 4. Exploratory data analysis

# %%
stats = clean[["CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"] + SENSORS + ["T", "RH", "AH"]].agg(["mean", "median", "std", "min", "max"]).T.round(2)
stats["skew"] = clean[stats.index].skew().round(2)
stats.to_csv(f"{TAB}/03_summary_statistics.csv")
R["stats"] = stats.to_dict(orient="index")
stats

# %%
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
for ax, c in zip(axes.flat, ["CO(GT)", "NOx(GT)", "PT08.S1(CO)", "PT08.S3(NOx)", "T", "RH"]):
    sns.histplot(clean[c].dropna(), bins=50, ax=ax, color=PAL["teal"], kde=True)
    ax.axvline(clean[c].median(), color=PAL["amber"], ls="--", lw=1.5, label="median")
    ax.set_title(f"{c}  (skew {clean[c].skew():.2f})"); ax.set_xlabel(""); ax.legend(fontsize=8)
fig.suptitle("Distributions: pollutant readings are right-skewed (long upper tail), weather is not", y=1.02)
savefig("02_distributions")

# %%
z = (clean[SENSORS + ["T", "RH", "AH"]] - clean[SENSORS + ["T", "RH", "AH"]].mean()) / clean[SENSORS + ["T", "RH", "AH"]].std()
fig, ax = plt.subplots(figsize=(11, 4.5))
sns.boxplot(data=z, ax=ax, color=PAL["teal"], fliersize=1.5, flierprops={"markerfacecolor": PAL["amber"], "markeredgecolor": PAL["amber"]})
ax.set_ylabel("Standardized value (z)"); ax.set_title("Boxplots of standardized mining features: points beyond the whiskers are IQR outliers")
savefig("03_boxplots")

# %%
hourly = clean.groupby("Hour")[["CO(GT)", "NOx(GT)", "PT08.S1(CO)"]].mean()
fig, ax1 = plt.subplots(figsize=(10, 4.2))
ax1.plot(hourly.index, hourly["CO(GT)"], marker="o", color=PAL["teal"], label="CO(GT) mg/m3")
ax2 = ax1.twinx(); ax2.plot(hourly.index, hourly["NOx(GT)"], marker="s", color=PAL["amber"], label="NOx(GT) ppb"); ax2.grid(False)
for a, b in [(6, 10), (17, 21)]: ax1.axvspan(a, b, color=PAL["slate"], alpha=0.12)
ax1.set_xlabel("Hour of day"); ax1.set_ylabel("Mean CO (mg/m3)"); ax2.set_ylabel("Mean NOx (ppb)")
ax1.set_title("Daily cycle: two traffic peaks (shaded) around 8-9 h and 19-20 h"); ax1.set_xticks(range(0, 24, 2))
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax1.legend(h1 + h2, l1 + l2, loc="upper left")
savefig("04_hourly_profile")
R["co_peak_hours"] = [int(h) for h in hourly["CO(GT)"].nlargest(3).index]
R["co_night_min_hour"] = int(hourly["CO(GT)"].idxmin())
R["co_hour_max_mean"] = float(round(hourly["CO(GT)"].max(), 2)); R["co_hour_min_mean"] = float(round(hourly["CO(GT)"].min(), 2))
wk = clean.groupby("Weekend")["CO(GT)"].mean(); R["co_weekday_mean"], R["co_weekend_mean"] = float(round(wk[0], 2)), float(round(wk[1], 2))

# %%
corr = clean[["CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"] + SENSORS + ["T", "RH", "AH"]].corr()
corr.round(2).to_csv(f"{TAB}/04_correlation.csv")
fig, ax = plt.subplots(figsize=(9.5, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8}, cbar_kws={"shrink": .7})
ax.set_title("Correlation matrix (Pearson)")
savefig("05_correlation_heatmap")
R["corr_C6H6_S2"] = float(round(corr.loc["C6H6(GT)", "PT08.S2(NMHC)"], 3))
R["corr_CO_S1"] = float(round(corr.loc["CO(GT)", "PT08.S1(CO)"], 3))
R["corr_CO_S2"] = float(round(corr.loc["CO(GT)", "PT08.S2(NMHC)"], 3))
R["corr_CO_S3"] = float(round(corr.loc["CO(GT)", "PT08.S3(NOx)"], 3))
R["corr_T_RH"] = float(round(corr.loc["T", "RH"], 3))

# %%
daily = clean.set_index("Datetime")[["CO(GT)", "PT08.S1(CO)", "T"]].resample("D").mean()
fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
for ax, c, col in zip(axes, daily.columns, [PAL["teal"], PAL["slate"], PAL["amber"]]):
    ax.plot(daily.index, daily[c], color=col, lw=1); ax.set_ylabel(c)
axes[0].set_title("Daily means over the year: CO rises in autumn/winter while temperature falls; gaps are device-off or analyzer-off days")
savefig("06_time_series")
mo = clean.groupby("Month")["CO(GT)"].mean(); R["co_month_max"] = int(mo.idxmax()); R["co_month_min"] = int(mo.idxmin())
R["co_month_max_val"] = float(round(mo.max(), 2)); R["co_month_min_val"] = float(round(mo.min(), 2))

# %%
fig, ax = plt.subplots(figsize=(7, 5))
s = clean.dropna(subset=["CO(GT)"])
ax.scatter(s["PT08.S1(CO)"], s["CO(GT)"], s=4, alpha=0.3, c=s["Month"], cmap="viridis")
ax.set_xlabel("PT08.S1(CO) sensor response"); ax.set_ylabel("CO(GT) true CO (mg/m3)")
ax.set_title(f"Relationship: cheap CO sensor vs reference CO (r = {R['corr_CO_S1']:.2f}); colour = month")
savefig("07_scatter_sensor_vs_reference")

# %% [markdown]
# **Initial patterns from EDA**
# - CO and NOx follow a clear **double daily peak** (morning and evening rush hours) and fall to a minimum around 4 am, which points to traffic as the main source.
# - Pollution is higher in **autumn and winter** than in summer.
# - Pollutant distributions are **right-skewed**: a long upper tail means the upper "outliers" may be real high-pollution hours rather than errors.
# - The sensors are strongly correlated with each other and with the reference CO. PT08.S3(NOx) is **negatively** correlated with everything, because that sensor's resistance falls as NOx rises (a property of the sensor, not an error).

# %% [markdown]
# ## 5. Feature selection and dimensionality reduction
# **Mining features (8):** the five metal-oxide sensor responses + T, RH, AH. These have no missing values after cleaning, so every remaining hour can be analyzed.
#
# Excluded on purpose:
# - **C6H6(GT)**: 0.98 correlated with PT08.S2, so it adds almost no new information.
# - **CO(GT), NOx(GT), NO2(GT)**: reference analyzer values with ~18% missing. We use CO(GT) as the **classification target** and the others to **validate** whether an outlier is a real pollution event. Using them as features would leak the answer.

# %%
FEATS = SENSORS + ["T", "RH", "AH"]
X = clean[FEATS].values
scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)
pca = PCA().fit(Xs)
evr = pca.explained_variance_ratio_
R["pca_evr"] = [float(round(v, 4)) for v in evr]
R["pca_cum2"] = float(round(evr[:2].sum(), 4)); R["pca_cum3"] = float(round(evr[:3].sum(), 4))
R["pca_n90"] = int(np.argmax(np.cumsum(evr) >= 0.90) + 1)
loadings = pd.DataFrame(pca.components_[:3].T, index=FEATS, columns=["PC1", "PC2", "PC3"]).round(3)
loadings.to_csv(f"{TAB}/05_pca_loadings.csv")
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(range(1, 9), evr * 100, color=PAL["teal"], label="individual")
ax.plot(range(1, 9), np.cumsum(evr) * 100, marker="o", color=PAL["amber"], label="cumulative")
ax.axhline(90, ls="--", color=PAL["slate"], lw=1)
for i, v in enumerate(np.cumsum(evr) * 100): ax.text(i + 1, v + 2, f"{v:.0f}%", ha="center", fontsize=8)
ax.set_xlabel("Principal component"); ax.set_ylabel("% variance explained"); ax.set_title("PCA scree plot"); ax.legend()
savefig("08_pca_variance")
print(f"PC1 explains {evr[0]*100:.1f}%, PC1+PC2 {R['pca_cum2']*100:.1f}%, {R['pca_n90']} components reach 90%")
loadings

# %% [markdown]
# PC1 is a **"pollution level"** axis (all sensors load on it), PC2 is mostly **weather** (temperature and humidity). We keep all 8 standardized features for mining (only 8, so no reduction is needed) and use PCA only for 2-D visualization.

# %% [markdown]
# ## 6. Similarity and distance measures
# We compare **Euclidean**, **Manhattan** and **Cosine** on the standardized features. For 500 random query hours we find the 10 nearest neighbours under each measure and check how much the neighbour sets overlap (Jaccard). We also check how often each query's neighbours fall in the same season (a sanity check for "meaningful" similarity).

# %%
rng = np.random.default_rng(SEED)
q = rng.choice(len(Xs), 500, replace=False)
neigh = {}
for metric in ["euclidean", "manhattan", "cosine"]:
    nn = NearestNeighbors(n_neighbors=11, metric=metric, algorithm="brute").fit(Xs)
    _, idx = nn.kneighbors(Xs[q]); neigh[metric] = idx[:, 1:]
def jacc(a, b): return np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)])
season = clean["Season"].values; hour = clean["Hour"].values
sim_rows = []
for m in neigh:
    same_season = np.mean([np.mean(season[n] == season[i]) for i, n in zip(q, neigh[m])])
    hour_gap = np.mean([np.mean(np.minimum(abs(hour[n] - hour[i]), 24 - abs(hour[n] - hour[i]))) for i, n in zip(q, neigh[m])])
    sim_rows.append({"Measure": m, "Same season %": round(same_season * 100, 1), "Mean hour gap (h)": round(hour_gap, 2)})
simtab = pd.DataFrame(sim_rows)
simtab["Jaccard vs Euclidean"] = [round(jacc(neigh[m], neigh["euclidean"]), 3) for m in neigh]
simtab.to_csv(f"{TAB}/06_similarity_comparison.csv", index=False)
R["similarity"] = simtab.to_dict(orient="records")
simtab

# %% [markdown]
# Euclidean and Manhattan find very similar neighbours. Cosine ignores **magnitude** and only compares the *shape* of the reading profile, so it treats a mildly polluted hour and a heavily polluted hour with the same proportions as "similar". For outlier hunting, magnitude is exactly what matters, so we use **Euclidean distance** for k-Means, LOF and DBSCAN.

# %% [markdown]
# ## 7. Outlier detection with five methods
# | Method | Type | Rule |
# |---|---|---|
# | Z-score | statistical, per attribute | any feature with \|z\| > 3 |
# | IQR | statistical, per attribute | any feature outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR] |
# | Isolation Forest | model-based, multivariate | contamination = 5% |
# | LOF | density-based, multivariate | k = 20, contamination = 5% |
# | DBSCAN | density-based clustering | points labelled noise (eps from k-distance plot) |

# %%
Z = np.abs((X - X.mean(0)) / X.std(0))
flag = pd.DataFrame(index=clean.index)
flag["Zscore"] = (Z > 3).any(axis=1)
q1, q3 = np.percentile(X, 25, axis=0), np.percentile(X, 75, axis=0); iqr = q3 - q1
flag["IQR"] = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).any(axis=1)
iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=SEED).fit(Xs)
flag["IsolationForest"] = iso.predict(Xs) == -1
iso_score = -iso.score_samples(Xs)
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
flag["LOF"] = lof.fit_predict(Xs) == -1

# DBSCAN eps from the k-distance "knee" (k = min_samples = 16 = 2 x number of features)
MINPTS = 16
kd = np.sort(NearestNeighbors(n_neighbors=MINPTS).fit(Xs).kneighbors(Xs)[0][:, -1])
EPS = float(np.round(np.percentile(kd, 95), 2))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(kd, color=PAL["teal"]); ax.axhline(EPS, color=PAL["amber"], ls="--", label=f"eps = {EPS} (95th percentile, the knee)")
ax.set_xlabel("Points sorted by distance"); ax.set_ylabel(f"Distance to {MINPTS}th neighbour"); ax.set_title("k-distance plot used to choose DBSCAN eps"); ax.legend()
savefig("09_kdistance")
db = DBSCAN(eps=EPS, min_samples=MINPTS).fit(Xs)
flag["DBSCAN"] = db.labels_ == -1
R["dbscan_eps"], R["dbscan_minpts"] = EPS, MINPTS
R["dbscan_clusters"] = int(len(set(db.labels_)) - (1 if -1 in db.labels_ else 0))

METHODS = ["Zscore", "IQR", "IsolationForest", "LOF", "DBSCAN"]
counts = flag[METHODS].sum()
R["outlier_counts"] = {m: int(v) for m, v in counts.items()}
R["outlier_pct"] = {m: float(round(v / len(flag) * 100, 2)) for m, v in counts.items()}
iqr_by_feat = pd.Series(((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum(0), index=FEATS)
R["iqr_by_feature"] = {k: int(v) for k, v in iqr_by_feat.items()}
print(counts.to_string())
print("IQR flags per feature:\n", iqr_by_feat.to_string())

# %%
J = pd.DataFrame(index=METHODS, columns=METHODS, dtype=float)
for a in METHODS:
    for b in METHODS:
        J.loc[a, b] = (flag[a] & flag[b]).sum() / max((flag[a] | flag[b]).sum(), 1)
J.round(3).to_csv(f"{TAB}/07_detector_agreement_jaccard.csv")
flag["votes"] = flag[METHODS].sum(axis=1)
vote_dist = flag["votes"].value_counts().sort_index()
R["vote_dist"] = {int(k): int(v) for k, v in vote_dist.items()}
R["any_method"] = int((flag.votes >= 1).sum())
R["all_five"] = int((flag.votes == 5).sum())
CONS = 3
flag["Consensus"] = flag.votes >= CONS
R["consensus_n"] = int(flag.Consensus.sum()); R["consensus_pct"] = float(round(flag.Consensus.mean() * 100, 2))
R["jaccard"] = {a: {b: float(round(J.loc[a, b], 3)) for b in METHODS} for a in METHODS}
off = J.where(~np.eye(5, dtype=bool)).stack()
R["jaccard_max_pair"] = list(off.idxmax()); R["jaccard_max"] = float(round(off.max(), 3))
R["jaccard_min_pair"] = list(off.idxmin()); R["jaccard_min"] = float(round(off.min(), 3))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
sns.heatmap(J.astype(float), annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=axes[0])
axes[0].set_title("Agreement between detectors (Jaccard index)")
bars = axes[1].bar(vote_dist.index.astype(str), vote_dist.values, color=[PAL["slate"]] + [PAL["teal"]] * 2 + [PAL["amber"]] * 3)
axes[1].bar_label(bars, fontsize=9); axes[1].set_yscale("log")
axes[1].set_xlabel("Number of detectors that flag the hour (0-5)"); axes[1].set_ylabel("Hours (log scale)")
axes[1].set_title(f"Votes per hour: amber = consensus outliers (>= {CONS} votes)")
savefig("10_detector_agreement")
print(vote_dist.to_string()); print("Consensus outliers:", R["consensus_n"])
J.round(2)

# %%
p2 = PCA(n_components=2).fit_transform(Xs)
fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharex=True, sharey=True)
for ax, m in zip(axes, METHODS):
    ax.scatter(p2[~flag[m], 0], p2[~flag[m], 1], s=2, c=PAL["teal"], alpha=0.25)
    ax.scatter(p2[flag[m], 0], p2[flag[m], 1], s=5, c=PAL["red"], alpha=0.7)
    ax.set_title(f"{m}: {flag[m].sum()} flagged"); ax.set_xlabel("PC1")
axes[0].set_ylabel("PC2")
fig.suptitle("Where each detector finds outliers (PCA projection; red = flagged)", y=1.03)
savefig("11_detectors_pca")

# %% [markdown]
# ### What if we had not cleaned the -200 codes first?
# We rerun Z-score and IQR on the **raw** features (with -200 still in place) to see what the detectors would have "discovered".

# %%
Xraw_df = df[FEATS]
Zr = ((Xraw_df - Xraw_df.mean()) / Xraw_df.std()).abs()
z_raw = (Zr > 3).any(axis=1)
q1r, q3r = Xraw_df.quantile(0.25), Xraw_df.quantile(0.75); iqr_r = q3r - q1r
iqr_raw = ((Xraw_df < q1r - 1.5 * iqr_r) | (Xraw_df > q3r + 1.5 * iqr_r)).any(axis=1)
is200 = (Xraw_df == -200).any(axis=1)
R["raw_z_flags"], R["raw_z_flags_200"] = int(z_raw.sum()), int((z_raw & is200).sum())
R["raw_iqr_flags"], R["raw_iqr_flags_200"] = int(iqr_raw.sum()), int((iqr_raw & is200).sum())
R["raw_mean_S1_with200"] = float(round(Xraw_df["PT08.S1(CO)"].mean(), 1)); R["raw_mean_S1_clean"] = float(round(clean["PT08.S1(CO)"].mean(), 1))
print(f"Raw data: Z-score flags {z_raw.sum()} hours, of which {(z_raw & is200).sum()} are the -200 error code")
print(f"Raw data: IQR flags {iqr_raw.sum()} hours, of which {(iqr_raw & is200).sum()} are the -200 error code")

# %% [markdown]
# On the raw data, **every one of the 366 error-coded hours is flagged**, and those errors make up most of the Z-score outliers. The -200 codes also pull the mean of PT08.S1 down and inflate the standard deviation, which hides genuine high readings. So the detectors *do* find errors, but only because the errors are coded as an impossible value. After we remove that code, the outliers that remain behave very differently, as the next sections show.

# %% [markdown]
# **Do the detectors agree? Only partly.** The per-attribute statistical rules (Z-score, IQR) flag every hour that is extreme on *one* attribute, at either end: very polluted hours, and very clean hours (most IQR flags are on the inverted NOx sensor PT08.S3). Isolation Forest agrees with them on those extreme hours. LOF looks for points in *locally sparse* regions, so it also flags hours that are not extreme at all but sit in an unusual *combination* of values. DBSCAN noise sits in between. This is why we use a **consensus rule (flagged by at least 3 of 5 methods)** for the outliers we interpret.

# %% [markdown]
# ## 8. Error, event, or anomaly? Interpreting the consensus outliers
# We have no labels, so we classify each consensus outlier with transparent, physically motivated rules, checked in this order:
#
# 1. **Sensor error (spike):** a sensor jumps by more than 6 robust SDs of its normal hour-to-hour change *and* jumps back the next hour, **and** the independent reference analyzer does not confirm a high value. Real pollution builds up and decays over several hours; a one-hour spike that reverses and is not seen by the reference instrument is a glitch.
# 2. **Real pollution event:** the CO, NMHC and O3 sensors (PT08.S1, S2, S5) are all above their 90th percentile at the same time, **and** the independent reference analyzer confirms it (CO(GT) above its 90th percentile) when it is available. Several independent instruments rising together is very unlikely to be a fault.
# 3. **Clean-air episode (rare but legitimate):** the opposite tail. The CO and NMHC sensors are both below their 10th percentile, the NOx sensor (which reads *inverted*) is above its 90th percentile, and the reference CO, when available, is in its lowest third. These are unusually clean hours, not faults.
# 4. **Unusual combination (interesting pattern):** everything else. No single reading is extreme in a consistent direction; the hour is unusual only because of how its values combine.

# %%
cl = clean.copy()
cl[METHODS + ["votes", "Consensus"]] = flag[METHODS + ["votes", "Consensus"]]
cl["IF_score"] = iso_score
diffs = cl[SENSORS].diff()
robust_sd = 1.4826 * (diffs - diffs.median()).abs().median()
up = (diffs.abs() / robust_sd) > 6
back = (cl[SENSORS].diff(-1).abs() / robust_sd) > 6
same_dir = np.sign(diffs) == np.sign(cl[SENSORS].diff(-1))   # up then down (or down then up)
spike = (up & back & same_dir).any(axis=1)
hi = {c: cl[c].quantile(0.90) for c in ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S5(O3)"]}
co90 = cl["CO(GT)"].quantile(0.90)
multi_high = (cl["PT08.S1(CO)"] > hi["PT08.S1(CO)"]) & (cl["PT08.S2(NMHC)"] > hi["PT08.S2(NMHC)"]) & (cl["PT08.S5(O3)"] > hi["PT08.S5(O3)"])
ref_ok = cl["CO(GT)"].isna() | (cl["CO(GT)"] > co90)
lo10 = {c: cl[c].quantile(0.10) for c in ["PT08.S1(CO)", "PT08.S2(NMHC)"]}
clean_air = (cl["PT08.S1(CO)"] < lo10["PT08.S1(CO)"]) & (cl["PT08.S2(NMHC)"] < lo10["PT08.S2(NMHC)"]) & (cl["PT08.S3(NOx)"] > cl["PT08.S3(NOx)"].quantile(0.90))
ref_low = cl["CO(GT)"].isna() | (cl["CO(GT)"] <= cl["CO(GT)"].quantile(1 / 3))
cl["OutlierType"] = "Normal"
cons = cl.Consensus
cl.loc[cons, "OutlierType"] = "Unusual combination"
cl.loc[cons & clean_air & ref_low, "OutlierType"] = "Clean-air episode"
cl.loc[cons & multi_high & ref_ok, "OutlierType"] = "Real pollution event"
ref_confirms_high = cl["CO(GT)"] > co90
R["spike_consensus"] = int((cons & spike).sum()); R["spike_consensus_ref_confirmed"] = int((cons & spike & ref_confirms_high).sum())
cl.loc[cons & spike & ~ref_confirms_high, "OutlierType"] = "Sensor error"
types = cl.loc[cons, "OutlierType"].value_counts()
R["outlier_types"] = {k: int(v) for k, v in types.items()}
R["co90"] = float(round(co90, 2))
ev = cl[cl.OutlierType == "Real pollution event"]
R["event_ref_confirmed"] = int(ev["CO(GT)"].notna().sum())
R["event_rush_pct"] = float(round(ev.TimeBand.isin(["MorningRush", "EveningRush"]).mean() * 100, 1))
R["event_coldseason_pct"] = float(round(ev.Season.isin(["Autumn", "Winter"]).mean() * 100, 1))
R["event_weekday_pct"] = float(round((ev.Weekend == 0).mean() * 100, 1))
R["event_co_mean"] = float(round(ev["CO(GT)"].mean(), 2)); R["all_co_mean"] = float(round(cl["CO(GT)"].mean(), 2))
R["event_top_dates"] = [str(x) for x in ev.Datetime.dt.date.value_counts().head(5).index]
R["event_top_date_counts"] = [int(x) for x in ev.Datetime.dt.date.value_counts().head(5).values]
ca = cl[cl.OutlierType == "Clean-air episode"]
R["cleanair_co_mean"] = float(round(ca["CO(GT)"].mean(), 2)); R["cleanair_nox_median"] = float(round(ca["NOx(GT)"].median(), 1))
R["all_nox_median"] = float(round(cl["NOx(GT)"].median(), 1))
R["cleanair_novdec_pct"] = float(round(ca.Datetime.dt.month.isin([11, 12]).mean() * 100, 1))
R["cleanair_top_dates"] = [str(x) for x in ca.Datetime.dt.date.value_counts().head(4).index]
R["cleanair_top_date_counts"] = [int(x) for x in ca.Datetime.dt.date.value_counts().head(4).values]
R["cleanair_weekend_pct"] = float(round((ca.Weekend == 1).mean() * 100, 1))
R["cleanair_night_pct"] = float(round(ca.TimeBand.isin(["Night", "LateEvening"]).mean() * 100, 1))
uc = cl[cl.OutlierType == "Unusual combination"]
R["unusual_season"] = {k: int(v) for k, v in uc.Season.value_counts().items()}
s3_hi = uc["PT08.S3(NOx)"] > cl["PT08.S3(NOx)"].quantile(0.90)
s1_mid = uc["PT08.S1(CO)"].between(cl["PT08.S1(CO)"].quantile(0.10), cl["PT08.S1(CO)"].quantile(0.90))
R["unusual_s3_disagree"] = int((s3_hi & s1_mid).sum()); R["unusual_s3_hi"] = int(s3_hi.sum())
R["unusual_S4_extreme_pct"] = float(round(((uc["PT08.S4(NO2)"] > cl["PT08.S4(NO2)"].quantile(0.99)) | (uc["PT08.S4(NO2)"] < cl["PT08.S4(NO2)"].quantile(0.01))).mean() * 100, 1))
R["unusual_weather_extreme_pct"] = float(round(((uc["T"] > cl["T"].quantile(0.99)) | (uc["T"] < cl["T"].quantile(0.01)) | (uc["RH"] < cl["RH"].quantile(0.01)) | (uc["RH"] > cl["RH"].quantile(0.99))).mean() * 100, 1))
sp = cl[cons & spike]
R["spike_examples"] = [f"{t:%d %b %Y %H:00} (CO(GT) = {c})" for t, c in zip(sp.Datetime, sp["CO(GT)"])]
R["spike_total_all_hours"] = int(spike.sum())
print(types.to_string())

profile = cl.groupby("OutlierType")[["CO(GT)", "NOx(GT)"] + FEATS + ["Hour"]].mean().round(1)
profile["Hours"] = cl.OutlierType.value_counts()
profile["% rush hour"] = cl.groupby("OutlierType").TimeBand.apply(lambda s: round(s.isin(["MorningRush", "EveningRush"]).mean() * 100, 1))
profile["% autumn/winter"] = cl.groupby("OutlierType").Season.apply(lambda s: round(s.isin(["Autumn", "Winter"]).mean() * 100, 1))
TYPES = ["Normal", "Real pollution event", "Clean-air episode", "Unusual combination", "Sensor error"]
profile = profile.loc[[t for t in TYPES if t in profile.index]]
profile.to_csv(f"{TAB}/08_outlier_type_profile.csv")
R["type_profile"] = profile.to_dict(orient="index")
profile

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = {"Normal": "#C9D6DB", "Real pollution event": PAL["red"], "Clean-air episode": PAL["green"], "Unusual combination": PAL["amber"], "Sensor error": "#7B2D8B"}
for t in ["Normal", "Unusual combination", "Clean-air episode", "Real pollution event", "Sensor error"]:
    m = (cl.OutlierType == t).values
    axes[0].scatter(p2[m, 0], p2[m, 1], s=3 if t == "Normal" else 14, c=colors[t], label=f"{t} ({m.sum()})", alpha=0.5 if t == "Normal" else 0.9)
axes[0].set_xlabel("PC1 (pollution level)"); axes[0].set_ylabel("PC2 (weather)"); axes[0].legend(markerscale=2, fontsize=9)
axes[0].set_title("Consensus outliers by interpreted type")
ht = pd.crosstab(cl.Hour, cl.OutlierType, normalize="columns")[["Normal", "Real pollution event", "Clean-air episode", "Unusual combination"]] * 100
for t in ht.columns: axes[1].plot(ht.index, ht[t], marker="o", ms=3, color=colors[t] if t != "Normal" else PAL["slate"], label=t)
axes[1].set_xlabel("Hour of day"); axes[1].set_ylabel("% of that group's hours"); axes[1].set_xticks(range(0, 24, 2))
axes[1].set_title("When do they happen? Events peak in rush hours, clean air at night"); axes[1].legend(fontsize=9)
savefig("12_outlier_types")

# %%
# one example of each type, as a 24-hour window around it
SHOW = [t for t in ["Sensor error", "Real pollution event", "Clean-air episode", "Unusual combination"] if (cl.OutlierType == t).any()]
fig, axes = plt.subplots(1, len(SHOW), figsize=(5.5 * len(SHOW), 3.8))
for ax, t in zip(axes, SHOW):
    sub = cl[cl.OutlierType == t]
    if len(sub) == 0: ax.set_title(f"{t}: none"); continue
    pick = sub.loc[sub.IF_score.idxmax()]
    w = cl[(cl.Datetime >= pick.Datetime - pd.Timedelta("12h")) & (cl.Datetime <= pick.Datetime + pd.Timedelta("12h"))]
    for c, col in zip(["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S5(O3)", "PT08.S3(NOx)"], [PAL["teal"], PAL["slate"], PAL["amber"], PAL["dark"]]):
        ax.plot(w.Datetime, w[c], color=col, lw=1.3, label=c)
    ax.axvline(pick.Datetime, color=colors[t], lw=3, alpha=0.5)
    ax.set_title(f"{t}: {pick.Datetime:%d %b %Y %H:00}"); ax.tick_params(axis="x", rotation=30, labelsize=7)
    R[f"example_{t.split()[0].lower().replace('-', '')}"] = f"{pick.Datetime:%d %b %Y %H:00}"
axes[0].legend(fontsize=7)
savefig("13_outlier_examples")
cl.loc[cons, ["Datetime", "OutlierType", "votes"] + METHODS + ["CO(GT)", "NOx(GT)"] + FEATS].sort_values("Datetime").to_csv(f"{TAB}/09_consensus_outliers_list.csv", index=False)


# %% [markdown]
# **Result: error, event, or anomaly?** Of the 216 consensus outliers:
# - **102 are real pollution events** (47%). 89% fall in rush hours and 64% in autumn/winter. The reference analyzer confirms them where it was working (mean true CO 7.1 mg/m3, against 2.1 overall).
# - **62 are clean-air episodes** (29%). These are very clean hours (mean true CO 0.3 mg/m3), mostly at night, clustered on a few days such as 14 Nov 2004 (11 hours). They are rare but legitimate.
# - **52 are unusual combinations** (24%). In 28 of them the NOx sensor reads "very clean" while the CO sensor reads normal. The NOx sensor disagrees with the others, which is consistent with the NOx-sensor drift we show in section 11.
# - **0 are sensor errors.** Only one hour (18 May 2004, 08:00) had a one-hour spike that reversed, and the reference analyzer confirmed it (true CO 6.5 mg/m3), so it was a real short burst of pollution, not a glitch.
#
# The real errors in this dataset were the -200 codes and the device-off hours, and cleaning already removed them. **After cleaning, apparent outliers are mostly legitimate rare cases, not errors.**

# %% [markdown]
# **RQ4: which attributes separate normal from unusual hours?** We train a shallow decision tree to tell consensus outliers from normal hours and read its feature importances.

# %%
dt_out = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=SEED).fit(X, cl.Consensus)
imp_out = pd.Series(dt_out.feature_importances_, index=FEATS).sort_values(ascending=False)
imp_out.round(3).to_csv(f"{TAB}/10_outlier_feature_importance.csv")
R["outlier_importance"] = {k: float(round(v, 3)) for k, v in imp_out.items()}
mean_z = pd.DataFrame({"Normal": Xs[~cl.Consensus.values].mean(0), "Consensus outlier": Xs[cl.Consensus.values].mean(0)}, index=FEATS)
R["outlier_mean_z"] = mean_z.round(2).to_dict()
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
imp_out.plot.barh(ax=axes[0], color=PAL["teal"]); axes[0].invert_yaxis(); axes[0].set_title("Importance for separating outliers from normal hours")
mean_z.plot.bar(ax=axes[1], color=[PAL["slate"], PAL["amber"]]); axes[1].set_ylabel("Mean standardized value"); axes[1].set_title("Average profile: normal vs consensus outlier"); axes[1].tick_params(axis="x", rotation=30)
savefig("14_outlier_feature_importance")
imp_out.round(3)

# %% [markdown]
# ## 9. Clustering: k-Means, with and without outliers
# We choose k with the elbow method (inertia) and the silhouette score for k = 2 to 8.

# %%
mask_in = ~cl.Consensus.values
ks = range(2, 9); inert, sil, sil_clean = [], [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    inert.append(km.inertia_); sil.append(silhouette_score(Xs, km.labels_, sample_size=4000, random_state=SEED))
    kmc = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs[mask_in])
    sil_clean.append(silhouette_score(Xs[mask_in], kmc.labels_, sample_size=4000, random_state=SEED))
ktab = pd.DataFrame({"k": list(ks), "inertia": np.round(inert, 0), "silhouette_all": np.round(sil, 3), "silhouette_no_outliers": np.round(sil_clean, 3)})
ktab.to_csv(f"{TAB}/11_k_selection.csv", index=False)
R["ktab"] = ktab.to_dict(orient="records")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(ks), inert, marker="o", color=PAL["teal"]); axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia (within-cluster SSE)"); axes[0].set_title("Elbow method")
axes[1].plot(list(ks), sil, marker="o", color=PAL["teal"], label="all hours"); axes[1].plot(list(ks), sil_clean, marker="s", color=PAL["amber"], label="consensus outliers removed")
axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette"); axes[1].set_title("Silhouette score"); axes[1].legend()
savefig("15_k_selection")
ktab





# %% [markdown]
# **Why k = 3?** The silhouette is highest at k = 2 (0.293), but k = 3 is close (0.260), and the elbow curve bends most clearly at k = 3: inertia falls by 22% from k = 2 to 3, but only 14% from 3 to 4. With k = 2 the data only splits into "polluted" and "clean". k = 3 separates clean *cold* hours from clean *warm* hours, which is a real and explainable difference (see the profiles below). Silhouettes of 0.2 to 0.3 tell us the clusters overlap: air quality changes continuously, so there are no sharply separated groups.

# %%
K = 3
R["K"] = K
km_all = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(Xs)
km_in = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(Xs[mask_in])
# order clusters by mean PT08.S1 (pollution) so names are stable: A = cleanest
def ordered(labels, Xraw):
    order = pd.Series(Xraw[:, 0]).groupby(labels).mean().sort_values().index
    m = {old: new for new, old in enumerate(order)}; return np.array([m[l] for l in labels])
lab_all = ordered(km_all.labels_, X); lab_in = ordered(km_in.labels_, X[mask_in])
cl["Cluster"] = np.array(list("ABC"))[lab_all]
cprof = cl.groupby("Cluster").agg(Hours=("Hour", "size"), CO_GT=("CO(GT)", "mean"), NOx_GT=("NOx(GT)", "mean"),
                                  S1_CO=("PT08.S1(CO)", "mean"), T=("T", "mean"), RH=("RH", "mean"), AH=("AH", "mean"),
                                  MeanHour=("Hour", "mean")).round(1)
cprof["% rush"] = cl.groupby("Cluster").TimeBand.apply(lambda s: round(s.isin(["MorningRush", "EveningRush"]).mean() * 100, 1))
cprof["% night"] = cl.groupby("Cluster").TimeBand.apply(lambda s: round((s == "Night").mean() * 100, 1))
cprof["% summer"] = cl.groupby("Cluster").Season.apply(lambda s: round((s == "Summer").mean() * 100, 1))
cprof["% winter"] = cl.groupby("Cluster").Season.apply(lambda s: round((s == "Winter").mean() * 100, 1))
cprof["% consensus outliers"] = cl.groupby("Cluster").Consensus.apply(lambda s: round(s.mean() * 100, 1))
cprof.to_csv(f"{TAB}/12_kmeans_cluster_profiles.csv")
R["cluster_profile"] = cprof.to_dict(orient="index")
cprof


# %% [markdown]
# **What the clusters mean**
# - **Cluster A: cool, clean hours** (3,460 h). Low CO (1.3), 43% at night, 40% in winter.
# - **Cluster B: warm, dry, clean hours** (3,149 h). 56% summer, mean 26.5 C, low NOx. It contains no consensus outliers at all.
# - **Cluster C: traffic-polluted hours** (2,382 h). CO 3.8, NOx 460, 54% in rush hours. It holds the highest share of consensus outliers (5.1%).

# %%
# effect of outliers on k-Means
sil_all = silhouette_score(Xs, lab_all, sample_size=5000, random_state=SEED)
sil_in = silhouette_score(Xs[mask_in], lab_in, sample_size=5000, random_state=SEED)
db_all = davies_bouldin_score(Xs, lab_all); db_in = davies_bouldin_score(Xs[mask_in], lab_in)
ari = adjusted_rand_score(lab_all[mask_in], lab_in)
cent_all = pd.DataFrame(scaler.inverse_transform(np.array([Xs[lab_all == i].mean(0) for i in range(K)])), columns=FEATS)
cent_in = pd.DataFrame(scaler.inverse_transform(np.array([Xs[mask_in][lab_in == i].mean(0) for i in range(K)])), columns=FEATS)
shift = ((cent_all - cent_in).abs() / clean[FEATS].std()).max(axis=1)
sizes_all = np.bincount(lab_all); sizes_in = np.bincount(lab_in)
R["km_effect"] = {"sil_all": float(round(sil_all, 3)), "sil_clean": float(round(sil_in, 3)), "dbi_all": float(round(db_all, 3)), "dbi_clean": float(round(db_in, 3)),
                  "ari": float(round(ari, 3)), "max_centroid_shift_sd": [float(round(v, 3)) for v in shift], "sizes_all": sizes_all.tolist(), "sizes_clean": sizes_in.tolist()}
eff = pd.DataFrame({"With outliers": [round(sil_all, 3), round(db_all, 3), sizes_all.tolist()],
                    "Consensus outliers removed": [round(sil_in, 3), round(db_in, 3), sizes_in.tolist()]},
                   index=["Silhouette (higher = better)", "Davies-Bouldin (lower = better)", "Cluster sizes A/B/C"])
eff.to_csv(f"{TAB}/13_kmeans_with_without_outliers.csv")
print(f"Agreement of cluster labels with vs without outliers (ARI): {ari:.3f}")
print("Largest centroid shift per cluster (in SDs):", shift.round(3).tolist())
eff




# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
ccol = [PAL["green"], PAL["teal"], PAL["dark"]]
for i in range(K):
    axes[0].scatter(p2[lab_all == i, 0], p2[lab_all == i, 1], s=3, alpha=0.4, c=ccol[i], label=f"Cluster {'ABC'[i]}")
axes[0].scatter(p2[~mask_in, 0], p2[~mask_in, 1], s=12, facecolors="none", edgecolors=PAL["red"], lw=0.8, label="consensus outlier")
axes[0].set_title(f"k-Means k=3, all hours (silhouette {sil_all:.3f})"); axes[0].legend(markerscale=3, fontsize=8)
for i in range(K):
    axes[1].scatter(p2[mask_in][lab_in == i, 0], p2[mask_in][lab_in == i, 1], s=3, alpha=0.4, c=ccol[i], label=f"Cluster {'ABC'[i]}")
axes[1].set_title(f"k-Means k=3, outliers removed (silhouette {sil_in:.3f})"); axes[1].legend(markerscale=3, fontsize=8)
for a in axes: a.set_xlabel("PC1 (pollution level)")
axes[0].set_ylabel("PC2 (weather)")
savefig("16_kmeans_with_without")


# %% [markdown]
# **Effect of outliers on k-Means: small.** Removing the 216 consensus outliers (2.4% of hours) leaves the silhouette unchanged (0.264), slightly improves Davies-Bouldin (1.291 to 1.280), and moves no centroid by more than 0.14 SD. 90% of the cluster assignments stay the same (ARI 0.904). The main change is that the polluted cluster C *grows* (2,382 to 2,473 hours): without the most extreme hours its centroid moves toward normal levels and it absorbs borderline hours. So the outliers stretch cluster C's centroid outward, but they are too few to change the overall structure.

# %% [markdown]
# ## 10. Clustering comparison: Hierarchical (Ward) and DBSCAN
# Hierarchical clustering needs an n x n distance matrix, so we run it on a stratified random sample of 3,000 hours and compare with k-Means on the same hours.

# %%
samp = np.random.default_rng(SEED).choice(len(Xs), 3000, replace=False)
Lk = linkage(Xs[samp], method="ward")
hc = fcluster(Lk, t=K, criterion="maxclust") - 1
hc = ordered(hc, X[samp])
sil_hc = silhouette_score(Xs[samp], hc); sil_km_s = silhouette_score(Xs[samp], lab_all[samp])
ari_hc_km = adjusted_rand_score(lab_all[samp], hc)
fig, ax = plt.subplots(figsize=(10, 4))
dendrogram(Lk, truncate_mode="lastp", p=30, ax=ax, color_threshold=Lk[-(K - 1), 2], no_labels=True)
ax.set_title("Ward dendrogram (3,000-hour sample, last 30 merges); cutting at 3 clusters"); ax.set_ylabel("Merge distance")
savefig("17_dendrogram")
db_lab = db.labels_
db_core = db_lab != -1
sil_db = silhouette_score(Xs[db_core], db_lab[db_core], sample_size=5000, random_state=SEED) if len(set(db_lab[db_core])) > 1 else np.nan
ctab = pd.DataFrame([
    {"Algorithm": "k-Means (k=3)", "Clusters": K, "Noise points": 0, "Silhouette": round(sil_all, 3), "Needs k?": "Yes", "Handles outliers": "No, outliers pull centroids"},
    {"Algorithm": "Hierarchical Ward (k=3, sample)", "Clusters": K, "Noise points": 0, "Silhouette": round(sil_hc, 3), "Needs k?": "Yes (cut level)", "Handles outliers": "No"},
    {"Algorithm": f"DBSCAN (eps={EPS}, minPts={MINPTS})", "Clusters": R["dbscan_clusters"], "Noise points": int((db_lab == -1).sum()),
     "Silhouette": round(float(sil_db), 3) if not np.isnan(sil_db) else "n/a (1 cluster)", "Needs k?": "No", "Handles outliers": "Yes, labels them noise"}])
ctab.to_csv(f"{TAB}/14_clustering_comparison.csv", index=False)
R["clust_cmp"] = {"sil_hc": float(round(sil_hc, 3)), "sil_km_sample": float(round(sil_km_s, 3)), "ari_hc_km": float(round(ari_hc_km, 3)),
                  "db_clusters": R["dbscan_clusters"], "db_noise": int((db_lab == -1).sum()), "sil_db": None if np.isnan(sil_db) else float(round(sil_db, 3))}
print(f"Ward vs k-Means on the same 3,000 hours: ARI = {ari_hc_km:.3f}")
ctab





# %% [markdown]
# **k-Means vs Hierarchical vs DBSCAN**
# - **k-Means** gives the best silhouette (0.26) and clearly interpretable clusters.
# - **Ward hierarchical** on the same 3,000 hours agrees only moderately with k-Means (ARI 0.50) and has a lower silhouette (0.20). It merges differently in the overlapping middle region.
# - **DBSCAN** finds **one** dense cluster plus 106 noise points. The data is a single continuous cloud with no low-density gaps between groups, so a density-based method has nothing to split. DBSCAN is not useful for finding *groups* here, but it is useful as an *outlier detector*, and that is how we used it in section 7.

# %% [markdown]
# ## 11. Classification: can cheap sensors predict the CO level?
# **Target:** CO level = Low / Medium / High, from tertiles (33rd and 67th percentiles) of the reference CO(GT). Hours without a reference CO value are excluded from this part only.
#
# **Features:** the 8 mining features + Hour + Weekend. CO(GT) itself and the other reference analyzer values are **not** used (that would be leakage).
#
# **Models:** Decision Tree (max depth 6, to stay readable and avoid overfitting) and Gaussian Naive Bayes.
#
# **Two evaluation designs:** (a) a stratified random 70/30 split; (b) a **chronological** split, train on the first 70% of time and test on the last 30%, which is how a deployed sensor would really be used.

# %%
cls = cl.dropna(subset=["CO(GT)"]).copy()
t1, t2 = cls["CO(GT)"].quantile([1 / 3, 2 / 3])
R["co_tertiles"] = [float(t1), float(t2)]
cls["CO_level"] = pd.cut(cls["CO(GT)"], [-np.inf, t1, t2, np.inf], labels=["Low", "Medium", "High"])
CF = FEATS + ["Hour", "Weekend"]
R["cls_rows"] = int(len(cls)); R["cls_dist"] = {k: int(v) for k, v in cls.CO_level.value_counts().items()}
LABELS = ["Low", "Medium", "High"]

def evaluate(model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr); p = model.predict(Xte)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, p, labels=LABELS, average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(yte, p), "Precision (macro)": pr, "Recall (macro)": rc, "F1 (macro)": f1}, p

idx_tr, idx_te = train_test_split(cls.index, test_size=0.3, stratify=cls.CO_level, random_state=SEED)
cut = cls.Datetime.quantile(0.7)
chr_tr, chr_te = cls.index[cls.Datetime <= cut], cls.index[cls.Datetime > cut]
R["chrono_cut"] = str(cut.date())
results, preds = [], {}
for split, (tr, te) in {"Random 70/30": (idx_tr, idx_te), "Chronological 70/30": (chr_tr, chr_te)}.items():
    for name, mdl in {"Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=SEED), "Naive Bayes": GaussianNB()}.items():
        sc = StandardScaler().fit(cls.loc[tr, CF])
        m, p = evaluate(mdl, sc.transform(cls.loc[tr, CF]), cls.loc[tr, "CO_level"], sc.transform(cls.loc[te, CF]), cls.loc[te, "CO_level"])
        results.append({"Split": split, "Model": name, **{k: round(v, 3) for k, v in m.items()}}); preds[(split, name)] = (te, p)
restab = pd.DataFrame(results)
restab.to_csv(f"{TAB}/15_classification_results.csv", index=False)
R["cls_results"] = restab.to_dict(orient="records")
restab


# %% [markdown]
# **Classification results.** On the random split the Decision Tree is best (accuracy 0.850, macro F1 0.848), ahead of Naive Bayes (0.813 / 0.815). Accuracy and macro F1 are almost equal because the three classes are balanced by construction (tertiles). F1 would fall below accuracy only if one class were predicted much worse. The weakest class is **Medium** (F1 0.77): it sits between two neighbours, so errors happen on both sides.
#
# On the **chronological** split, performance drops: Decision Tree 0.736, Naive Bayes 0.764. Now Naive Bayes wins, because its simple Gaussian model overfits less to the early months. The drop is explained by sensor drift (below).

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, name in zip(axes, ["Decision Tree", "Naive Bayes"]):
    te, p = preds[("Random 70/30", name)]
    cm = confusion_matrix(cls.loc[te, "CO_level"], p, labels=LABELS)
    R[f"cm_{name.split()[0]}"] = cm.tolist()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax, cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{name} (random split)")
savefig("18_confusion_matrices")
te, p = preds[("Random 70/30", "Decision Tree")]
print(classification_report(cls.loc[te, "CO_level"], p, labels=LABELS))
rep = classification_report(cls.loc[te, "CO_level"], p, labels=LABELS, output_dict=True)
R["dt_per_class_f1"] = {k: float(round(rep[k]["f1-score"], 3)) for k in LABELS}

# %%
dt_final = DecisionTreeClassifier(max_depth=6, random_state=SEED).fit(cls.loc[idx_tr, CF], cls.loc[idx_tr, "CO_level"])
imp = pd.Series(dt_final.feature_importances_, index=CF).sort_values(ascending=False)
imp.round(3).to_csv(f"{TAB}/16_classifier_feature_importance.csv")
R["cls_importance"] = {k: float(round(v, 3)) for k, v in imp.items()}
small = DecisionTreeClassifier(max_depth=2, random_state=SEED).fit(cls.loc[idx_tr, CF], cls.loc[idx_tr, "CO_level"])
rules_txt = export_text(small, feature_names=CF, decimals=0)
R["tree_rules_depth2"] = rules_txt
R["tree_depth2_acc"] = float(round(accuracy_score(cls.loc[idx_te, "CO_level"], small.predict(cls.loc[idx_te, CF])), 3))
print(rules_txt)
fig, ax = plt.subplots(figsize=(7, 4))
imp.plot.barh(ax=ax, color=PAL["teal"]); ax.invert_yaxis(); ax.set_title("Decision Tree feature importance (CO level)")
savefig("19_classifier_importance")

# %% [markdown]
# ### Why does accuracy drop on the chronological split? Sensor drift
# If a sensor's response to the *same* true pollution level changes over the months, a model trained on early months will misread later months. We hold true CO fixed (1.5 to 2.5 mg/m3) and look at the median sensor responses month by month.

# %%
band_co = cl[(cl["CO(GT)"] >= 1.5) & (cl["CO(GT)"] <= 2.5)]
drift = band_co.groupby(band_co.Datetime.dt.to_period("M"))[["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)"]].median()
drift.index = drift.index.astype(str)
drift.round(0).to_csv(f"{TAB}/21_sensor_drift_fixed_CO.csv")
R["drift_S3_first"], R["drift_S3_last"] = float(drift["PT08.S3(NOx)"].iloc[0]), float(drift["PT08.S3(NOx)"].iloc[-1])
R["drift_S3_min"] = float(drift["PT08.S3(NOx)"].min()); R["drift_S3_min_month"] = str(drift["PT08.S3(NOx)"].idxmin())
R["drift_S1_range"] = [float(drift["PT08.S1(CO)"].min()), float(drift["PT08.S1(CO)"].max())]
R["drift_S3_pct"] = float(round((drift["PT08.S3(NOx)"].min() / drift["PT08.S3(NOx)"].iloc[0] - 1) * 100, 1))
nox_m = cl.groupby(cl.Datetime.dt.to_period("M"))["NOx(GT)"].median()
R["nox_median_mar_aug"] = float(nox_m[:6].median()); R["nox_median_sep_mar"] = float(nox_m[6:13].median())
fig, ax = plt.subplots(figsize=(10, 4))
for c, col in zip(drift.columns, [PAL["teal"], PAL["slate"], PAL["amber"]]):
    ax.plot(drift.index, drift[c], marker="o", color=col, label=c)
ax.set_ylabel("Median sensor response"); ax.tick_params(axis="x", rotation=45)
ax.set_title("Sensor response at the SAME true CO level (1.5-2.5 mg/m3): the NOx sensor drifts down by about a third"); ax.legend(fontsize=8)
savefig("21_sensor_drift")
drift.round(0).T

# %% [markdown]
# ### Effect of outliers on classification
# Same random test set every time (it keeps all hours, including outliers, because a real deployment cannot skip unusual hours). We only change what the model is **trained** on:
# - all training hours,
# - training hours minus consensus outliers,
# - training hours minus *only* the real-pollution-event outliers (to see what the model loses when the genuine extreme hours are thrown away).
# We also report performance on the outlier hours of the test set separately.

# %%
tr_all = idx_tr
tr_noout = [i for i in idx_tr if not cl.loc[i, "Consensus"]]
tr_noevent = [i for i in idx_tr if cl.loc[i, "OutlierType"] != "Real pollution event"]
te_out = [i for i in idx_te if cl.loc[i, "Consensus"]]
rows = []
for tname, tr in {"All training hours": tr_all, "Consensus outliers removed": tr_noout, "Only real pollution events removed": tr_noevent}.items():
    for name, mk in {"Decision Tree": lambda: DecisionTreeClassifier(max_depth=6, random_state=SEED), "Naive Bayes": GaussianNB}.items():
        sc = StandardScaler().fit(cls.loc[tr, CF]); mdl = mk().fit(sc.transform(cls.loc[tr, CF]), cls.loc[tr, "CO_level"])
        p_all = mdl.predict(sc.transform(cls.loc[idx_te, CF])); p_out = mdl.predict(sc.transform(cls.loc[te_out, CF]))
        rows.append({"Training data": tname, "Model": name, "Train hours": len(tr),
                     "Test F1 (all hours)": round(precision_recall_fscore_support(cls.loc[idx_te, "CO_level"], p_all, labels=LABELS, average="macro", zero_division=0)[2], 3),
                     "Test accuracy (all)": round(accuracy_score(cls.loc[idx_te, "CO_level"], p_all), 3),
                     "Accuracy on outlier hours": round(accuracy_score(cls.loc[te_out, "CO_level"], p_out), 3)})
otab = pd.DataFrame(rows)
otab.to_csv(f"{TAB}/17_classification_with_without_outliers.csv", index=False)
R["cls_outlier_effect"] = otab.to_dict(orient="records"); R["test_outlier_hours"] = len(te_out)
R["test_outlier_high_pct"] = float(round((cls.loc[te_out, "CO_level"] == "High").mean() * 100, 1))
otab


# %% [markdown]
# **Effect of outliers on classification.** Removing outliers from training does **not** help. Test F1 stays the same or falls slightly (Decision Tree 0.848 to 0.845), and accuracy on the outlier hours of the test set falls from 1.00 to 0.98 (no outliers in training) or 0.96 (no pollution events in training). 61% of the test outlier hours are High-CO hours, and the model needs to have *seen* extreme hours to label them confidently. **Throwing away legitimate outliers removes useful information.**

# %% [markdown]
# ## 12. Association rule mining (Apriori)
# Apriori needs categorical items, so each hour becomes a "transaction" of discretized items:
# CO level (tertiles), NOx level (tertiles of NOx(GT)), time band, season, weekday/weekend, humidity band (tertiles), temperature band (tertiles), and whether the hour is a consensus outlier.
# Thresholds: minimum support 5%, minimum confidence 60%, lift > 1.2.

# %%
ar = cl.dropna(subset=["CO(GT)", "NOx(GT)"]).copy()
def tert(s, name):
    a, b = s.quantile([1 / 3, 2 / 3]); return pd.cut(s, [-np.inf, a, b, np.inf], labels=[f"{name}=Low", f"{name}=Med", f"{name}=High"]).astype(str)
items = pd.DataFrame({"CO": tert(ar["CO(GT)"], "CO"), "NOx": tert(ar["NOx(GT)"], "NOx"), "Temp": tert(ar["T"], "Temp"), "Hum": tert(ar["RH"], "RH"),
                      "Time": "Time=" + ar.TimeBand, "Season": "Season=" + ar.Season, "Day": np.where(ar.Weekend == 1, "Day=Weekend", "Day=Weekday"),
                      "Outlier": np.where(ar.Consensus, "Outlier=Yes", "Outlier=No")})
onehot = pd.get_dummies(items.stack()).groupby(level=0).max().astype(bool)
fi = apriori(onehot, min_support=0.05, use_colnames=True)
rules = association_rules(fi, metric="confidence", min_threshold=0.6)
rules = rules[rules.lift > 1.2].sort_values(["lift", "confidence"], ascending=False)
rules["antecedents"] = rules.antecedents.apply(lambda s: " & ".join(sorted(s)))
rules["consequents"] = rules.consequents.apply(lambda s: " & ".join(sorted(s)))
rt = rules[["antecedents", "consequents", "support", "confidence", "lift"]].round(3)
rt.to_csv(f"{TAB}/18_association_rules_all.csv", index=False)
R["n_transactions"] = int(len(ar)); R["n_itemsets"] = int(len(fi)); R["n_rules"] = int(len(rt))
focus = rt[rt.consequents.isin(["CO=High", "CO=Low"])].head(8)
focus.to_csv(f"{TAB}/19_association_rules_CO.csv", index=False)
R["rules_CO"] = focus.to_dict(orient="records")
print(f"{len(ar)} transactions, {len(fi)} frequent itemsets, {len(rt)} rules with conf >= 0.6 and lift > 1.2")
focus

# %%
# Outliers are rare (support < 5%), so rules about them need a lower support threshold
fi_o = apriori(onehot, min_support=0.005, use_colnames=True)
ro = association_rules(fi_o, metric="confidence", min_threshold=0.0)
ro = ro[ro.consequents.apply(lambda s: s == frozenset({"Outlier=Yes"}))].sort_values("lift", ascending=False)
ro["antecedents"] = ro.antecedents.apply(lambda s: " & ".join(sorted(s)))
ro_t = ro[["antecedents", "support", "confidence", "lift"]].round(3).head(8)
ro_t.to_csv(f"{TAB}/20_association_rules_outliers.csv", index=False)
R["rules_outlier"] = ro_t.to_dict(orient="records")
R["outlier_base_rate_ar"] = float(round((items.Outlier == "Outlier=Yes").mean(), 4))
ro_t


# %% [markdown]
# **Reading the rules.**
# - *Support* = how often the whole rule occurs. *Confidence* = P(consequent | antecedent). *Lift* = confidence / P(consequent); lift > 1 means the items occur together more than chance.
# - Strongest CO rule: **{Weekday, NOx = High, Evening rush} -> CO = High** (support 6.2%, confidence 0.90, lift 2.80). It is frequent, reliable and interesting, and it is useful: the evening weekday rush is when a pollution alert matters most.
# - The mirror rule **{Weekday, NOx = Low, Night} -> CO = Low** has confidence 0.92 and lift 2.51.
# - **Outlier rules:** the base rate of consensus outliers is only about 2.5%, so confidence values are low. But **{CO = High, NOx = High, Evening rush, Weekday} -> Outlier = Yes** has lift **5.5**: such hours are 5.5 times more likely than average to be outliers. That is another sign that many outliers are real rush-hour pollution peaks.

# %%
fig, ax = plt.subplots(figsize=(8, 5))
scat = ax.scatter(rt.support, rt.confidence, c=rt.lift, cmap="viridis", s=25)
plt.colorbar(scat, label="lift"); ax.set_xlabel("Support"); ax.set_ylabel("Confidence")
ax.set_title(f"All {len(rt)} rules (conf >= 0.6, lift > 1.2)")
savefig("20_association_rules")

# %% [markdown]
# ## 13. Save results
# All numbers quoted in the report come from `results/results.json`.

# %%
cl.drop(columns=["Date", "Time"]).to_csv("data/cleaned/AirQuality_with_outlier_labels.csv", index=False)
def conv(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)
with open("results/results.json", "w") as f: json.dump(R, f, indent=2, default=conv)
print("Saved", len(os.listdir(FIG)), "figures and", len(os.listdir(TAB)), "tables")


# %% [markdown]
# ## 14. Five most interesting findings
# | # | Observation | Evidence | Interpretation |
# |---|---|---|---|
# | 1 | Most apparent outliers are **legitimate rare cases, not errors** | Of 216 consensus outliers: 102 real pollution events, 62 clean-air episodes, 52 unusual combinations, 0 sensor errors. The one spike was confirmed by the reference analyzer | The real errors were the -200 codes, and cleaning removed them. Deleting statistical outliers after that would delete real events |
# | 2 | The five detectors **disagree a lot** | Pairwise Jaccard 0.09 to 0.47. Only 27 hours are flagged by all five. LOF agrees least with the others | Per-attribute rules catch *extreme* values. LOF catches *unusual combinations*. "Outlier" depends on the definition, so a consensus vote is safer than any single method |
# | 3 | Real pollution events follow **traffic rhythm** | 89% of events are in rush hours (peaks at 8 h and 18 to 20 h), 64% in autumn/winter. Rule {Weekday, NOx High, Evening rush} -> CO High has lift 2.8 | Extreme CO is driven by traffic plus cold-season conditions that trap pollution |
# | 4 | The cheap **NOx sensor drifts** | At a fixed true CO of 1.5 to 2.5 mg/m3, the median PT08.S3 response falls from 969 (Mar 2004) to 639 (Mar 2005), -34%. The CO sensor stays within 1,042 to 1,195 | This explains the accuracy drop from 0.85 (random split) to 0.74 (chronological split), and many "unusual combination" outliers. Deployed sensors need recalibration |
# | 5 | **Outliers barely change k-Means, and removing them does not help classification** | Silhouette 0.264 with and without outliers; ARI 0.90. Decision Tree F1 0.848 -> 0.845 when trained without outliers | At 2.4% of the data, the outliers are too few to distort the clusters, and they carry information the classifier needs for High-CO hours |
#
# ## 15. Answers to the four required final research questions
# 1. **Major patterns:** a double daily traffic peak, higher pollution in the cold season, three regimes (cool-clean, warm-clean, traffic-polluted), and sensor drift over the year.
# 2. **Most informative attributes:** for CO level, the PT08.S2 (NMHC) sensor (a depth-2 tree on it alone reaches about 0.80 accuracy). For separating outliers from normal hours, the NOx sensor PT08.S3 and the O3 sensor PT08.S5.
# 3. **Meaningful groups/classes:** clusters A/B/C as described, and the outlier types (event, clean-air episode, unusual combination).
# 4. **Most useful method:** the **consensus of several outlier detectors plus rule-based interpretation** gave the most insight. A single detector would have produced a different and partly arbitrary outlier list. For prediction, the Decision Tree was best on random data and Naive Bayes was most robust over time.
