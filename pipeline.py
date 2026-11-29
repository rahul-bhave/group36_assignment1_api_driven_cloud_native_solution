"""
AIMLCZG549 - API-driven Cloud Native Solutions - Assignment I
Hotel Booking Cancellation - automated data pipeline (Prefect)

Business problem : predict / understand which hotel bookings get cancelled
Dataset          : "Hotel booking demand" (Kaggle: jessemostipak/hotel-booking-demand)
                   119,390 bookings x 32 columns

Run once   : python pipeline.py --once
Schedule   : python pipeline.py            (serves a deployment, runs every 2 minutes)
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed - plots are written to disk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "hotel_bookings.csv"
OUT_DIR = BASE_DIR / "outputs"
PLOT_DIR = OUT_DIR / "plots"

# Primary source: Kaggle, downloaded directly with kagglehub.
KAGGLE_DATASET = "jessemostipak/hotel-booking-demand"
KAGGLE_FILE = "hotel_bookings.csv"
# Last-resort mirror, used only if Kaggle fails AND data/ has no local copy.
DATA_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "master/data/2020/2020-02-11/hotels.csv"
)

TARGET = "is_canceled"
# Known only AFTER the booking outcome -> would leak the target into the model.
LEAKAGE_COLS = ["reservation_status", "reservation_status_date"]
# Numeric in the file, but really identifiers (travel agent / company id).
ID_COLS = ["agent", "company"]


def _records(df: pd.DataFrame, digits: int = 4) -> list[dict]:
    """DataFrame -> JSON-safe list of dicts for Prefect table artifacts."""
    out = df.copy()
    num = out.select_dtypes(include="number").columns
    out[num] = out[num].astype(float).round(digits)
    return out.astype(object).where(out.notna(), None).to_dict("records")


# --------------------------------------------------------------------------
# 1.2 Data ingestion
# --------------------------------------------------------------------------
def _download_from_kaggle() -> Path:
    """Download the dataset from Kaggle and copy it into data/. Raises on any failure."""
    import shutil

    import kagglehub  # imported here so the pipeline still runs if kagglehub is not installed

    folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    source = folder / KAGGLE_FILE
    if not source.exists():
        raise FileNotFoundError(f"{KAGGLE_FILE} not found in Kaggle download at {folder}")
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, DATA_PATH)
    return source


@task(name="1.2 Ingest data")
def ingest_data() -> pd.DataFrame:
    """Source order: 1) Kaggle (direct)  2) local copy in data/  3) public mirror."""
    log = get_run_logger()
    try:
        source = _download_from_kaggle()
        origin = f"Kaggle ({KAGGLE_DATASET})"
        log.info("Data source: Kaggle - downloaded '%s' (kagglehub cache: %s)", KAGGLE_DATASET, source.parent)
    except Exception as exc:  # no internet, Kaggle down, kagglehub missing, ...
        log.warning("Kaggle download failed (%s: %s)", type(exc).__name__, str(exc)[:150])
        if DATA_PATH.exists():
            origin = "local copy (data/hotel_bookings.csv)"
            log.warning("Data source: falling back to the local copy at data/%s", DATA_PATH.name)
        else:
            origin = "public mirror"
            log.warning("Data source: no local copy either - downloading from mirror %s", DATA_URL)
            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            pd.read_csv(DATA_URL).to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)
    log.info("Ingested %d rows x %d columns from %s", len(df), df.shape[1], origin)
    log.info("Target '%s' - cancellation rate: %.2f%%", TARGET, 100 * df[TARGET].mean())
    return df


# --------------------------------------------------------------------------
# 1.3 Pre-processing
# --------------------------------------------------------------------------
@task(name="1.3a Summary statistics")
def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    log = get_run_logger()
    stats = df.describe().T.reset_index().rename(columns={"index": "feature"})
    log.info("Summary statistics (numeric columns):\n%s", stats.round(2).to_string(index=False))
    create_table_artifact(
        key="summary-statistics",
        table=_records(stats, 2),
        description="Summary statistics of numeric columns (raw data)",
    )
    return stats


@task(name="1.3b Data types")
def display_data_types(df: pd.DataFrame) -> pd.DataFrame:
    log = get_run_logger()
    dtypes = pd.DataFrame(
        {
            "feature": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "unique_values": df.nunique().values,
        }
    )
    n_num = df.select_dtypes(include="number").shape[1]
    log.info("Data types: %d numeric, %d categorical/text columns", n_num, df.shape[1] - n_num)
    log.info("\n%s", dtypes.to_string(index=False))
    create_table_artifact(key="data-types", table=_records(dtypes), description="Column data types")
    return dtypes


@task(name="1.3c Missing value check")
def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    log = get_run_logger()
    miss = df.isna().sum()
    report = pd.DataFrame(
        {
            "feature": miss.index,
            "missing_count": miss.values,
            "missing_pct": (100 * miss / len(df)).round(3).values,
            "dtype": df.dtypes.astype(str).values,
        }
    )
    report = report[report.missing_count > 0].sort_values("missing_count", ascending=False)
    if report.empty:
        log.info("No missing values found")
    else:
        log.warning("%d columns have missing values:\n%s", len(report), report.to_string(index=False))
    create_table_artifact(
        key="missing-values", table=_records(report, 3), description="Columns with missing values (before imputation)"
    )
    return report


@task(name="1.3d Impute missing values")
def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    log = get_run_logger()
    df = df.copy()
    # Identifier columns: missing means "no agent / no company" -> 0, not a median.
    for col in ID_COLS:
        n = int(df[col].isna().sum())
        df[col] = df[col].fillna(0).astype(int)
        log.info("Imputed %-10s: %6d missing -> 0 (meaning 'none')", col, n)
    # Remaining numeric columns: median (robust to the heavy right skew).
    for col in df.select_dtypes(include="number").columns:
        n = int(df[col].isna().sum())
        if n:
            med = df[col].median()
            df[col] = df[col].fillna(med)
            log.info("Imputed %-10s: %6d missing -> median (%s)", col, n, med)
    # Categorical columns: most frequent value.
    for col in df.select_dtypes(exclude="number").columns:
        n = int(df[col].isna().sum())
        if n:
            mode = df[col].mode()[0]
            df[col] = df[col].fillna(mode)
            log.info("Imputed %-10s: %6d missing -> mode ('%s')", col, n, mode)
    remaining = int(df.isna().sum().sum())
    log.info("Missing values remaining after imputation: %d", remaining)
    assert remaining == 0, "imputation left missing values behind"
    return df


@task(name="1.3e Normalize numeric features")
def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
    log = get_run_logger()
    df = df.copy()
    cols = [c for c in df.select_dtypes(include="number").columns if c not in [TARGET, *ID_COLS]]
    before = df[cols].agg(["min", "max"]).T
    df[cols] = MinMaxScaler().fit_transform(df[cols])
    log.info("Min-Max normalised %d numeric columns to [0, 1]", len(cols))
    log.info("Ranges before scaling:\n%s", before.to_string())
    log.info("After scaling: min=%.1f, max=%.1f", df[cols].min().min(), df[cols].max().max())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "hotel_bookings_normalized.csv", index=False)
    log.info("Saved normalised dataset to outputs/hotel_bookings_normalized.csv")
    return df


# --------------------------------------------------------------------------
# 1.4 Exploratory data analysis
# --------------------------------------------------------------------------
def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Association between two categorical variables (0 = none, 1 = perfect)."""
    table = pd.crosstab(x, y).to_numpy()
    n = table.sum()
    expected = np.outer(table.sum(1), table.sum(0)) / n
    chi2 = ((table - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


@task(name="1.4a Correlation analysis")
def correlation_analysis(df: pd.DataFrame) -> dict:
    log = get_run_logger()
    num = df.select_dtypes(include="number").drop(columns=ID_COLS)
    corr = num.corr(method="pearson")

    # numeric feature <-> target
    target_corr = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    log.info("Pearson correlation of numeric features with '%s':\n%s", TARGET, target_corr.round(4).to_string())

    # strongest numeric <-> numeric pairs
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    pairs = upper.sort_values(key=abs, ascending=False).head(10)
    log.info("Top 10 correlated numeric feature pairs:\n%s", pairs.round(4).to_string())

    # categorical feature <-> target (Cramer's V)
    cat_cols = [c for c in df.select_dtypes(exclude="number").columns if c not in LEAKAGE_COLS]
    cramers = pd.Series({c: _cramers_v(df[c], df[TARGET]) for c in cat_cols}).sort_values(ascending=False)
    log.info("Cramer's V of categorical features with '%s':\n%s", TARGET, cramers.round(4).to_string())

    create_table_artifact(
        key="correlation-with-target",
        table=_records(target_corr.rename("pearson_r").rename_axis("feature").reset_index()),
        description="Pearson correlation of numeric features with is_canceled",
    )
    create_table_artifact(
        key="categorical-association",
        table=_records(cramers.rename("cramers_v").rename_axis("feature").reset_index()),
        description="Cramer's V between categorical features and is_canceled",
    )
    return {"matrix": corr, "target_corr": target_corr, "pairs": pairs, "cramers_v": cramers}


@task(name="1.4b Binning")
def binning(df: pd.DataFrame) -> dict:
    log = get_run_logger()
    df = df.copy()
    # Fixed-width (domain) bins for lead time
    df["lead_time_bin"] = pd.cut(
        df["lead_time"],
        bins=[-1, 7, 30, 90, 180, 365, np.inf],
        labels=["0-7d", "8-30d", "31-90d", "91-180d", "181-365d", ">365d"],
    )
    # Equal-frequency (quantile) bins for average daily rate
    df["adr_bin"] = pd.qcut(df["adr"], q=4, labels=["Low", "Medium", "High", "Premium"])
    # Derived feature + bins
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["stay_length_bin"] = pd.cut(
        df["total_nights"], bins=[-1, 1, 3, 7, np.inf], labels=["0-1 night", "2-3 nights", "4-7 nights", ">7 nights"]
    )
    tables = {}
    for col in ["lead_time_bin", "adr_bin", "stay_length_bin"]:
        t = (
            df.groupby(col, observed=True)[TARGET]
            .agg(bookings="count", cancellation_rate="mean")
            .reset_index()
            .rename(columns={col: "bin"})
        )
        t["bin"] = t["bin"].astype(str)
        tables[col] = t
        log.info("Binning '%s' - bookings and cancellation rate per bin:\n%s", col, t.round(4).to_string(index=False))
    create_table_artifact(
        key="binning-lead-time",
        table=_records(tables["lead_time_bin"]),
        description="Cancellation rate by lead-time bin",
    )
    return {"df": df, "tables": tables}


@task(name="1.4c Encoding")
def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    log = get_run_logger()
    df = df.drop(columns=LEAKAGE_COLS).copy()
    log.info("Dropped leakage columns before modelling: %s", LEAKAGE_COLS)
    # Ordinal: months have a natural order
    months = ["January", "February", "March", "April", "May", "June", "July",
              "August", "September", "October", "November", "December"]
    df["arrival_date_month"] = df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(months)})
    log.info("Ordinal-encoded arrival_date_month (January=1 ... December=12)")
    cat_cols = list(df.select_dtypes(exclude="number").columns)
    high_card = [c for c in cat_cols if df[c].nunique() > 10]
    low_card = [c for c in cat_cols if c not in high_card]
    # Label encoding for high-cardinality columns (one-hot would add ~200 columns)
    for c in high_card:
        df[c] = LabelEncoder().fit_transform(df[c])
        log.info("Label-encoded  %-22s (%d categories)", c, df[c].nunique())
    # One-hot encoding for low-cardinality columns
    before = df.shape[1]
    df = pd.get_dummies(df, columns=low_card, dtype=int)
    log.info("One-hot encoded %s -> %d new columns", low_card, df.shape[1] - before + len(low_card))
    log.info("Encoded dataset shape: %d rows x %d columns (all numeric)", *df.shape)
    return df


@task(name="1.4d Feature importance")
def feature_importance(encoded: pd.DataFrame) -> pd.DataFrame:
    log = get_run_logger()
    # A 30k random sample keeps every 2-minute run fast.
    sample = encoded.sample(n=min(30_000, len(encoded)), random_state=42)
    X, y = sample.drop(columns=[TARGET]), sample[TARGET]
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, oob_score=True)
    model.fit(X, y)
    imp = (
        pd.DataFrame({"feature": X.columns, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    log.info("Random Forest fitted on %d rows, %d features - OOB accuracy: %.4f", len(X), X.shape[1], model.oob_score_)
    log.info("Top 15 features by importance:\n%s", imp.head(15).round(4).to_string(index=False))
    create_table_artifact(
        key="feature-importance",
        table=_records(imp.head(15)),
        description=f"Top 15 Random Forest feature importances (OOB accuracy {model.oob_score_:.4f})",
    )
    imp.attrs["oob_accuracy"] = float(model.oob_score_)
    return imp


@task(name="1.4e Visualisations")
def visualize(df: pd.DataFrame, corr: pd.DataFrame, binned: dict, importance: pd.DataFrame) -> list[str]:
    log = get_run_logger()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved = []

    def save(fig, name):
        path = PLOT_DIR / name
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        saved.append(name)
        log.info("Saved plot: outputs/plots/%s", name)

    # ---- Univariate ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df["lead_time"], bins=50, ax=ax[0], color="#3b6ea5")
    ax[0].set_title("Lead time (days) - distribution")
    sns.histplot(df.loc[df["adr"].between(0, 400), "adr"], bins=50, ax=ax[1], color="#3b6ea5")
    ax[1].set_title("Average daily rate (0-400) - distribution")
    save(fig, "01_univariate_histograms.png")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    df[TARGET].map({0: "Not cancelled", 1: "Cancelled"}).value_counts().plot.bar(ax=ax[0], color=["#3b6ea5", "#c8553d"], rot=0)
    ax[0].set_title("Target: booking outcome")
    df["hotel"].value_counts().plot.bar(ax=ax[1], color="#3b6ea5", rot=0)
    ax[1].set_title("Bookings by hotel type")
    df["market_segment"].value_counts().plot.barh(ax=ax[2], color="#3b6ea5")
    ax[2].set_title("Bookings by market segment")
    for a in ax:
        a.set_xlabel("")
    save(fig, "02_univariate_counts.png")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    sns.boxplot(data=df[["lead_time", "days_in_waiting_list"]], orient="h", ax=ax, color="#8fb3d9")
    ax.set_title("Outlier check - lead time and waiting-list days")
    save(fig, "03_univariate_boxplots.png")

    # ---- Bivariate ----
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Pearson correlation matrix (numeric features)")
    save(fig, "04_bivariate_correlation_heatmap.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.boxplot(data=df, x=TARGET, y="lead_time", ax=ax[0], color="#8fb3d9")
    ax[0].set_title("Lead time vs cancellation")
    rate = df.groupby("deposit_type")[TARGET].mean().sort_values()
    rate.plot.bar(ax=ax[1], color="#c8553d", rot=0)
    ax[1].set_title("Cancellation rate by deposit type")
    ax[1].set_ylabel("cancellation rate")
    save(fig, "05_bivariate_leadtime_deposit.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    binned["tables"]["lead_time_bin"].plot.bar(x="bin", y="cancellation_rate", ax=ax[0], color="#c8553d", rot=0, legend=False)
    ax[0].set_title("Cancellation rate by lead-time bin")
    df.groupby("market_segment")[TARGET].mean().sort_values().plot.barh(ax=ax[1], color="#c8553d")
    ax[1].set_title("Cancellation rate by market segment")
    save(fig, "06_bivariate_bins_segments.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    s = df[df["adr"].between(0, 400)].sample(5000, random_state=1)
    sns.scatterplot(data=s, x="lead_time", y="adr", hue=TARGET, alpha=0.5, s=14, ax=ax, palette=["#3b6ea5", "#c8553d"])
    ax.set_title("Lead time vs ADR, coloured by cancellation (5,000-row sample)")
    save(fig, "07_bivariate_scatter.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    top = importance.head(15).iloc[::-1]
    ax.barh(top["feature"], top["importance"], color="#3b6ea5")
    ax.set_title("Top 15 features - Random Forest importance")
    save(fig, "08_feature_importance.png")

    log.info("Generated %d plots (3 univariate, 4 bivariate, 1 feature importance)", len(saved))
    return saved


# --------------------------------------------------------------------------
# Run report shown on the Prefect dashboard (Artifacts tab)
# --------------------------------------------------------------------------
@task(name="Publish run report")
def publish_report(raw, missing, corr, binned, importance, plots, seconds) -> None:
    lt = binned["tables"]["lead_time_bin"]
    md = f"""# Hotel Booking Cancellation - pipeline run report

| Metric | Value |
|---|---|
| Rows ingested | {len(raw):,} |
| Columns | {raw.shape[1]} |
| Cancellation rate | {100 * raw[TARGET].mean():.2f}% |
| Columns with missing values | {len(missing)} |
| Missing cells imputed | {int(missing.missing_count.sum()):,} |
| Random Forest OOB accuracy | {importance.attrs['oob_accuracy']:.4f} |
| Plots generated | {len(plots)} |
| Pipeline duration | {seconds:.1f} s |

## Strongest numeric correlations with `is_canceled`
{corr['target_corr'].head(5).round(4).rename('pearson_r').to_frame().to_markdown()}

## Strongest categorical associations (Cramer's V)
{corr['cramers_v'].head(5).round(4).rename('cramers_v').to_frame().to_markdown()}

## Cancellation rate by lead-time bin
{lt.round(4).to_markdown(index=False)}

## Top 10 features (Random Forest)
{importance.head(10).round(4).to_markdown(index=False)}
"""
    create_markdown_artifact(key="pipeline-run-report", markdown=md, description="Summary of the latest pipeline run")
    get_run_logger().info("Published run report artifact 'pipeline-run-report'")


# --------------------------------------------------------------------------
# 1.5 DataOps - the flow that automates 1.3 and 1.4
# --------------------------------------------------------------------------
@flow(name="hotel-booking-data-pipeline", log_prints=True)
def hotel_booking_pipeline():
    log = get_run_logger()
    start = time.perf_counter()
    log.info("===== Pipeline started =====")

    raw = ingest_data()

    log.info("----- Stage 1.3: Pre-processing -----")
    summary_statistics(raw)
    display_data_types(raw)
    missing = check_missing_values(raw)
    clean = impute_missing(raw)
    normalize_data(clean)

    log.info("----- Stage 1.4: Exploratory data analysis -----")
    corr = correlation_analysis(clean)
    binned = binning(clean)
    encoded = encode_features(clean)
    importance = feature_importance(encoded)
    plots = visualize(clean, corr["matrix"], binned, importance)

    seconds = time.perf_counter() - start
    publish_report(raw, missing, corr, binned, importance, plots, seconds)
    log.info("===== Pipeline finished in %.1f s =====", seconds)


if __name__ == "__main__":
    if "--once" in sys.argv:
        hotel_booking_pipeline()
    else:
        # Registers a deployment and runs the flow every 2 minutes (120 s).
        hotel_booking_pipeline.serve(
            name="hotel-eda-every-2-min",
            interval=120,
            tags=["assignment-1", "dataops"],
            description="Pre-processing + EDA on the hotel booking dataset, every 2 minutes",
        )
