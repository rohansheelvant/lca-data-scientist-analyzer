"""Analyze FY2025 Q3 LCA disclosures for Data Scientist cohorts with configurable filters."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover
    plt = None  # type: ignore[assignment]
    MATPLOTLIB_IMPORT_ERROR = exc
else:
    MATPLOTLIB_IMPORT_ERROR = None
import pandas as pd
from openpyxl import load_workbook

DATA_FILE = Path(__file__).with_name("LCA_Disclosure_Data_FY2025_Q3.xlsx")
PARQUET_FILE = Path(__file__).with_name("LCA_Disclosure_Data_FY2025_Q3.parquet")
CONFIG_PATH = Path(__file__).with_name("analysis_config.json")

DEFAULT_CONFIG: Dict[str, Any] = {
    "company_label": "Your Company",
    "employer_patterns": None,
    "job_keywords": r"DATA\s*SCIENTIST",
    "senior_job_keywords": r"(?:SENIOR|SR\.?|LEAD)\s*(?:DATA)?\s*SCIENTIST",
    "locations": [
        {"label": "Sample City, ST", "state": "ST", "city_pattern": r"SAMPLE"},
        {"label": "Comparison City, ST2", "state": "ST2", "city_pattern": r"COMPARISON"},
    ],
    "state_labels": {"ST": "Sample State", "ST2": "Comparison State"},
}


def load_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load analysis configuration from disk, falling back to defaults."""
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if not path.exists():
        return config

    with path.open(encoding="utf-8") as handle:
        user_config = json.load(handle)

    for key, value in user_config.items():
        if key == "locations" and isinstance(value, list):
            config["locations"] = value
        elif key == "state_labels" and isinstance(value, dict):
            config["state_labels"] = value
        else:
            config[key] = value
    return config


CONFIG = load_config()
LOCATION_TARGETS = CONFIG.get("locations", [])
STATE_LABELS = CONFIG.get("state_labels", {})
EMPLOYER_PATTERNS = CONFIG.get("employer_patterns")
COMPANY_LABEL = CONFIG.get("company_label", "Your Company")
JOB_KEYWORDS = CONFIG.get("job_keywords", DEFAULT_CONFIG["job_keywords"])
SENIOR_JOB_KEYWORDS = CONFIG.get(
    "senior_job_keywords", DEFAULT_CONFIG["senior_job_keywords"]
)
UNIT_MULTIPLIERS = {
    "Year": 1,
    "Hour": 2080,
    "Week": 52,
    "Bi-Weekly": 26,
    "Month": 12,
}


def _load_excel_with_progress(path: Path) -> pd.DataFrame:
    """Load the Excel file while printing percent progress."""
    print(f"Loading Excel data from {path.resolve()} ...")
    workbook = load_workbook(filename=path, read_only=True, data_only=True)
    worksheet = workbook.active

    total_rows = max(worksheet.max_row - 1, 1)
    rows_iter = worksheet.iter_rows(values_only=True)
    headers = next(rows_iter)
    data = []

    last_percent = -1
    for idx, row in enumerate(rows_iter, start=1):
        data.append(row)
        percent = int(idx / total_rows * 100)
        if percent > last_percent:
            print(f"{percent}% complete")
            last_percent = percent

    df = pd.DataFrame(data, columns=headers)
    print("Finished loading Excel file.")
    return df


def load_data(path: Path = DATA_FILE, parquet_path: Path = PARQUET_FILE) -> pd.DataFrame:
    """
    Load LCA data, preferring a cached Parquet file for faster subsequent reads.

    When the Parquet cache is missing, load from Excel with progress updates and then
    attempt to create the cache for next time.
    """
    if parquet_path.exists():
        print(f"Loading cached Parquet data from {parquet_path.resolve()} ...")
        try:
            return pd.read_parquet(parquet_path)
        except (ImportError, ValueError) as exc:
            print("Unable to read Parquet cache, falling back to Excel.")
            print(f"Details: {exc}")

    df = _load_excel_with_progress(path)

    try:
        print(f"Caching data to {parquet_path.resolve()} ...")
        df_to_cache = _normalize_for_parquet(df)
        df_to_cache.to_parquet(parquet_path, index=False)
    except (ImportError, ValueError) as exc:
        print(
            "Unable to write Parquet cache. Install 'pyarrow' or 'fastparquet' "
            "to enable caching."
        )
        print(f"Details: {exc}")

    return df


def _normalize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure object columns are cast to pandas' string dtype before saving to Parquet.
    """
    object_cols = df.select_dtypes(include="object").columns
    if not object_cols.empty:
        df = df.copy()
        for col in object_cols:
            df[col] = df[col].astype("string")
    return df


def annualize_wages(df: pd.DataFrame) -> pd.Series:
    """Return a Series with annualized wage figures."""
    wage_from = pd.to_numeric(df["WAGE_RATE_OF_PAY_FROM"], errors="coerce")
    wage_to = pd.to_numeric(df["WAGE_RATE_OF_PAY_TO"], errors="coerce")
    midpoint = wage_from.where(wage_to.isna(), (wage_from + wage_to) / 2)
    multipliers = df["WAGE_UNIT_OF_PAY"].map(UNIT_MULTIPLIERS)
    return midpoint * multipliers


def filter_data_scientists(
    df: pd.DataFrame,
    job_pattern: str = JOB_KEYWORDS,
    employer_pattern: Optional[str] = None,
) -> pd.DataFrame:
    """
    Filter the dataset to Data Scientist roles, optionally restricting to an employer regex.
    """
    job_mask = df["JOB_TITLE"].str.contains(job_pattern, case=False, na=False, regex=True)
    subset = df[job_mask].copy()

    if employer_pattern:
        subset = subset[
            subset["EMPLOYER_NAME"].str.contains(
                employer_pattern, case=False, na=False
            )
        ]

    if subset.empty:
        return subset

    subset["annual_salary"] = annualize_wages(subset)
    subset = subset.dropna(subset=["annual_salary"])
    subset["WORKSITE_CITY"] = subset["WORKSITE_CITY"].str.upper()
    subset["WORKSITE_STATE"] = subset["WORKSITE_STATE"].str.upper()
    return subset


def summarize_segment(df: pd.DataFrame, label: str, user_salary: Optional[float]) -> None:
    """Print summary stats and optional percentile information for a cohort."""
    if df.empty:
        print(f"{label}: No filings in the dataset.")
        return

    stats = df["annual_salary"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    print(f"{label} (n={int(stats['count'])}):")
    print(
        "  Mean ${mean:,.0f} | Median ${median:,.0f} | 10th ${p10:,.0f} | "
        "90th ${p90:,.0f}".format(
            mean=stats["mean"], median=stats["50%"], p10=stats["10%"], p90=stats["90%"]
        )
    )
    std_value = 0 if pd.isna(stats["std"]) else stats["std"]
    print(
        "  Min ${min_:,.0f} | Max ${max_:,.0f} | Std Dev ${std:,.0f}".format(
            min_=stats["min"], max_=stats["max"], std=std_value
        )
    )
    if user_salary:
        percentile = (df["annual_salary"] <= user_salary).mean() * 100
        print(f"  Your salary is around the {percentile:.1f}th percentile in this cohort.")


def build_location_cohorts(
    subset: pd.DataFrame, label_prefix: str
) -> List[Tuple[str, pd.DataFrame, str]]:
    """Build cohorts for configured cities, states, and overall population."""
    cohorts: List[Tuple[str, pd.DataFrame, str]] = []

    for target in LOCATION_TARGETS:
        label = f"{label_prefix} – {target['label']}"
        mask = subset["WORKSITE_STATE"].eq(target["state"]) & subset[
            "WORKSITE_CITY"
        ].str.contains(target["city_pattern"], case=False, na=False, regex=True)
        cohorts.append((label, subset[mask], "city"))

    seen_states = {target["state"] for target in LOCATION_TARGETS}
    for state_code in seen_states:
        label = f"{label_prefix} – {STATE_LABELS.get(state_code, state_code)}"
        cohorts.append((label, subset[subset["WORKSITE_STATE"] == state_code], "state"))

    cohorts.append((f"{label_prefix} – All locations", subset, "all"))
    return cohorts


def run_analysis(
    df: pd.DataFrame, user_salary: Optional[float] = None, plots_dir: Optional[Path] = None
) -> None:
    """Produce analytics and optional visualizations for Data Scientist cohorts."""
    job_groups: List[Dict[str, Any]] = []

    if EMPLOYER_PATTERNS:
        job_groups.append(
            {
                "label": f"{COMPANY_LABEL} Data Scientists",
                "job_pattern": JOB_KEYWORDS,
                "employer_pattern": EMPLOYER_PATTERNS,
                "generate_plots": False,
            }
        )

    job_groups.extend(
        [
            {
                "label": "All Employers Data Scientists",
                "job_pattern": JOB_KEYWORDS,
                "employer_pattern": None,
                "generate_plots": True,
            },
            {
                "label": "All Employers Senior Data Scientists",
                "job_pattern": SENIOR_JOB_KEYWORDS,
                "employer_pattern": None,
                "generate_plots": True,
            },
        ]
    )

    any_data = False
    for group in job_groups:
        subset = filter_data_scientists(
            df,
            job_pattern=group["job_pattern"],
            employer_pattern=group["employer_pattern"],
        )

        if subset.empty:
            print(f"No filings for {group['label']} found in the dataset.")
            continue

        any_data = True
        cohorts = build_location_cohorts(subset, group["label"])
        for label, cohort_df, _ in cohorts:
            summarize_segment(cohort_df, label, user_salary)

        if plots_dir and group["generate_plots"]:
            plots_dir.mkdir(parents=True, exist_ok=True)
            create_visualizations(group["label"], cohorts, user_salary, plots_dir)

    if not any_data:
        print("No Data Scientist filings found in the dataset.")


def create_visualizations(
    job_label: str,
    cohorts: List[Tuple[str, pd.DataFrame, str]],
    user_salary: Optional[float],
    plots_dir: Path,
) -> None:
    """Generate comparison plots for the provided cohorts."""
    if plt is None:
        print(
            "Matplotlib is not installed, so graphs were skipped. "
            "Install matplotlib to enable plotting."
        )
        if MATPLOTLIB_IMPORT_ERROR:
            print(f"Details: {MATPLOTLIB_IMPORT_ERROR}")
        return
    city_cohorts = [(label, df) for label, df, scope in cohorts if scope == "city" and not df.empty]
    if not city_cohorts:
        print("Skipping city-specific plots due to missing data.")
    for label, city_df in city_cohorts:
        hist_title = f"Salary Distribution – {label}"
        location_slug = location_slug_from_label(label)
        location_dir = plots_dir / location_slug
        location_dir.mkdir(parents=True, exist_ok=True)
        hist_filename = slugify_label(label) + "_salary_distribution.png"
        create_salary_histogram(
            city_df,
            user_salary,
            location_dir / hist_filename,
            hist_title,
        )
        employer_filename = slugify_label(label) + "_top_employers.png"
        create_top_employer_bar(
            city_df,
            location_dir / employer_filename,
            title=f"Top Employers – {label}",
        )

    boxplot_dir = plots_dir / "all_locations"
    boxplot_dir.mkdir(parents=True, exist_ok=True)
    boxplot_filename = slugify_label(job_label) + "_cohort_salary_boxplot.png"
    create_cohort_boxplot(
        cohorts,
        user_salary,
        boxplot_dir / boxplot_filename,
        title=f"{job_label} – Cohort Comparison",
    )


def create_salary_histogram(
    df: pd.DataFrame, user_salary: Optional[float], out_path: Path, title: str
) -> None:
    """Persist a histogram of salaries with an optional user salary marker."""
    if df.empty:
        print(f"Skipping histogram for {title}; no data available.")
        return

    plt.figure(figsize=(8, 4))
    plt.hist(df["annual_salary"], bins=30, color="#4C72B0", alpha=0.8)
    if user_salary:
        plt.axvline(user_salary, color="#DD8452", linestyle="--", label="Your salary")
        plt.legend()

    plt.xlabel("Annual Salary (USD)")
    plt.ylabel("Count of Filings")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved histogram to {out_path}")


def create_cohort_boxplot(
    cohorts: List[Tuple[str, pd.DataFrame, str]],
    user_salary: Optional[float],
    out_path: Path,
    title: str,
) -> None:
    """Create a boxplot comparing salary distributions across cohorts."""
    data = []
    labels = []
    for label, df, _ in cohorts:
        if df.empty:
            continue
        data.append(df["annual_salary"])
        labels.append(label.split(" – ", 1)[-1])

    if not data:
        print("Skipping boxplot; all cohorts are empty.")
        return

    plt.figure(figsize=(10, 5))
    plt.boxplot(data, tick_labels=labels, showfliers=False)
    if user_salary:
        plt.axhline(user_salary, color="#DD8452", linestyle="--", label="Your salary")
        plt.legend(loc="upper right")

    plt.ylabel("Annual Salary (USD)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved cohort boxplot to {out_path}")


def create_top_employer_bar(
    df: pd.DataFrame, out_path: Path, top_n: int = 10, title: Optional[str] = None
) -> None:
    """Create a bar chart showing top employers by filings in the cohort."""
    if df.empty:
        print("Skipping employer bar chart; no data available.")
        return

    employer_stats = (
        df.groupby("EMPLOYER_NAME")["annual_salary"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
        .head(top_n)
    )

    if employer_stats.empty:
        print("Skipping employer bar chart; aggregation failed.")
        return

    sorted_stats = employer_stats.sort_values("mean")
    plt.figure(figsize=(10, 5))
    positions = list(range(len(sorted_stats)))
    plt.barh(
        positions,
        sorted_stats["mean"],
        color="#55A868",
        alpha=0.85,
        tick_label=sorted_stats.index,
    )
    plt.xlabel("Average Annual Salary (USD)")
    plt.ylabel("Employer")
    chart_title = title or "Top Employers by Average Salary"
    plt.title(chart_title)
    for idx, (employer, row) in enumerate(sorted_stats.iterrows()):
        y_pos = positions[idx]
        mean = row["mean"]
        count = int(row["count"])
        plt.text(
            mean,
            y_pos,
            f"${mean:,.0f} ({count} filings)",
            va="center",
            ha="left",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved employer bar chart to {out_path}")


def slugify_label(text: str) -> str:
    """Return a filesystem-friendly slug derived from the provided label."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text)
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug.lower() or "plot"


def location_slug_from_label(label: str) -> str:
    """Extract a slugified location name from a cohort label."""
    _, _, location = label.partition(" – ")
    location = location or "all_locations"
    return slugify_label(location)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Data Scientist wages from the FY2025 Q3 LCA dataset."
    )
    parser.add_argument(
        "--salary",
        type=float,
        help="Your annual salary in USD for percentile comparison.",
    )
    parser.add_argument(
        "--plots-dir",
        default="plots",
        help="Directory to store generated analytics plots (default: %(default)s).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating analytics plots.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = load_data()
    plots_dir = None if args.no_plots else Path(args.plots_dir)
    run_analysis(df, args.salary, plots_dir)
