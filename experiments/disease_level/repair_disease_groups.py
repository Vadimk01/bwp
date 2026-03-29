from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GROUP_DATA_DIR = PROJECT_ROOT / "data" / "group_datasets"
REPAIRED_DATA_DIR = PROJECT_ROOT / "data" / "group_datasets_repaired"
REPORT_DIR = PROJECT_ROOT / "results" / "tables" / "disease_level_repair"

TARGET_COL = "diseases"
MIN_SAMPLES_PER_DISEASE = 5
RANDOM_STATE = 42


def repair_min_class_count(
    df_group: pd.DataFrame,
    target_col: str = "diseases",
    min_count: int = 5,
    random_state: int = 42,
):
    rng = np.random.default_rng(random_state)

    df_group = df_group.copy()

    if target_col not in df_group.columns:
        raise ValueError(f"Column '{target_col}' not found in dataframe")

    if "is_repaired_duplicate" not in df_group.columns:
        df_group["is_repaired_duplicate"] = 0

    before_counts = df_group[target_col].value_counts().sort_index()

    parts = [df_group]
    repair_rows = []

    for disease_name, count in before_counts.items():
        if count >= min_count:
            repair_rows.append(
                {
                    "disease": disease_name,
                    "count_before": int(count),
                    "count_after": int(count),
                    "duplicates_added": 0,
                    "repaired": False,
                }
            )
            continue

        needed = int(min_count - count)
        class_rows = df_group[df_group[target_col] == disease_name].copy()

        sampled_idx = rng.choice(class_rows.index.to_numpy(), size=needed, replace=True)
        duplicated_rows = class_rows.loc[sampled_idx].copy()
        duplicated_rows["is_repaired_duplicate"] = 1

        parts.append(duplicated_rows)

        repair_rows.append(
            {
                "disease": disease_name,
                "count_before": int(count),
                "count_after": int(count + needed),
                "duplicates_added": int(needed),
                "repaired": True,
            }
        )

    repaired_df = pd.concat(parts, axis=0, ignore_index=True)
    repaired_df["is_repaired_duplicate"] = (
        repaired_df["is_repaired_duplicate"].fillna(0).astype(int)
    )

    after_counts = repaired_df[target_col].value_counts().sort_index()

    repair_log_df = (
        pd.DataFrame(repair_rows)
        .sort_values(
            by=["repaired", "count_before", "disease"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )

    return repaired_df, before_counts, after_counts, repair_log_df


def main():
    if not GROUP_DATA_DIR.exists():
        raise FileNotFoundError(f"Source directory not found: {GROUP_DATA_DIR}")

    REPAIRED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    group_files = sorted(GROUP_DATA_DIR.glob("*.csv"))
    if not group_files:
        raise FileNotFoundError(f"No CSV files found in: {GROUP_DATA_DIR}")

    print(f"Found {len(group_files)} group datasets")
    print(f"Source dir:   {GROUP_DATA_DIR}")
    print(f"Output dir:   {REPAIRED_DATA_DIR}")
    print(f"Reports dir:  {REPORT_DIR}")
    print(f"Minimum count per disease after repair: {MIN_SAMPLES_PER_DISEASE}")
    print("-" * 80)

    global_summary_rows = []
    repair_logs_by_group = {}

    for csv_path in group_files:
        group_name = csv_path.stem
        print(f"Processing: {csv_path.name}")

        df_group = pd.read_csv(csv_path)

        repaired_df, before_counts, after_counts, repair_log_df = repair_min_class_count(
            df_group=df_group,
            target_col=TARGET_COL,
            min_count=MIN_SAMPLES_PER_DISEASE,
            random_state=RANDOM_STATE,
        )

        repair_logs_by_group[group_name] = repair_log_df

        output_path = REPAIRED_DATA_DIR / csv_path.name
        repaired_df.to_csv(output_path, index=False)

        rows_added = int(len(repaired_df) - len(df_group))
        diseases_repaired = int((repair_log_df["repaired"] == True).sum())

        global_summary_rows.append(
            {
                "group_name": group_name,
                "records_before": int(len(df_group)),
                "records_after": int(len(repaired_df)),
                "rows_added": rows_added,
                "unique_diseases": int(df_group[TARGET_COL].nunique()),
                "min_count_before": int(before_counts.min()),
                "min_count_after": int(after_counts.min()),
                "diseases_repaired": diseases_repaired,
                "total_duplicates_added": int(repair_log_df["duplicates_added"].sum()),
            }
        )

        print(
            f"  records: {len(df_group)} -> {len(repaired_df)} | "
            f"rows_added: {rows_added} | "
            f"min_count: {int(before_counts.min())} -> {int(after_counts.min())} | "
            f"diseases_repaired: {diseases_repaired}"
        )

    global_repair_summary_df = (
        pd.DataFrame(global_summary_rows)
        .sort_values(by=["rows_added", "group_name"], ascending=[False, True])
        .reset_index(drop=True)
    )

    global_csv = REPORT_DIR / "repair_global_summary.csv"
    global_xlsx = REPORT_DIR / "repair_global_report.xlsx"

    global_repair_summary_df.to_csv(global_csv, index=False)

    with pd.ExcelWriter(global_xlsx, engine="openpyxl") as writer:
        global_repair_summary_df.to_excel(writer, sheet_name="global_summary", index=False)

        for group_name, log_df in repair_logs_by_group.items():
            safe_sheet_name = str(group_name)[:31]
            log_df.to_excel(writer, sheet_name=safe_sheet_name, index=False)

    for group_name, log_df in repair_logs_by_group.items():
        log_df.to_csv(REPORT_DIR / f"{group_name}_repair_log.csv", index=False)

    print("-" * 80)
    print("Repair completed successfully.")
    print(f"Global summary saved to: {global_csv}")
    print(f"Excel report saved to:   {global_xlsx}")
    print(f"Repaired datasets saved to: {REPAIRED_DATA_DIR}")
    print()
    print("Top groups by added rows:")
    print(global_repair_summary_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()