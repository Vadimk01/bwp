from pathlib import Path
import pandas as pd
import numpy as np

# === 1. Шляхи ===
PROJECT_ROOT = Path.cwd()

DATA_PATH = PROJECT_ROOT / "data" / "Disease_and_symptoms_with_groups.csv"
OUTPUT_PATH = PROJECT_ROOT / "translation_source_tables.xlsx"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Файл не знайдено: {DATA_PATH}\n"
        "Запусти скрипт з кореня проєкту bwp або зміни DATA_PATH вручну."
    )

# === 2. Завантаження датасету ===
df = pd.read_csv(DATA_PATH)

required_cols = ["diseases", "disease_group"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"У датасеті немає обов'язкової колонки: {col}")

# Усі симптоми — це всі колонки, крім службових
service_cols = ["diseases", "disease_group"]
symptom_cols = [col for col in df.columns if col not in service_cols]

# Переконуємося, що симптоми числові 0/1
for col in symptom_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

# === 3. Список груп ===
groups_df = (
    df.groupby("disease_group")
    .agg(
        records_count=("diseases", "size"),
        unique_diseases_count=("diseases", "nunique")
    )
    .reset_index()
    .sort_values(["records_count", "unique_diseases_count"], ascending=False)
)

# === 4. Список хвороб з групами ===
diseases_df = (
    df.groupby(["diseases", "disease_group"])
    .size()
    .reset_index(name="records_count")
    .sort_values(["disease_group", "diseases"])
)

# === 5. Список симптомів ===
symptoms_df = pd.DataFrame({
    "symptom": symptom_cols,
    "total_active_count": [int(df[col].sum()) for col in symptom_cols],
    "active_share": [float(df[col].mean()) for col in symptom_cols],
}).sort_values("total_active_count", ascending=False)

# === 6. Для кожної хвороби: список активних симптомів ===
rows = []

for disease, part in df.groupby("diseases"):
    group = part["disease_group"].iloc[0]

    symptom_counts = part[symptom_cols].sum(axis=0)
    active_symptoms = symptom_counts[symptom_counts > 0].sort_values(ascending=False)

    rows.append({
        "disease": disease,
        "disease_group": group,
        "records_count": len(part),
        "active_symptoms_count": len(active_symptoms),
        "active_symptoms": "; ".join(active_symptoms.index.tolist())
    })

disease_symptoms_summary_df = (
    pd.DataFrame(rows)
    .sort_values(["disease_group", "disease"])
)

# === 7. Детальна таблиця: хвороба — симптом — частота ===
long_rows = []

for disease, part in df.groupby("diseases"):
    group = part["disease_group"].iloc[0]
    n_records = len(part)

    symptom_counts = part[symptom_cols].sum(axis=0)
    symptom_counts = symptom_counts[symptom_counts > 0].sort_values(ascending=False)

    for symptom, count in symptom_counts.items():
        long_rows.append({
            "disease": disease,
            "disease_group": group,
            "symptom": symptom,
            "symptom_active_count": int(count),
            "records_count": int(n_records),
            "symptom_active_share": float(count / n_records)
        })

disease_symptom_long_df = pd.DataFrame(long_rows)

# === 8. Збереження в Excel ===
with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
    groups_df.to_excel(writer, sheet_name="groups", index=False)
    diseases_df.to_excel(writer, sheet_name="diseases_groups", index=False)
    symptoms_df.to_excel(writer, sheet_name="symptoms", index=False)
    disease_symptoms_summary_df.to_excel(writer, sheet_name="disease_symptoms_summary", index=False)
    disease_symptom_long_df.to_excel(writer, sheet_name="disease_symptom_long", index=False)

print(f"Готово. Файл збережено тут:")
print(OUTPUT_PATH)
print()
print("Надішли мені цей файл, і я зроблю новий EDA-блокнот українською.")