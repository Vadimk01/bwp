# api/inference.py
import json
import re
from pathlib import Path
from typing import Dict, List, Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn



# Paths

BASE_DIR = Path(__file__).resolve().parent.parent

SYMPTOMS_PATH = BASE_DIR / "symptoms.json"

TRAINED_MODELS_DIR = BASE_DIR / "trained_models"
GROUP_LIGHTGBM_DIR = TRAINED_MODELS_DIR / "group_level" / "lightgbm"
DISEASE_MODELS_ROOT = TRAINED_MODELS_DIR / "disease_level"

# ONLY final group-level LightGBM artifacts
GROUP_MODEL_PATH = GROUP_LIGHTGBM_DIR / "lightgbm_model.pkl"
GROUP_ENCODER_PATH = GROUP_LIGHTGBM_DIR / "lightgbm_label_encoder.pkl"
GROUP_FEATURES_PATH = GROUP_LIGHTGBM_DIR / "lightgbm_features.json"



# Final best-per-group choice

DISEASE_MODEL_CONFIG: Dict[str, Dict[str, Any]] = {
    "congenital_malformations_deformations_and_chromosomal_abnormalities": {
        "model_type": "random_forest",
        "group_dir": "Congenital_malformations,_deformations_and_chromosomal_abnormalities",
    },
    "diseases_of_the_blood_and_blood_forming_organs": {
        "model_type": "random_forest",
        "group_dir": "Diseases_of_the_blood_and_blood-forming_organs",
    },
    "diseases_of_the_circulatory_system": {
        "model_type": "random_forest",
        "group_dir": "Diseases_of_the_circulatory_system",
    },
    "diseases_of_the_digestive_system": {
        "model_type": "mlp",
        "group_dir": "Diseases_of_the_digestive_system",
    },
    "diseases_of_the_ear_and_mastoid_process": {
        "model_type": "xgboost",
        "group_dir": "Diseases_of_the_ear_and_mastoid_process",
    },
    "diseases_of_the_eye_and_adnexa": {
        "model_type": "mlp",
        "group_dir": "Diseases_of_the_eye_and_adnexa",
    },
    "diseases_of_the_genitourinary_system": {
        "model_type": "mlp",
        "group_dir": "Diseases_of_the_genitourinary_system",
    },
    "diseases_of_the_musculoskeletal_system_and_connective_tissue": {
        "model_type": "random_forest",
        "group_dir": "Diseases_of_the_musculoskeletal_system_and_connective_tissue",
    },
    "diseases_of_the_nervous_system": {
        "model_type": "random_forest",
        "group_dir": "Diseases_of_the_nervous_system",
    },
    "diseases_of_the_respiratory_system": {
        "model_type": "random_forest",
        "group_dir": "Diseases_of_the_respiratory_system",
    },
    "diseases_of_the_skin_and_subcutaneous_tissue": {
        "model_type": "mlp",
        "group_dir": "Diseases_of_the_skin_and_subcutaneous_tissue",
    },
    "endocrine_nutritional_and_metabolic_diseases": {
        "model_type": "random_forest",
        "group_dir": "Endocrine,_nutritional_and_metabolic_diseases",
    },
    "infectious_and_parasitic_diseases": {
        "model_type": "random_forest",
        "group_dir": "Infectious_and_parasitic_diseases",
    },
    "injury_poisoning_and_certain_other_consequences_of_external_causes": {
        "model_type": "random_forest",
        "group_dir": "Injury,_poisoning_and_certain_other_consequences_of_external_causes",
    },
    "mental_and_behavioral_disorders": {
        "model_type": "mlp",
        "group_dir": "Mental_and_behavioral_disorders",
    },
    "neoplasms_cancers_tumors": {
        "model_type": "mlp",
        "group_dir": "Neoplasms_(cancers,_tumors)",
    },
    "pregnancy_childbirth_and_the_puerperium": {
        "model_type": "mlp",
        "group_dir": "Pregnancy,_childbirth_and_the_puerperium",
    },
}



# Helpers
def normalize_group_name(label: str) -> str:
    label = label.lower()
    label = label.replace("(", "").replace(")", "")
    label = re.sub(r"[^a-z0-9]+", "_", label)
    label = re.sub(r"_+", "_", label)
    return label.strip("_")


def _require_file(path: Path, description: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def _load_json_list(path: Path) -> List[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}, got {type(data)}")
    return data


def _build_input_dataframe(binary_vector: List[int], base_symptoms: List[str]) -> pd.DataFrame:
    if len(binary_vector) != len(base_symptoms):
        raise ValueError(
            f"binary_vector length mismatch: got {len(binary_vector)}, expected {len(base_symptoms)}"
        )
    return pd.DataFrame([binary_vector], columns=base_symptoms)



# MLP architecture

class MLPNet(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.model(x)


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _predict_proba_mlp(model: MLPNet, X_scaled: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        logits = model(X_tensor).cpu().numpy()
    return _softmax_numpy(logits)



# Load base symptoms

_require_file(SYMPTOMS_PATH, "Symptoms list")
BASE_SYMPTOMS: List[str] = _load_json_list(SYMPTOMS_PATH)



# Load final group-level model

_require_file(GROUP_MODEL_PATH, "Final group-level LightGBM model")
_require_file(GROUP_ENCODER_PATH, "Final group-level LightGBM label encoder")
_require_file(GROUP_FEATURES_PATH, "Final group-level LightGBM features list")

group_model = joblib.load(GROUP_MODEL_PATH)
group_encoder = joblib.load(GROUP_ENCODER_PATH)
GROUP_FEATURES: List[str] = _load_json_list(GROUP_FEATURES_PATH)

print("Loaded final group-level model:", GROUP_MODEL_PATH)
print("Loaded final group-level encoder:", GROUP_ENCODER_PATH)
print("Loaded final group-level features:", GROUP_FEATURES_PATH)
print("Group model type:", type(group_model))



# Load final disease-level models

FINAL_DISEASE_MODELS: Dict[str, Dict[str, Any]] = {}

for group_key, cfg in DISEASE_MODEL_CONFIG.items():
    model_type = cfg["model_type"]
    group_dir = cfg["group_dir"]

    model_dir = DISEASE_MODELS_ROOT / model_type / group_dir
    _require_file(model_dir, f"Disease model directory for {group_key}")

    if model_type == "random_forest":
        model_path = _require_file(model_dir / "random_forest_model.pkl", f"RF model for {group_key}")
        encoder_path = _require_file(model_dir / "random_forest_label_encoder.pkl", f"RF encoder for {group_key}")
        features_path = _require_file(model_dir / "random_forest_features.json", f"RF features for {group_key}")

        FINAL_DISEASE_MODELS[group_key] = {
            "model_type": "random_forest",
            "model": joblib.load(model_path),
            "label_encoder": joblib.load(encoder_path),
            "features": _load_json_list(features_path),
        }

    elif model_type == "xgboost":
        model_path = _require_file(model_dir / "xgboost_model.pkl", f"XGBoost model for {group_key}")
        encoder_path = _require_file(model_dir / "xgboost_label_encoder.pkl", f"XGBoost encoder for {group_key}")
        features_path = _require_file(model_dir / "xgboost_features.json", f"XGBoost features for {group_key}")

        FINAL_DISEASE_MODELS[group_key] = {
            "model_type": "xgboost",
            "model": joblib.load(model_path),
            "label_encoder": joblib.load(encoder_path),
            "features": _load_json_list(features_path),
        }

    elif model_type == "mlp":
        model_path = _require_file(model_dir / "mlp_model.pt", f"MLP model for {group_key}")
        encoder_path = _require_file(model_dir / "mlp_label_encoder.pkl", f"MLP encoder for {group_key}")
        features_path = _require_file(model_dir / "mlp_features.json", f"MLP features for {group_key}")
        scaler_path = _require_file(model_dir / "mlp_scaler.pkl", f"MLP scaler for {group_key}")

        features = _load_json_list(features_path)
        label_encoder = joblib.load(encoder_path)
        scaler = joblib.load(scaler_path)

        mlp_model = MLPNet(
            input_dim=len(features),
            num_classes=len(label_encoder.classes_),
        )
        state_dict = torch.load(model_path, map_location="cpu")
        mlp_model.load_state_dict(state_dict)
        mlp_model.eval()

        FINAL_DISEASE_MODELS[group_key] = {
            "model_type": "mlp",
            "model": mlp_model,
            "label_encoder": label_encoder,
            "features": features,
            "scaler": scaler,
        }

    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

print("Loaded final disease-level models:", list(FINAL_DISEASE_MODELS.keys()))


def _predict_diseases_for_group(X_full: pd.DataFrame, group_label: str) -> Dict[str, Any]:
    group_key = normalize_group_name(group_label)

    if group_key not in FINAL_DISEASE_MODELS:
        raise ValueError(
            f"No final disease-level model configured for group '{group_label}' (key='{group_key}')."
        )

    entry = FINAL_DISEASE_MODELS[group_key]
    disease_model = entry["model"]
    disease_encoder = entry["label_encoder"]
    disease_features = entry["features"]
    model_type = entry["model_type"]

    X_disease = X_full.reindex(columns=disease_features, fill_value=0)

    if model_type in {"random_forest", "xgboost"}:
        disease_probs = disease_model.predict_proba(X_disease)[0]
    elif model_type == "mlp":
        scaler = entry["scaler"]
        X_scaled = scaler.transform(X_disease).astype(np.float32)
        disease_probs = _predict_proba_mlp(disease_model, X_scaled)[0]
    else:
        raise ValueError(f"Unsupported model_type during inference: {model_type}")

    top_k = min(3, len(disease_probs))
    top_idx = disease_probs.argsort()[-top_k:][::-1]
    diseases = disease_encoder.inverse_transform(top_idx)

    return {
        "group": group_label,
        "top_3": [
            {
                "disease": diseases[i],
                "probability": float(disease_probs[top_idx[i]]),
            }
            for i in range(top_k)
        ],
    }


def hierarchical_predict(binary_vector: List[int]) -> Dict:
    """
    Returns:
    {
        "group": "<best group>",
        "group_probability": 0.42,
        "top_3": [... diseases for best group ...],
        "top_groups": [
            {
                "group": "<group 1>",
                "probability": 0.42,
                "top_3": [...]
            },
            ...
        ]
    }
    """
    X_full = _build_input_dataframe(binary_vector, BASE_SYMPTOMS)

    # Group-level prediction
    X_group = X_full.reindex(columns=GROUP_FEATURES, fill_value=0)
    group_probs = group_model.predict_proba(X_group)[0]

    top_k_groups = min(3, len(group_probs))
    top_group_idx = group_probs.argsort()[-top_k_groups:][::-1]

    top_groups = []
    for idx in top_group_idx:
        group_label = group_encoder.inverse_transform([int(idx)])[0]
        group_probability = float(group_probs[int(idx)])

        diseases_result = _predict_diseases_for_group(X_full, group_label)

        top_groups.append({
            "group": group_label,
            "probability": group_probability,
            "top_3": diseases_result["top_3"],
        })

    best_group = top_groups[0]

    return {
        "group": best_group["group"],
        "group_probability": best_group["probability"],
        "top_3": best_group["top_3"],
        "top_groups": top_groups,
    }