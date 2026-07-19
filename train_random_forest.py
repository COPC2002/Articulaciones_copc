"""
Entrenamiento de Random Forest para clasificación de acciones SBU Kinect.
Usa train.json y val.json del dataset SBU_Kinect_dataset_process-master.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import GridSearchCV

# Nombres de las 8 clases del dataset SBU Kinect Interaction
CLASS_NAMES = [
    "Approaching",       # 0
    "Departing",         # 1
    "Pointing",          # 2
    "Pushing",           # 3
    "Hugging",           # 4
    "Exchanging objects",# 5
    "Kicking",           # 6
    "Punching",          # 7
]

BASE_DIR = Path(__file__).parent
TRAIN_PATH = BASE_DIR / "SBU_Kinect_dataset_process-master" / "json" / "train.json"
VAL_PATH = BASE_DIR / "SBU_Kinect_dataset_process-master" / "json" / "val.json"
OUTPUT_DIR = BASE_DIR / "results"


def load_json(path: Path) -> dict:
  with open(path, encoding="utf-8") as f:
    data = json.load(f)
  return json.loads(data) if isinstance(data, str) else data


def prepare_features(data: dict) -> tuple[np.ndarray, np.ndarray]:
  """Convierte (N, 2, 25, 15, 2) en matriz (N, 1500) de características."""
  x = np.array(data["x"], dtype=np.float32)
  y = np.array(data["label"], dtype=np.int64)
  x = x.reshape(len(x), -1)
  return x, y


def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    tune_hyperparams: bool = False,
) -> RandomForestClassifier:
  if tune_hyperparams:
    print("Buscando mejores hiperparámetros (puede tardar un poco)...")
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 20, 40],
        "min_samples_split": [2, 5],
    }
    search = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    print(f"Mejores parámetros: {search.best_params_}")
    print(f"Accuracy en CV: {search.best_score_:.2%}")
    return search.best_estimator_

  model = RandomForestClassifier(
      n_estimators=200,
      max_depth=None,
      min_samples_split=2,
      random_state=42,
      n_jobs=-1,
  )
  model.fit(x_train, y_train)
  return model


def plot_confusion_matrix(y_true, y_pred, save_path: Path) -> None:
  cm = confusion_matrix(y_true, y_pred)
  fig, ax = plt.subplots(figsize=(10, 8))
  disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
  disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
  ax.set_title("Matriz de confusión - Random Forest")
  plt.tight_layout()
  plt.savefig(save_path, dpi=150)
  plt.close()
  print(f"Matriz guardada en: {save_path}")


def plot_feature_importance(model: RandomForestClassifier, save_path: Path, top_n: int = 20) -> None:
  importances = model.feature_importances_
  indices = np.argsort(importances)[::-1][:top_n]

  fig, ax = plt.subplots(figsize=(10, 6))
  ax.bar(range(top_n), importances[indices])
  ax.set_xticks(range(top_n))
  ax.set_xticklabels([f"feat_{i}" for i in indices], rotation=45, ha="right")
  ax.set_title(f"Top {top_n} características más importantes")
  ax.set_ylabel("Importancia")
  plt.tight_layout()
  plt.savefig(save_path, dpi=150)
  plt.close()
  print(f"Importancia de features guardada en: {save_path}")


def main() -> None:
  OUTPUT_DIR.mkdir(exist_ok=True)

  print("Cargando datos...")
  train_data = load_json(TRAIN_PATH)
  val_data = load_json(VAL_PATH)

  x_train, y_train = prepare_features(train_data)
  x_val, y_val = prepare_features(val_data)

  print(f"Entrenamiento: {x_train.shape[0]} muestras, {x_train.shape[1]} features")
  print(f"Validación:    {x_val.shape[0]} muestras, {len(np.unique(y_val))} clases")

  print("\nEntrenando Random Forest...")
  model = train_random_forest(x_train, y_train, tune_hyperparams=False)

  y_pred = model.predict(x_val)
  accuracy = accuracy_score(y_val, y_pred)

  print(f"\n{'='*50}")
  print(f"Accuracy en validación: {accuracy:.2%}")
  print(f"{'='*50}\n")

  print("Reporte por clase:")
  print(classification_report(y_val, y_pred, target_names=CLASS_NAMES))

  plot_confusion_matrix(y_val, y_pred, OUTPUT_DIR / "confusion_matrix.png")
  plot_feature_importance(model, OUTPUT_DIR / "feature_importance.png")

  # Guardar modelo entrenado
  import joblib
  model_path = OUTPUT_DIR / "random_forest_model.joblib"
  joblib.dump(model, model_path)
  print(f"Modelo guardado en: {model_path}")


if __name__ == "__main__":
  main()
