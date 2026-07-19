"""
Entrena SVM y KNN sobre las features ya preprocesadas de NTU RGB+D.
Compara con el Random Forest ya entrenado (no lo vuelve a entrenar).

Uso:
    python train_svm_knn.py           # entrena SVM + KNN
    python train_svm_knn.py --only svm
    python train_svm_knn.py --only knn
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).parent
CACHE_PATH = BASE_DIR / "cache" / "ntu_features_f50.npz"
RF_MODEL_PATH = BASE_DIR / "results_ntu" / "random_forest_ntu.joblib"
OUTPUT_DIR = BASE_DIR / "results_ntu"


def load_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  data = np.load(CACHE_PATH)
  return data["X_train"], data["y_train"], data["X_test"], data["y_test"]


def metrics(name: str, y_test, y_pred, train_s: float, pred_s: float, n_train: int) -> dict:
  return {
      "model": name,
      "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
      "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
      "train_time_s": round(train_s, 2),
      "predict_time_s": round(pred_s, 2),
      "n_train": n_train,
      "n_test": int(len(y_test)),
  }


def train_svm(X_train, y_train, X_test, y_test) -> tuple[dict, object, np.ndarray]:
  """
  SVM lineal escalado + PCA(100).
  Más rápido que RBF con 40k muestras y adecuado para comparar con Random Forest.
  """
  model = Pipeline([
      ("scaler", StandardScaler()),
      ("pca", PCA(n_components=100, random_state=42)),
      ("svm", LinearSVC(C=1.0, max_iter=3000, random_state=42)),
  ])
  t0 = time.time()
  model.fit(X_train, y_train)
  train_s = time.time() - t0
  t0 = time.time()
  y_pred = model.predict(X_test)
  pred_s = time.time() - t0
  return metrics("SVM (lineal)", y_test, y_pred, train_s, pred_s, len(y_train)), model, y_pred


def train_knn(X_train, y_train, X_test, y_test, k: int = 5) -> tuple[dict, object, np.ndarray]:
  """KNN con escalado + PCA(100), como sugirió el profesor."""
  model = Pipeline([
      ("scaler", StandardScaler()),
      ("pca", PCA(n_components=100, random_state=42)),
      ("knn", KNeighborsClassifier(n_neighbors=k, n_jobs=-1)),
  ])
  t0 = time.time()
  model.fit(X_train, y_train)
  train_s = time.time() - t0
  t0 = time.time()
  y_pred = model.predict(X_test)
  pred_s = time.time() - t0
  return metrics(f"KNN (k={k})", y_test, y_pred, train_s, pred_s, len(y_train)), model, y_pred


def eval_random_forest(X_test, y_test) -> tuple[dict, np.ndarray] | tuple[None, None]:
  if not RF_MODEL_PATH.exists():
    print("No se encontró Random Forest entrenado. Ejecuta train_ntu_random_forest.py primero.")
    return None, None
  print("Cargando Random Forest existente (sin reentrenar)...")
  model = joblib.load(RF_MODEL_PATH)
  t0 = time.time()
  y_pred = model.predict(X_test)
  pred_s = time.time() - t0
  m = metrics("Random Forest", y_test, y_pred, 0.0, pred_s, 40320)
  return m, y_pred


def plot_comparison(results: list[dict], path: Path) -> None:
  names = [r["model"] for r in results]
  acc = [r["accuracy"] * 100 for r in results]
  fig, ax = plt.subplots(figsize=(8, 5))
  bars = ax.bar(names, acc, color=["#2ecc71", "#3498db", "#e74c3c"][: len(names)])
  ax.set_ylabel("Accuracy (%)")
  ax.set_title("Comparación de clasificadores - NTU RGB+D (Cross-Subject)")
  ax.set_ylim(0, max(acc) + 15)
  for bar, v in zip(bars, acc):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=10)
  plt.tight_layout()
  plt.savefig(path, dpi=150)
  plt.close()
  print(f"Gráfica guardada: {path}")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--only", choices=["svm", "knn"], default=None)
  args = parser.parse_args()

  OUTPUT_DIR.mkdir(exist_ok=True)
  X_train, y_train, X_test, y_test = load_split()
  print(f"Train: {X_train.shape} | Test: {X_test.shape}")

  results: list[dict] = []

  rf_m, _ = eval_random_forest(X_test, y_test)
  if rf_m:
    results.append(rf_m)
    print(f"  RF accuracy: {rf_m['accuracy']:.2%}")

  if args.only in (None, "svm"):
    m, model, _ = train_svm(X_train, y_train, X_test, y_test)
    results.append(m)
    joblib.dump(model, OUTPUT_DIR / "model_svm.joblib")
    print(f"  SVM accuracy: {m['accuracy']:.2%}")

  if args.only in (None, "knn"):
    m, model, _ = train_knn(X_train, y_train, X_test, y_test)
    results.append(m)
    joblib.dump(model, OUTPUT_DIR / "model_knn.joblib")
    print(f"  KNN accuracy: {m['accuracy']:.2%}")

  plot_comparison(results, OUTPUT_DIR / "comparison_models.png")

  report = {
      "nota": "Clasificación sobre esqueletos NTU RGB+D ya extraídos. La extracción desde nubes de puntos es un paso posterior con otro dataset.",
      "protocol": "Cross-Subject",
      "models": results,
  }
  out = OUTPUT_DIR / "comparison_metrics.json"
  with open(out, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
  print(f"\nMétricas guardadas en: {out}")


if __name__ == "__main__":
  main()
