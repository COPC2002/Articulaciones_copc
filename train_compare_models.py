"""
Comparación de clasificadores sobre features NTU RGB+D preprocesadas.
Modelos: Random Forest, SVM (RBF con PCA), KNN.

Uso:
    python train_compare_models.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ACTION_NAMES = [
    "drink water", "eat meal", "brush teeth", "brush hair", "drop", "pickup",
    "throw", "sit down", "stand up", "clapping", "reading", "writing",
    "tear up paper", "wear jacket", "take off jacket", "wear shoe", "take off shoe",
    "wear glasses", "take off glasses", "put on hat", "take off hat", "cheer up",
    "hand waving", "kicking", "reach pocket", "hopping", "jump up", "phone call",
    "play phone", "type keyboard", "point finger", "selfie", "check time",
    "rub hands", "nod head", "shake head", "wipe face", "salute", "palms together",
    "cross hands", "sneeze", "staggering", "falling", "touch head", "touch chest",
    "touch back", "touch neck", "nausea", "use fan", "punch person", "kick person",
    "push person", "pat back", "point at person", "hug", "give object",
    "touch pocket", "handshake", "walk towards", "walk apart",
]

BASE_DIR = Path(__file__).parent
CACHE_PATH = BASE_DIR / "cache" / "ntu_features_f50.npz"
OUTPUT_DIR = BASE_DIR / "results_ntu"


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  data = np.load(CACHE_PATH)
  return data["X_train"], data["y_train"], data["X_test"], data["y_test"]


def evaluate_model(name: str, model, X_train, y_train, X_test, y_test) -> dict:
  print(f"\nEntrenando {name}...")
  start = time.time()
  model.fit(X_train, y_train)
  train_time = time.time() - start

  start = time.time()
  y_pred = model.predict(X_test)
  predict_time = time.time() - start

  metrics = {
      "model": name,
      "accuracy": float(accuracy_score(y_test, y_pred)),
      "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
      "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
      "train_time_s": round(train_time, 2),
      "predict_time_s": round(predict_time, 2),
      "n_train": int(len(y_train)),
      "n_test": int(len(y_test)),
  }
  print(f"  Accuracy: {metrics['accuracy']:.2%} | F1 macro: {metrics['f1_macro']:.2%} | "
        f"Train: {train_time:.1f}s | Predict: {predict_time:.1f}s")
  return metrics, y_pred, model


def plot_comparison(metrics_list: list[dict], save_path: Path) -> None:
  names = [m["model"] for m in metrics_list]
  accuracies = [m["accuracy"] * 100 for m in metrics_list]
  f1s = [m["f1_macro"] * 100 for m in metrics_list]

  x = np.arange(len(names))
  width = 0.35
  fig, ax = plt.subplots(figsize=(9, 5))
  ax.bar(x - width / 2, accuracies, width, label="Accuracy (%)", color="steelblue")
  ax.bar(x + width / 2, f1s, width, label="F1 macro (%)", color="coral")
  ax.set_xticks(x)
  ax.set_xticklabels(names)
  ax.set_ylabel("Porcentaje")
  ax.set_title("Comparación de clasificadores - NTU RGB+D (Cross-Subject)")
  ax.legend()
  ax.set_ylim(0, 100)
  for i, v in enumerate(accuracies):
    ax.text(i - width / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
  plt.tight_layout()
  plt.savefig(save_path, dpi=150)
  plt.close()


def plot_confusion(y_true, y_pred, title: str, save_path: Path) -> None:
  labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
  display_names = [ACTION_NAMES[i] for i in labels]
  cm = confusion_matrix(y_true, y_pred, labels=labels)
  fig, ax = plt.subplots(figsize=(16, 14))
  disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_names)
  disp.plot(ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False)
  ax.set_title(title)
  plt.tight_layout()
  plt.savefig(save_path, dpi=150)
  plt.close()


def main() -> None:
  OUTPUT_DIR.mkdir(exist_ok=True)
  X_train, y_train, X_test, y_test = load_data()
  print(f"Datos: train={X_train.shape}, test={X_test.shape}")

  models = {
      "Random Forest": RandomForestClassifier(
          n_estimators=200,
          max_depth=30,
          class_weight="balanced_subsample",
          random_state=42,
          n_jobs=-1,
      ),
      # SVM: escalado + PCA para hacer viable RBF con 40k muestras
      "SVM (RBF)": Pipeline([
          ("scaler", StandardScaler()),
          ("pca", PCA(n_components=100, random_state=42)),
          ("svm", SVC(kernel="rbf", C=10, gamma="scale", random_state=42)),
      ]),
      # KNN: escalado + PCA (sugerido por el profesor)
      "KNN (k=5)": Pipeline([
          ("scaler", StandardScaler()),
          ("pca", PCA(n_components=100, random_state=42)),
          ("knn", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
      ]),
  }

  all_metrics = []
  predictions = {}

  for name, model in models.items():
    metrics, y_pred, fitted = evaluate_model(name, model, X_train, y_train, X_test, y_test)
    all_metrics.append(metrics)
    predictions[name] = y_pred
    joblib.dump(fitted, OUTPUT_DIR / f"model_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.joblib")

  plot_comparison(all_metrics, OUTPUT_DIR / "comparison_models.png")
  plot_confusion(
      y_test,
      predictions["Random Forest"],
      "Matriz de confusión - Random Forest",
      OUTPUT_DIR / "confusion_matrix_rf.png",
  )
  plot_confusion(
      y_test,
      predictions["SVM (RBF)"],
      "Matriz de confusión - SVM (RBF)",
      OUTPUT_DIR / "confusion_matrix_svm.png",
  )

  report = {
      "protocol": "NTU RGB+D Cross-Subject",
      "features": int(X_train.shape[1]),
      "target_frames": 50,
      "models": all_metrics,
      "best_model": max(all_metrics, key=lambda m: m["accuracy"])["model"],
  }
  report_path = OUTPUT_DIR / "comparison_metrics.json"
  with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
  print(f"\nMétricas guardadas en: {report_path}")
  print(f"Mejor modelo: {report['best_model']}")


if __name__ == "__main__":
  main()
