"""
Entrenamiento de Random Forest sobre NTU RGB+D (.skeleton).

Uso rápido (prueba con pocas muestras):
    python train_ntu_random_forest.py --max-samples 500

Entrenamiento completo con caché:
    python train_ntu_random_forest.py --rebuild-cache

Solo evaluar caché existente:
    python train_ntu_random_forest.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from tqdm import tqdm

from ntu_preprocessing import (
    NTU_TEST_SUBJECTS,
    NTU_TRAIN_SUBJECTS,
    parse_filename,
    preprocess_skeleton_file,
)

# 60 acciones NTU RGB+D (A001 = índice 0)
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
DEFAULT_SKELETON_DIR = Path("/Users/arath/Downloads/nturgb+d_skeletons")
CACHE_DIR = BASE_DIR / "cache"
OUTPUT_DIR = BASE_DIR / "results_ntu"


def build_dataset(
    skeleton_dir: Path,
    target_frames: int = 50,
    max_samples: int | None = None,
    rebuild_cache: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """
  Lee todos los .skeleton, preprocesa y divide en train/test Cross-Subject.

  Guarda caché en disco para no repetir el preprocesamiento (tarda ~30-60 min
  en el dataset completo).
  """
  CACHE_DIR.mkdir(exist_ok=True)
  cache_name = f"ntu_features_f{target_frames}"
  if max_samples is not None:
    cache_name += f"_n{max_samples}"
  cache_path = CACHE_DIR / f"{cache_name}.npz"

  if cache_path.exists() and not rebuild_cache:
    print(f"Cargando caché: {cache_path}")
    data = np.load(cache_path)
    return data["X_train"], data["y_train"], data["X_test"], data["y_test"]

  files = sorted(skeleton_dir.glob("*.skeleton"))
  if max_samples is not None:
    files = files[:max_samples]

  print(f"Preprocesando {len(files)} archivos .skeleton ...")
  features: list[np.ndarray] = []
  labels: list[int] = []
  subjects: list[int] = []
  failed: list[str] = []

  for path in tqdm(files, desc="Preprocesando"):
    try:
      meta = parse_filename(path)
      feature_vector = preprocess_skeleton_file(path, target_frames=target_frames)
      features.append(feature_vector)
      labels.append(meta["action"] - 1)  # A001 -> clase 0
      subjects.append(meta["subject"])
    except Exception as exc:  # noqa: BLE001 - registrar archivos corruptos
      failed.append(f"{path.name}: {exc}")

  if failed:
    print(f"Advertencia: {len(failed)} archivos no se pudieron leer.")

  X = np.vstack(features)
  y = np.array(labels, dtype=np.int64)
  subjects_arr = np.array(subjects, dtype=np.int64)

  train_mask = np.isin(subjects_arr, list(NTU_TRAIN_SUBJECTS))
  test_mask = np.isin(subjects_arr, list(NTU_TEST_SUBJECTS))

  X_train, y_train = X[train_mask], y[train_mask]
  X_test, y_test = X[test_mask], y[test_mask]

  np.savez_compressed(
      cache_path,
      X_train=X_train,
      y_train=y_train,
      X_test=X_test,
      y_test=y_test,
  )
  print(f"Caché guardada en: {cache_path}")
  print(f"Train: {X_train.shape} | Test: {X_test.shape} | Features: {X_train.shape[1]}")

  return X_train, y_train, X_test, y_test


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 200,
    max_depth: int | None = 30,
) -> RandomForestClassifier:
  model = RandomForestClassifier(
      n_estimators=n_estimators,
      max_depth=max_depth,
      min_samples_split=5,
      min_samples_leaf=2,
      class_weight="balanced_subsample",
      random_state=42,
      n_jobs=-1,
  )
  print("Entrenando Random Forest...")
  start = time.time()
  model.fit(X_train, y_train)
  print(f"Entrenamiento completado en {time.time() - start:.1f}s")
  return model


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
    class_names: list[str] | None = None,
) -> None:
  labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
  display_names = [class_names[i] if class_names else f"A{i+1:03d}" for i in labels]

  cm = confusion_matrix(y_true, y_pred, labels=labels)
  fig, ax = plt.subplots(figsize=(16, 14))
  disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_names)
  disp.plot(ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False)
  ax.set_title("Matriz de confusión - NTU RGB+D + Random Forest")
  plt.tight_layout()
  plt.savefig(save_path, dpi=150)
  plt.close()
  print(f"Matriz guardada en: {save_path}")


def main() -> None:
  parser = argparse.ArgumentParser(description="Random Forest sobre NTU RGB+D")
  parser.add_argument(
      "--skeleton-dir",
      type=Path,
      default=DEFAULT_SKELETON_DIR,
      help="Carpeta con archivos .skeleton",
  )
  parser.add_argument("--target-frames", type=int, default=50, help="Frames tras interpolación")
  parser.add_argument("--max-samples", type=int, default=None, help="Límite para pruebas rápidas")
  parser.add_argument("--rebuild-cache", action="store_true", help="Forzar reprocesamiento")
  parser.add_argument("--n-estimators", type=int, default=200, help="Número de árboles")
  parser.add_argument("--max-depth", type=int, default=30, help="Profundidad máxima de árboles")
  parser.add_argument("--no-plot", action="store_true", help="Omitir gráficas (más rápido)")
  args = parser.parse_args()

  OUTPUT_DIR.mkdir(exist_ok=True)

  X_train, y_train, X_test, y_test = build_dataset(
      skeleton_dir=args.skeleton_dir,
      target_frames=args.target_frames,
      max_samples=args.max_samples,
      rebuild_cache=args.rebuild_cache,
  )

  model = train_random_forest(
      X_train,
      y_train,
      n_estimators=args.n_estimators,
      max_depth=args.max_depth,
  )

  y_pred = model.predict(X_test)
  accuracy = accuracy_score(y_test, y_pred)

  print("\n" + "=" * 55)
  print(f"Accuracy Cross-Subject: {accuracy:.2%}")
  print(f"Muestras train: {len(y_train)} | test: {len(y_test)}")
  print(f"Clases en test: {len(np.unique(y_test))}")
  print("=" * 55 + "\n")

  print(classification_report(
      y_test,
      y_pred,
      labels=sorted(np.unique(y_test)),
      target_names=[ACTION_NAMES[i] for i in sorted(np.unique(y_test))],
      zero_division=0,
  ))

  if not args.no_plot:
    plot_confusion_matrix(
        y_test,
        y_pred,
        OUTPUT_DIR / "confusion_matrix_ntu.png",
        class_names=ACTION_NAMES,
    )

  model_path = OUTPUT_DIR / "random_forest_ntu.joblib"
  joblib.dump(model, model_path)
  print(f"Modelo guardado en: {model_path}")


if __name__ == "__main__":
  main()
