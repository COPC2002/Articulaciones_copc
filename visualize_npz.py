"""
Visualiza el contenido de cache/ntu_features_f50.npz

Uso:
    python visualize_npz.py
    python visualize_npz.py --sample 0
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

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

CACHE_PATH = Path(__file__).parent / "cache" / "ntu_features_f50.npz"
OUTPUT_DIR = Path(__file__).parent / "results_ntu"


def inspect_npz(path: Path) -> dict:
  data = np.load(path)
  print("=== Contenido del .npz ===")
  for key in data.files:
    arr = data[key]
    print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")
  return {key: data[key] for key in data.files}


def plot_label_distribution(y_train, y_test, save_path: Path) -> None:
  fig, axes = plt.subplots(1, 2, figsize=(14, 5))

  for ax, y, title in zip(axes, [y_train, y_test], ["Train", "Test"]):
    counts = np.bincount(y, minlength=60)
    ax.bar(range(60), counts, color="steelblue", width=0.8)
    ax.set_xlabel("Clase (0-59)")
    ax.set_ylabel("Muestras")
    ax.set_title(f"Distribución de clases - {title} ({len(y)} muestras)")

  plt.tight_layout()
  plt.savefig(save_path, dpi=150)
  plt.close()
  print(f"Guardado: {save_path}")


def plot_pca_2d(X, y, save_path: Path, max_points: int = 3000) -> None:
  """Proyección 2D con PCA para ver si las clases se separan."""
  if len(X) > max_points:
    idx = np.random.default_rng(42).choice(len(X), max_points, replace=False)
    X, y = X[idx], y[idx]

  X_pca = PCA(n_components=2, random_state=42).fit_transform(X)

  fig, ax = plt.subplots(figsize=(10, 8))
  scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="tab20", s=8, alpha=0.6)
  ax.set_xlabel("PCA 1")
  ax.set_ylabel("PCA 2")
  ax.set_title("Features proyectadas en 2D (coloreadas por clase)")
  plt.colorbar(scatter, ax=ax, label="Clase")
  plt.tight_layout()
  plt.savefig(save_path, dpi=150)
  plt.close()
  print(f"Guardado: {save_path}")


def plot_sample_heatmap(X, y, sample_idx: int, save_path: Path, target_frames: int = 50) -> None:
  """
  Visualiza un vector de features como mapa de calor.

  Estructura del vector (3975):
    [0:3750]   posiciones 50 frames × 25 joints × 3 coords
    [3750:3825] velocidad media
    [3825:3900] std velocidad
    [3900:3975] std posición
  """
  features = X[sample_idx]
  positions = features[: target_frames * 25 * 3].reshape(target_frames, 25, 3)

  fig, axes = plt.subplots(1, 3, figsize=(14, 6))
  coords = ["X", "Y", "Z"]
  action = ACTION_NAMES[y[sample_idx]] if y[sample_idx] < len(ACTION_NAMES) else f"A{y[sample_idx]+1}"

  for ax, c in zip(axes, range(3)):
    im = ax.imshow(positions[:, :, c], aspect="auto", cmap="RdBu_r")
    ax.set_xlabel("Articulación (0-24)")
    ax.set_ylabel("Frame (0-49)")
    ax.set_title(f"Coordenada {coords[c]}")
    plt.colorbar(im, ax=ax)

  fig.suptitle(f"Muestra {sample_idx} | Clase {y[sample_idx]}: {action}", fontsize=12)
  plt.tight_layout()
  plt.savefig(save_path, dpi=150)
  plt.close()
  print(f"Guardado: {save_path}")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--path", type=Path, default=CACHE_PATH)
  parser.add_argument("--sample", type=int, default=0, help="Índice de muestra para heatmap")
  args = parser.parse_args()

  OUTPUT_DIR.mkdir(exist_ok=True)
  data = inspect_npz(args.path)

  X_train, y_train = data["X_train"], data["y_train"]
  X_test, y_test = data["X_test"], data["y_test"]

  print(f"\nEjemplo fila 0 de X_train (primeros 10 valores): {X_train[0, :10]}")
  print(f"Etiqueta muestra 0: clase {y_train[0]} = {ACTION_NAMES[y_train[0]]}")

  plot_label_distribution(y_train, y_test, OUTPUT_DIR / "npz_label_distribution.png")

  X_all = np.vstack([X_train, X_test])
  y_all = np.concatenate([y_train, y_test])
  plot_pca_2d(X_all, y_all, OUTPUT_DIR / "npz_pca_2d.png")

  plot_sample_heatmap(X_train, y_train, args.sample, OUTPUT_DIR / "npz_sample_heatmap.png")


if __name__ == "__main__":
  main()
