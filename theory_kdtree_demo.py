"""
Demostración de fundamentos teóricos 3D para el reporte técnico.

Cubre:
  1. Nube de puntos sintética (cuerpo + ruido) y filtrado por distancia a la media.
  2. Esqueleto cinemático Kinect v2 (25 joints) como grafo de articulaciones.
  3. KD-Tree para búsqueda de k vecinos cercanos en 3D.

Uso:
    python theory_kdtree_demo.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KDTree

OUTPUT_DIR = Path(__file__).parent / "results_ntu"

# Conexiones óseas aproximadas del esqueleto Kinect v2 (índices 0–24)
KINECT_BONES = [
    (0, 1), (1, 20), (20, 2), (2, 3),  # torso / cabeza
    (20, 4), (4, 5), (5, 6), (6, 7),  # brazo izquierdo
    (20, 8), (8, 9), (9, 10), (10, 11),  # brazo derecho
    (0, 12), (12, 13), (13, 14), (14, 15),  # pierna izquierda
    (0, 16), (16, 17), (17, 18), (18, 19),  # pierna derecha
]

JOINT_NAMES = [
    "SpineBase", "SpineMid", "Neck", "Head",
    "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight",
    "SpineShoulder", "HandTipLeft", "ThumbLeft", "HandTipRight", "ThumbRight",
]


def synthetic_t_pose(noise: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
  """Genera 25 articulaciones en pose T aproximada (metros)."""
  rng = rng or np.random.default_rng(0)
  joints = np.array([
      [0.00, 0.00, 0.00],   # 0 SpineBase
      [0.00, 0.20, 0.00],   # 1 SpineMid
      [0.00, 0.45, 0.00],   # 2 Neck
      [0.00, 0.58, 0.00],   # 3 Head
      [-0.18, 0.42, 0.00],  # 4 ShoulderLeft
      [-0.40, 0.42, 0.00],  # 5 ElbowLeft
      [-0.62, 0.42, 0.00],  # 6 WristLeft
      [-0.70, 0.42, 0.00],  # 7 HandLeft
      [0.18, 0.42, 0.00],   # 8 ShoulderRight
      [0.40, 0.42, 0.00],   # 9 ElbowRight
      [0.62, 0.42, 0.00],   # 10 WristRight
      [0.70, 0.42, 0.00],   # 11 HandRight
      [-0.10, 0.00, 0.00],  # 12 HipLeft
      [-0.12, -0.40, 0.00], # 13 KneeLeft
      [-0.12, -0.75, 0.00], # 14 AnkleLeft
      [-0.12, -0.82, 0.05], # 15 FootLeft
      [0.10, 0.00, 0.00],   # 16 HipRight
      [0.12, -0.40, 0.00],  # 17 KneeRight
      [0.12, -0.75, 0.00],  # 18 AnkleRight
      [0.12, -0.82, 0.05],  # 19 FootRight
      [0.00, 0.38, 0.00],   # 20 SpineShoulder
      [-0.75, 0.42, 0.00],  # 21 HandTipLeft
      [-0.68, 0.45, 0.02],  # 22 ThumbLeft
      [0.75, 0.42, 0.00],   # 23 HandTipRight
      [0.68, 0.45, 0.02],   # 24 ThumbRight
  ], dtype=np.float64)
  if noise > 0:
    joints = joints + rng.normal(0.0, noise, size=joints.shape)
  return joints


def body_point_cloud(joints: np.ndarray, points_per_bone: int = 40, rng=None) -> np.ndarray:
  """Simula una nube muestreando puntos a lo largo de los huesos + ruido."""
  rng = rng or np.random.default_rng(1)
  clouds = []
  for i, j in KINECT_BONES:
    t = rng.random(points_per_bone)[:, None]
    pts = joints[i] * (1 - t) + joints[j] * t
    pts += rng.normal(0.0, 0.01, size=pts.shape)
    clouds.append(pts)
  # Outliers lejanos (ruido de sensor)
  outliers = rng.uniform(-1.5, 1.5, size=(30, 3))
  return np.vstack(clouds + [outliers])


def statistical_filter(cloud: np.ndarray, k: int = 8, std_ratio: float = 1.0) -> np.ndarray:
  """
  Filtrado tipo Statistical Outlier Removal usando KD-Tree:
  elimina puntos cuya distancia media a k vecinos supera mean + std_ratio * std.
  """
  tree = KDTree(cloud)
  dists, _ = tree.query(cloud, k=k + 1)  # incluye el propio punto
  mean_nn = dists[:, 1:].mean(axis=1)
  threshold = mean_nn.mean() + std_ratio * mean_nn.std()
  return cloud[mean_nn <= threshold]


def demo_kdtree_on_joints(joints: np.ndarray, query_idx: int = 6, k: int = 3) -> None:
  tree = KDTree(joints)
  dists, idxs = tree.query(joints[query_idx : query_idx + 1], k=k + 1)
  print(f"Consulta KD-Tree sobre articulación {query_idx} ({JOINT_NAMES[query_idx]}):")
  for rank, (d, i) in enumerate(zip(dists[0], idxs[0])):
    if i == query_idx:
      continue
    print(f"  vecino #{rank}: {JOINT_NAMES[i]:15s}  dist={d:.4f} m")


def plot_skeleton_and_cloud(
    joints: np.ndarray,
    cloud_raw: np.ndarray,
    cloud_filtered: np.ndarray,
    save_path: Path,
) -> None:
  fig = plt.figure(figsize=(12, 4))

  ax0 = fig.add_subplot(131, projection="3d")
  ax0.scatter(cloud_raw[:, 0], cloud_raw[:, 2], cloud_raw[:, 1], s=2, alpha=0.4, c="gray")
  ax0.set_title("Nube sintética (+ outliers)")
  ax0.set_xlabel("X")
  ax0.set_ylabel("Z")
  ax0.set_zlabel("Y")

  ax1 = fig.add_subplot(132, projection="3d")
  ax1.scatter(
      cloud_filtered[:, 0], cloud_filtered[:, 2], cloud_filtered[:, 1],
      s=3, alpha=0.5, c="steelblue",
  )
  ax1.set_title("Tras filtrado (KD-Tree SOR)")
  ax1.set_xlabel("X")
  ax1.set_ylabel("Z")
  ax1.set_zlabel("Y")

  ax2 = fig.add_subplot(133, projection="3d")
  ax2.scatter(joints[:, 0], joints[:, 2], joints[:, 1], c="crimson", s=30)
  for i, j in KINECT_BONES:
    ax2.plot(
        [joints[i, 0], joints[j, 0]],
        [joints[i, 2], joints[j, 2]],
        [joints[i, 1], joints[j, 1]],
        c="black", linewidth=1.2,
    )
  ax2.set_title("Esqueleto cinemático (25 joints)")
  ax2.set_xlabel("X")
  ax2.set_ylabel("Z")
  ax2.set_zlabel("Y")

  plt.tight_layout()
  save_path.parent.mkdir(parents=True, exist_ok=True)
  plt.savefig(save_path, dpi=140)
  plt.close()
  print(f"Figura guardada en: {save_path}")


def main() -> None:
  rng = np.random.default_rng(42)
  joints = synthetic_t_pose(noise=0.005, rng=rng)
  cloud_raw = body_point_cloud(joints, points_per_bone=50, rng=rng)
  cloud_filtered = statistical_filter(cloud_raw, k=8, std_ratio=1.0)

  print(f"Puntos crudos:     {len(cloud_raw)}")
  print(f"Puntos filtrados:  {len(cloud_filtered)}  "
        f"(removidos {len(cloud_raw) - len(cloud_filtered)} outliers)")
  print()
  demo_kdtree_on_joints(joints, query_idx=6, k=3)

  out = OUTPUT_DIR / "theory_pointcloud_kdtree.png"
  plot_skeleton_and_cloud(joints, cloud_raw, cloud_filtered, out)


if __name__ == "__main__":
  main()
