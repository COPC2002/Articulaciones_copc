"""
Preprocesamiento de archivos .skeleton del dataset NTU RGB+D.

Convierte secuencias de longitud variable en vectores de características
fijos, listos para Random Forest u otros clasificadores clásicos.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# Índice de la articulación base del esqueleto Kinect v2 (centro de la cadera)
SPINE_BASE_JOINT = 0

# Protocolo Cross-Subject oficial de NTU RGB+D
NTU_TRAIN_SUBJECTS = {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38}
NTU_TEST_SUBJECTS = {3, 6, 7, 11, 12, 20, 21, 22, 23, 24, 26, 29, 30, 32, 33, 36, 37, 39, 40}

FILENAME_PATTERN = re.compile(
    r"S(?P<setup>\d+)C(?P<camera>\d+)P(?P<subject>\d+)R(?P<rep>\d+)A(?P<action>\d+)"
)


def parse_filename(path: Path | str) -> dict[str, int]:
  """Extrae metadatos del nombre SsssCcccPpppRrrrAaaa.skeleton."""
  match = FILENAME_PATTERN.match(Path(path).stem)
  if not match:
    raise ValueError(f"Nombre de archivo no válido: {path}")
  return {key: int(value) for key, value in match.groupdict().items()}


def read_skeleton(path: Path | str) -> list[list[np.ndarray]]:
  """
  Lee un archivo .skeleton y devuelve una lista de frames.

  Cada frame es una lista de cuerpos detectados.
  Cada cuerpo es un array (25, 3) con coordenadas x, y, z en metros.
  """
  path = Path(path)
  with path.open(encoding="utf-8") as file:
    lines = [line.strip() for line in file if line.strip()]

  num_frames = int(lines[0])
  index = 1
  frames: list[list[np.ndarray]] = []

  for _ in range(num_frames):
    num_bodies = int(lines[index])
    index += 1
    bodies: list[np.ndarray] = []

    for _ in range(num_bodies):
      index += 1  # metadatos del cuerpo (no usados aquí)
      num_joints = int(lines[index])
      index += 1

      joints = np.zeros((num_joints, 3), dtype=np.float32)
      for joint_idx in range(num_joints):
        values = list(map(float, lines[index].split()))
        joints[joint_idx] = values[0:3]
        index += 1

      bodies.append(joints)

    frames.append(bodies)

  return frames


def select_main_body(bodies: list[np.ndarray]) -> np.ndarray:
  """
  Selecciona el actor principal cuando hay varios cuerpos.

  Heurística oficial de NTU: el cuerpo con mayor varianza espacial
  en sus articulaciones (suele ser la persona que realiza la acción).
  """
  if not bodies:
    return np.zeros((25, 3), dtype=np.float32)
  if len(bodies) == 1:
    return bodies[0]

  scores = []
  for body in bodies:
    score = float(body[:, 0].var() + body[:, 1].var() + body[:, 2].var())
    scores.append(score)

  return bodies[int(np.argmax(scores))]


def frames_to_array(frames: list[list[np.ndarray]], max_joints: int = 25) -> np.ndarray:
  """Convierte frames crudos en tensor (T, 25, 3)."""
  sequence = np.zeros((len(frames), max_joints, 3), dtype=np.float32)
  for frame_idx, bodies in enumerate(frames):
    body = select_main_body(bodies)
    joints = min(max_joints, body.shape[0])
    sequence[frame_idx, :joints] = body[:joints]
  return sequence


def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
  """
  Normaliza la secuencia:
  1. Traslada para que la cadera (joint 0) quede en el origen.
  2. Escala por la distancia hombro-cadera para invarianza de tamaño.
  """
  normalized = sequence.copy()
  hip = normalized[:, SPINE_BASE_JOINT, :]
  normalized -= hip[:, None, :]

  # Hombro derecho = joint 4 en Kinect v2
  shoulder = normalized[:, 4, :]
  scale = np.linalg.norm(shoulder, axis=1).mean()
  if scale > 1e-6:
    normalized /= scale

  return normalized


def resample_sequence(sequence: np.ndarray, target_frames: int) -> np.ndarray:
  """Interpola temporalmente a un número fijo de frames."""
  source_frames = sequence.shape[0]
  if source_frames == target_frames:
    return sequence

  source_positions = np.linspace(0, source_frames - 1, source_frames)
  target_positions = np.linspace(0, source_frames - 1, target_frames)

  resampled = np.zeros((target_frames, sequence.shape[1], sequence.shape[2]), dtype=np.float32)
  for joint in range(sequence.shape[1]):
    for axis in range(3):
      resampled[:, joint, axis] = np.interp(
          target_positions,
          source_positions,
          sequence[:, joint, axis],
      )
  return resampled


def extract_features(sequence: np.ndarray) -> np.ndarray:
  """
  Extrae un vector de características fijo a partir de (T, 25, 3).

  Incluye:
  - Posiciones normalizadas aplanadas
  - Velocidad media por articulación (dinámica del movimiento)
  - Desviación estándar por articulación (variabilidad temporal)
  """
  positions = sequence.reshape(-1)

  velocity = np.diff(sequence, axis=0)
  velocity_mean = velocity.mean(axis=0).reshape(-1)
  velocity_std = velocity.std(axis=0).reshape(-1)

  position_std = sequence.std(axis=0).reshape(-1)

  return np.concatenate([positions, velocity_mean, velocity_std, position_std]).astype(np.float32)


def preprocess_skeleton_file(
    path: Path | str,
    target_frames: int = 50,
    normalize: bool = True,
) -> np.ndarray:
  """Pipeline completo para un solo archivo .skeleton."""
  frames = read_skeleton(path)
  sequence = frames_to_array(frames)
  sequence = resample_sequence(sequence, target_frames)
  if normalize:
    sequence = normalize_sequence(sequence)
  return extract_features(sequence)
