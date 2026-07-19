# Estimación de articulaciones 3D y clasificación de acciones (NTU RGB+D)

Propuesta técnica basada en el artículo:

> Xu, T.; An, D.; Jia, Y.; Yue, Y. *A Review: Point Cloud-Based 3D Human Joints Estimation*. Sensors 2021, 21, 1684. https://doi.org/10.3390/s21051684

## Objetivo

Analizar metodologías de estimación de pose humana 3D desde nubes de puntos, documentar fundamentos teóricos (geometría, cinemática, KD-Tree) e implementar un pipeline reproducible de **preprocesamiento de esqueletos** + **clasificación de 60 acciones** (Random Forest, SVM, KNN) sobre NTU RGB+D.

## Estructura del repositorio

| Archivo | Rol |
|---------|-----|
| `ntu_preprocessing.py` | Parseo `.skeleton`, normalización, remuestreo, features cinemáticas |
| `train_ntu_random_forest.py` | Entrenamiento Random Forest (Cross-Subject) |
| `train_svm_knn.py` | Entrenamiento SVM lineal y KNN + comparación |
| `train_compare_models.py` | Utilidad de comparación de modelos |
| `theory_kdtree_demo.py` | Demo teórica: nube sintética, filtrado SOR, KD-Tree, esqueleto |
| `visualize_npz.py` | Inspección del cache de features |
| `generate_report.py` | Genera el PDF del reporte técnico |
| `Reporte_Tecnico_NTU_RGBD.pdf` | Entregable académico |
| `results_ntu/` | Métricas, figuras y modelos serializados |
| `nturgb+d_skeletons/` | Datos esqueléticos NTU RGB+D |
| `cache/ntu_features_f50.npz` | Features preprocesadas (si ya se generó el cache) |

## Requisitos

```bash
pip install numpy scikit-learn matplotlib joblib reportlab
```

## Uso rápido

```bash
# 1) Fundamentos teóricos (nube + KD-Tree + esqueleto)
python theory_kdtree_demo.py

# 2) Entrenar / comparar clasificadores (requiere cache de features)
python train_ntu_random_forest.py
python train_svm_knn.py

# 3) Regenerar el reporte PDF
python generate_report.py
```

## Protocolo de evaluación

- **Dataset:** NTU RGB+D (esqueletos, 25 joints, 60 clases)
- **Split:** Cross-Subject (40,320 train / 15,840 test)
- **Métricas del pipeline implementado:** accuracy y F1 macro
- **Nota:** MPJPE (error medio por articulación) aplica a estimación joint-from-point-cloud; este repo opera sobre esqueletos ya estimados y reporta métricas de clasificación.

## Resultados (referencia)

| Modelo | Accuracy | F1 macro |
|--------|----------|----------|
| Random Forest | 58.14% | 57.24% |
| SVM (lineal) | 46.64% | 44.40% |
| KNN (k=5) | 44.14% | 44.54% |

## Criterios de evaluación cubiertos

1. **Análisis del artículo (30%)** — Sección 2 del reporte: categorías template / feature / ML y retos abiertos.
2. **Dominio teórico 3D (20%)** — Sección 3 + `theory_kdtree_demo.py`.
3. **Metodología (30%)** — Preprocesamiento 3D + RF / SVM / KNN.
4. **Resultados y discusión (20%)** — Tabla, figuras, oclusiones y escalabilidad.
