# Reproducción del encargo 13

Entrada: checkout de solo lectura de `lependens/Capitulo-2` en `aad7fddfaa7117d4c870d7d0d3c7a140a2bf7613`. No se descarga ni usa información posterior al 31/10/2026 en cálculos. No hay módulos importados de ese repositorio; solo se leen CSV/JSON de datos, configuración y resultados para cotejo.

## Ejecutar

```sh
python -m venv .venv
. .venv/bin/activate
pip install numpy==2.5.3 pandas==3.0.5 scikit-learn==1.9.1 scipy==1.18.1
python replica.py /ruta/Capitulo-2 /tmp/replica191 --train --workers 8
python verifica_celdas.py /ruta/Capitulo-2 /tmp/replica191 --compare-predictions
python test_replica.py
```

Para contrastar el entorno alternativo: NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0 en otro entorno; ejecute la misma orden y `verifica_celdas.py` sin `--compare-predictions`. Ambas ejecuciones observadas usaron Python 3.12.16; el estudio original indica Python 3.13.18. Los CSV de salida están en `salida_191/` y `salida_180/` (en esta última solo los resultados relevantes de sensibilidad de versión, además de la comparación CV). El script `replica.py` genera el conjunto completo de archivos.

`verifica_archive.py` es un diagnóstico independiente del cambio de SHA de la tabla archive. Para repetirlo, facilite como primer argumento `data/processed/openmeteo_archive.csv` del commit `01ee365b9335ced4bec92916ae452aec96ab45f4` de Capitulo-2 (solo lectura), y como segundo la tabla del checkout actual. No es requisito para ajustar los modelos.

## Salidas

- `metrics.csv`, `contrasts.csv`, `baseline_check.csv`: Parte A.
- `cv.csv`: 288 puntuaciones de los folds internos (144 estimadores, dos validaciones disjuntas por ajuste); `cv_comparison.csv` coteja el promedio interno con los JSON originales.
- `fits.csv`: 180 ajustes finales (9 estaciones × semillas 0–19); `seed_metrics.csv`, `seed_contrasts.csv`: métricas/IC por semilla.
- `prediction_comparison.csv`: máxima discrepancia con predicciones guardadas redondeadas, y máxima dispersión entre semillas fila a fila. `unrounded_check.csv`: cotejo adicional con celdas originales sin redondear.
- `manifest.json`: versiones y SHA256 de insumos completos para trazabilidad; `archive_check.json`: prueba de identidad del prefijo de filas histórico. En `salida_180/`, `prediction_comparison.csv` usa `date=True` para 2020–2025 y `False` para 2026 (nombre de columna de la primera ejecución).

El resultado de una réplica no constituye validación externa adicional, ni mide extrapolación a nuevas regiones/años ni errores de la fórmula de referencia.
