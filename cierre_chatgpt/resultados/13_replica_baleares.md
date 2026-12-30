**Sí: se sostienen las cifras ET0 solicitadas, incluso desde cero. El HGB reproducido con las bibliotecas originales coincide exactamente, fila a fila, con las 21.915 predicciones no redondeadas; C1 y C2 se sostienen en las 20 semillas.**

**Fecha:** 30/12/2026. **Modelo:** ChatGPT (GPT-6.2, Codex).

# Encargo 13 — Réplica independiente de la comunicación de Baleares

## Alcance e independencia

Se leyó Capitulo-2 en el commit `aad7fddfaa7117d4c870d7d0d3c7a140a2bf7613`, sin cambios. Comunicación: `articulo/articulo/comunicacion_riegos.md`, borrador 1.0 (17/12/2026), tablas 1 (líneas 152–165), 2 (167–191) y S2 (390–408). El estudio 08.4 (21/12/2026) es posterior al borrador. Este encargo verifica las cifras ET0 solicitadas, no la simulación de riego, atribución física del viento ni causalidad. La referencia PM es calculada, no una ET0 medida. No se descargan ni recalculan períodos reservados; se filtra toda entrada por fecha objetivo ≤ 2026-10-31 antes de cálculos, y la selección de HGB usa únicamente 2004–2019.

Código autónomo: [`replica.py`](13_replica_baleares/replica.py). No importa módulos de Capitulo-2. Usa pandas, NumPy, SciPy y scikit-learn. Los CSV de salida son trazables a las funciones nombradas y `salida_191/manifest.json` identifica por SHA256 los ficheros de entrada completos (solo para identificación).

## A. Predicciones guardadas y comparadores reconstruidos

### A1. Cohortes y fórmulas

- Se reconstruye la cohorte histórica a partir de `data/v2/et0_v2_annual_2020_2025.csv` (`common_core == 1`); la de 2026 con PM finita y no negativa, marca PASS/WARN, y Tmin, Tmax, HR media y radiación finitas (`data/reference/siar_inputs_2026.csv`). Se selecciona F1_LOSO de los dos ficheros de predicciones y se compara por clave única estación–fecha. Coinciden exactamente: 19.251 y 2.664 días (código `data`, `saved`).
- Desde `data/reference/reference_{2004_2019,2020_2025,2026}.csv` y `config/stations.csv`, se calcula distancia Haversine (radio 6371 km), IDW con peso 1/d², retirando la propia estación y renormalizando por los vecinos con PM válida del mismo día, incluso si esos vecinos no están en la cohorte de evaluación. Se calcula también el vecino válido más cercano, OM crudo desde `data/processed/openmeteo_archive.csv` y AHC mensual (Σ OM·PM/Σ OM² por estación/mes de desarrollo, promedio de las ocho estaciones de entrenamiento). Todas las diferencias fila a fila respecto a las columnas guardadas son ≤ 0,000005 mm/día (OM crudo: exactamente cero), en ambos períodos; véase `salida_191/baseline_check.csv`. Es la cuantización al exportar a 5 decimales. La media se recalcula, no se toma del estudio.
- RMSE = raíz de la media de errores cuadrados; sesgo = predicción − referencia; MAE semanal = media de |suma de errores de 7 días|, dividido por la media de la suma semanal PM, ×100. Solo lunes–domingo completos, asignación estacional por el jueves. Resultan 2.719/353 semanas completas y 1.348/212 de abril–septiembre, respectivamente (código `weekly`, `metrics`).

### A2. Publicado / replicado / diferencia

Los valores publicados con seis decimales son de `studies/08_4_revision_externa_5/results/e33_metricas.csv`, líneas 2–15; las tablas 1 y S2 de la comunicación redondean los mismos valores. Cada fila de comparación procede de `salida_191/metrics.csv` (función `metrics`). Diferencia = replicado − publicado. Unidades: RMSE y sesgo en mm/día; MAE en puntos porcentuales de ET0 semanal.

| Período | Fuente | Métrica | Publicado | Replicado | Diferencia | Fuente línea e33 |
|---|---|---|---:|---:|---:|---:|
| 2020-2025 | HGB-S0 | RMSE diario | 0.432948 | 0.432948 | -0.000000 | 3 |
| 2020-2025 | HGB-S0 | Sesgo diario | 0.041760 | 0.041761 | +0.000001 | 3 |
| 2020-2025 | HGB-S0 | MAE semanal % | 7.909373 | 7.909375 | +0.000002 | 3 |
| 2020-2025 | HGB-S0 | MAE abr–sep % | 7.000147 | 7.000148 | +0.000001 | 3 |
| 2020-2025 | IDW | RMSE diario | 0.434489 | 0.434489 | -0.000000 | 4 |
| 2020-2025 | IDW | Sesgo diario | 0.046900 | 0.046900 | -0.000000 | 4 |
| 2020-2025 | IDW | MAE semanal % | 9.120804 | 9.120803 | -0.000001 | 4 |
| 2020-2025 | IDW | MAE abr–sep % | 7.225534 | 7.225536 | +0.000002 | 4 |
| 2020-2025 | Media HGB/IDW | RMSE diario | 0.376958 | 0.376958 | -0.000000 | 2 |
| 2020-2025 | Media HGB/IDW | Sesgo diario | 0.044330 | 0.044330 | +0.000000 | 2 |
| 2020-2025 | Media HGB/IDW | MAE semanal % | 7.438282 | 7.438284 | +0.000002 | 2 |
| 2020-2025 | Media HGB/IDW | MAE abr–sep % | 6.229213 | 6.229213 | +0.000000 | 2 |
| 2020-2025 | Open-Meteo crudo | RMSE diario | 0.751611 | 0.751612 | +0.000001 | 8 |
| 2020-2025 | Open-Meteo crudo | Sesgo diario | 0.541545 | 0.541545 | +0.000000 | 8 |
| 2020-2025 | Open-Meteo crudo | MAE semanal % | 20.272878 | 20.272880 | +0.000002 | 8 |
| 2020-2025 | Open-Meteo crudo | MAE abr–sep % | 12.355425 | 12.355426 | +0.000001 | 8 |
| 2020-2025 | Media AHC/IDW | RMSE diario | 0.403790 | 0.403790 | -0.000000 | 6 |
| 2020-2025 | Media AHC/IDW | Sesgo diario | 0.022544 | 0.022544 | +0.000000 | 6 |
| 2020-2025 | Media AHC/IDW | MAE semanal % | 8.407132 | 8.407132 | -0.000000 | 6 |
| 2020-2025 | Media AHC/IDW | MAE abr–sep % | 6.929799 | 6.929800 | +0.000001 | 6 |
| 2020-2025 | Media OM crudo/IDW | RMSE diario | 0.501716 | 0.501716 | +0.000000 | 7 |
| 2020-2025 | Media OM crudo/IDW | Sesgo diario | 0.294223 | 0.294223 | -0.000000 | 7 |
| 2020-2025 | Media OM crudo/IDW | MAE semanal % | 12.201877 | 12.201877 | +0.000000 | 7 |
| 2020-2025 | Media OM crudo/IDW | MAE abr–sep % | 8.398963 | 8.398963 | -0.000000 | 7 |
| 2026 | HGB-S0 | RMSE diario | 0.439171 | 0.439171 | -0.000000 | 10 |
| 2026 | HGB-S0 | Sesgo diario | -0.071016 | -0.071015 | +0.000001 | 10 |
| 2026 | HGB-S0 | MAE semanal % | 6.922819 | 6.922820 | +0.000001 | 10 |
| 2026 | HGB-S0 | MAE abr–sep % | 6.110421 | 6.110421 | -0.000000 | 10 |
| 2026 | IDW | RMSE diario | 0.456629 | 0.456629 | +0.000000 | 11 |
| 2026 | IDW | Sesgo diario | 0.058840 | 0.058841 | +0.000001 | 11 |
| 2026 | IDW | MAE semanal % | 7.460904 | 7.460902 | -0.000002 | 11 |
| 2026 | IDW | MAE abr–sep % | 6.280248 | 6.280247 | -0.000001 | 11 |
| 2026 | Media HGB/IDW | RMSE diario | 0.387552 | 0.387552 | -0.000000 | 9 |
| 2026 | Media HGB/IDW | Sesgo diario | -0.006088 | -0.006087 | +0.000001 | 9 |
| 2026 | Media HGB/IDW | MAE semanal % | 6.122019 | 6.122018 | -0.000001 | 9 |
| 2026 | Media HGB/IDW | MAE abr–sep % | 5.290785 | 5.290783 | -0.000002 | 9 |
| 2026 | Open-Meteo crudo | RMSE diario | 0.637752 | 0.637752 | +0.000000 | 15 |
| 2026 | Open-Meteo crudo | Sesgo diario | 0.384214 | 0.384214 | +0.000000 | 15 |
| 2026 | Open-Meteo crudo | MAE semanal % | 12.043840 | 12.043841 | +0.000001 | 15 |
| 2026 | Open-Meteo crudo | MAE abr–sep % | 7.747247 | 7.747248 | +0.000001 | 15 |
| 2026 | Media AHC/IDW | RMSE diario | 0.413482 | 0.413482 | -0.000000 | 13 |
| 2026 | Media AHC/IDW | Sesgo diario | -0.043492 | -0.043492 | +0.000000 | 13 |
| 2026 | Media AHC/IDW | MAE semanal % | 6.944460 | 6.944459 | -0.000001 | 13 |
| 2026 | Media AHC/IDW | MAE abr–sep % | 6.072372 | 6.072372 | -0.000000 | 13 |
| 2026 | Media OM crudo/IDW | RMSE diario | 0.467962 | 0.467962 | +0.000000 | 14 |
| 2026 | Media OM crudo/IDW | Sesgo diario | 0.221527 | 0.221527 | +0.000000 | 14 |
| 2026 | Media OM crudo/IDW | MAE semanal % | 8.338334 | 8.338334 | +0.000000 | 14 |
| 2026 | Media OM crudo/IDW | MAE abr–sep % | 6.142342 | 6.142342 | +0.000000 | 14 |

El sesgo semanal también coincide con tabla S2 (líneas 394, 400, 402, 404) al redondear a 0,1 puntos:

| Período | Fuente | Publicado (%) | Replicado (%) | Diferencia (puntos) |
|---|---|---:|---:|---:|
| 2020-2025 | Open-Meteo crudo | +18.7 | +18.7047 | +0.0047 |
| 2020-2025 | IDW | +1.6 | +1.6200 | +0.0200 |
| 2020-2025 | HGB-S0 | +1.4 | +1.4424 | +0.0424 |
| 2020-2025 | Media HGB/IDW | +1.5 | +1.5312 | +0.0312 |
| 2026 | Open-Meteo crudo | +10.6 | +10.6052 | +0.0052 |
| 2026 | IDW | +1.4 | +1.4480 | +0.0480 |
| 2026 | HGB-S0 | -2.1 | -2.0844 | +0.0156 |
| 2026 | Media HGB/IDW | -0.3 | -0.3182 | -0.0182 |

Ninguna discrepancia supera 0,002 mm/día ni 0,1 puntos. Las diferencias de los CSV de alta precisión son de cuantización de las predicciones, de la reconstrucción con PM completa y del redondeo del original. La mejora semanal de la media en abril–septiembre es 1,866 frente a 2,097 y 2,164 mm/semana en 2020–2025; 1,741 frente a 2,011 y 2,067 en 2026 (media, HGB, IDW; `metrics.csv`), coherente con la tabla 1. La inversión del sesgo diario HGB +0,04176 → −0,07102 mm/día también se reproduce.

### A3. H1/H2 y C1/C2: comparaciones pareadas

Bootstrap percentil de 2.000 remuestreos de bloques completos, 54 estación-año para 2020–2025 y 90 estación-mes para enero–octubre 2026, semilla 20261126, ponderación por número de días. Jackknife: se quitan las filas de cada estación (sin reentrenar ni retirar esa estación del conjunto de vecinos de otras), EE = √[(8/9)Σ(Δᵢ−media(Δᵢ))²], IC = Δ ± t(0,975;8)·EE. Código `contrast`, salida `salida_191/contrasts.csv`. Referencia publicada: tabla 2, líneas 171–177 de la comunicación.

| Hipótesis | Elemento | Publicado | Replicado | Diferencia |
|---|---|---:|---:|---:|
| H1 | Δ | -0.0498 | -0.049809 | -0.000009 |
| H1 | IC bloques inferior | -0.0690 | -0.068926 | +0.000074 |
| H1 | IC bloques superior | -0.0290 | -0.029069 | -0.000069 |
| H1 | IC jackknife inferior | -0.1010 | -0.101343 | -0.000343 |
| H1 | IC jackknife superior | +0.0020 | +0.001725 | -0.000275 |
| H2 | Δ | -0.0510 | -0.050964 | +0.000036 |
| H2 | IC bloques inferior | -0.0840 | -0.083996 | +0.000004 |
| H2 | IC bloques superior | -0.0180 | -0.018149 | -0.000149 |
| H2 | IC jackknife inferior | -0.1150 | -0.115062 | -0.000062 |
| H2 | IC jackknife superior | +0.0130 | +0.013134 | +0.000134 |
| C1 | Δ | -0.0520 | -0.051619 | +0.000381 |
| C1 | IC bloques inferior | -0.0720 | -0.072248 | -0.000248 |
| C1 | IC bloques superior | -0.0320 | -0.031957 | +0.000043 |
| C1 | IC jackknife inferior | -0.0890 | -0.089476 | -0.000476 |
| C1 | IC jackknife superior | -0.0140 | -0.013763 | +0.000237 |
| C2 | Δ | -0.0690 | -0.069078 | -0.000078 |
| C2 | IC bloques inferior | -0.0930 | -0.093328 | -0.000328 |
| C2 | IC bloques superior | -0.0460 | -0.046061 | -0.000061 |
| C2 | IC jackknife inferior | -0.1140 | -0.113712 | +0.000288 |
| C2 | IC jackknife superior | -0.0240 | -0.024444 | -0.000444 |

**Lectura:** H1/H2 pasan con bloques (7/9 estaciones), pero el jackknife incluye cero. H1 queda a 0,000191 del umbral puntual 0,05; H2 lo alcanza por 0,000964. C1 y C2 pasan con ambos IC (8/9 estaciones cada uno) y los puntos superan 0,05; ningún IC completo queda por debajo de −0,05. Esta distinción entre significación y relevancia práctica es esencial. No hay discrepancia >0,002 mm/día. Los intervalos no garantizan extrapolación a todo emplazamiento: 9 estaciones y un año compartido; el jackknife es de evaluación, no de redes reentrenadas.

### A4. Mezclas de 08.3 y 08.4

Se recalculan 0,5·IDW + 0,5·AHC y 0,5·IDW + 0,5·OM sin corregir: métricas en A2. Se contrastan las mezclas con la media HGB/IDW y con IDW; el control crudo también con la mezcla AHC. Fuentes: `studies/08_3_revision_externa_4/results/e25_mezclas_ic.csv` y `studies/08_4_revision_externa_5/results/e33_mezcla_cruda_ic.csv` (selección RMSE diario, A y B indicados). Publicado / replicado / diferencia para Δ e IC; cada tripleta está en mm/día.

| Período | Contraste | Δ (pub / rep / dif) | IC bloques inferior / superior (pub; rep; dif) | IC jackknife inferior / superior (pub; rep; dif) |
|---|---|---|---|---|
| 2020-2025 | MIX_AHC-MEDIA | +0.026832 / +0.026832 / +0.000000 | [+0.015307, +0.037634]; [+0.015307, +0.037634]; [-0.000000, +0.000000] | [-0.001474, +0.055139]; [-0.001474, +0.055139]; [-0.000000, -0.000000] |
| 2020-2025 | MIX_AHC-IDW | -0.030699 / -0.030699 / +0.000000 | [-0.043893, -0.018077]; [-0.043893, -0.018077]; [+0.000000, -0.000000] | [-0.050274, -0.011124]; [-0.050274, -0.011124]; [-0.000000, +0.000000] |
| 2020-2025 | MIX_CRUDO-MEDIA | +0.124759 / +0.124759 / -0.000000 | [+0.085200, +0.161800]; [+0.085191, +0.161819]; [-0.000009, +0.000019] | [+0.016800, +0.232700]; [+0.016809, +0.232709]; [+0.000009, +0.000009] |
| 2020-2025 | MIX_CRUDO-IDW | +0.067228 / +0.067228 / -0.000000 | [+0.033000, +0.097400]; [+0.032982, +0.097378]; [-0.000018, -0.000022] | [-0.024800, +0.159300]; [-0.024847, +0.159303]; [-0.000047, +0.000003] |
| 2020-2025 | MIX_CRUDO-MIX_AHC | +0.097927 / +0.097927 / -0.000000 | [+0.061400, +0.131000]; [+0.061446, +0.130996]; [+0.000046, -0.000004] | [-0.003000, +0.198900]; [-0.003044, +0.198898]; [-0.000044, -0.000002] |
| 2026 | MIX_AHC-MEDIA | +0.025930 / +0.025930 / -0.000000 | [+0.010357, +0.040501]; [+0.010357, +0.040501]; [+0.000000, -0.000000] | [-0.004271, +0.056131]; [-0.004271, +0.056131]; [+0.000000, -0.000000] |
| 2026 | MIX_AHC-IDW | -0.043148 / -0.043148 / +0.000000 | [-0.065162, -0.022007]; [-0.065162, -0.022007]; [-0.000000, +0.000000] | [-0.097001, +0.010705]; [-0.097001, +0.010705]; [+0.000000, +0.000000] |
| 2026 | MIX_CRUDO-MEDIA | +0.080410 / +0.080410 / +0.000000 | [+0.043600, +0.115600]; [+0.043557, +0.115575]; [-0.000043, -0.000025] | [-0.022800, +0.183700]; [-0.022831, +0.183652]; [-0.000031, -0.000048] |
| 2026 | MIX_CRUDO-IDW | +0.011333 / +0.011333 / -0.000000 | [-0.016600, +0.039200]; [-0.016564, +0.039165]; [+0.000036, -0.000035] | [-0.066500, +0.089100]; [-0.066483, +0.089149]; [+0.000017, +0.000049] |
| 2026 | MIX_CRUDO-MIX_AHC | +0.054481 / +0.054481 / -0.000000 | [+0.021500, +0.086100]; [+0.021491, +0.086121]; [-0.000009, +0.000021] | [-0.050300, +0.159200]; [-0.050267, +0.159228]; [+0.000033, +0.000028] |

El TOST por estación (IC 90%, margen ±0,05) para mezcla AHC menos media HGB reproduce [0,004006; 0,049658] en 2020–2025 y [0,001576; 0,050284] en 2026: equivalente solo en el primer período, segundo falla por 0,000284. El control crudo tiene peor RMSE puntual que IDW y las dos medias corregidas en ambos períodos, pero el jackknife de crudo − AHC y crudo − IDW contiene cero en ambos. Por tanto no se demuestra que corregir sea necesario frente a AHC ni que mezclar crudo mejore a IDW; no confundir con inferioridad concluyente respecto a media HGB en el período histórico. No se replica aquí la mezcla con PM de viento corregido, que no fue solicitada.

**Actualización editorial recomendada:** la frase de la comunicación (línea 193) «No se ha evaluado la media de la IDW con Open-Meteo sin corregir» quedó obsoleta por 08.4. Ahora sí existe, se reproduce aquí y debe incorporarse con su incertidumbre (no como conclusión causal).

## B. HGB entrenado desde cero, con 20 semillas

### B1. Protocolo ejecutado

- `config/thresholds_v3.json` (líneas 6–28) y `studies/03_2_loso_openmeteo_ml/README.md` (secciones Datos, Diseño y Métricas); aclaración de implementación en `run.py` líneas 58–114 y `loso_models.py` líneas 27–48 y 156–180. Se crea de forma independiente el panel con las nueve variables Open-Meteo archive del día, seno y coseno del día del año (365,25), radiación extraterrestre FAO-56 (365) y altitud: 13 entradas, sin identificación de estación, coordenadas directas ni medición local. Se conserva solo PM finita y no negativa, todas las entradas finitas de desarrollo. Total de 48.470 filas de desarrollo.
- Para cada estación exterior se excluyen todas sus observaciones de ajuste y de selección. Para cada combinación (learning rate 0,03/0,1 × máximo 15/31 hojas) y cada estación interior, se ajusta un HGB de 500 iteraciones sin parada temprana con las otras siete. Se minimiza la media simple de los ocho RMSE interiores, empates ≤ 10⁻¹² según orden de rejilla. Se reutiliza el ajuste del par de estaciones excluidas para puntuar las dos estaciones por separado: 144 ajustes internos reales, equivalentes a 288 celdas de validación, sin compartir objetivos de validación con entrenamiento. Semilla interna fija 0, igual al estudio.
- Se entrena de nuevo con las ocho estaciones y los hiperparámetros elegidos desde desarrollo. Se ejecutan **180 ajustes finales** por entorno (9 × 20 semillas enteras 0–19); cada ajuste predice ambos periodos, exactamente con el mismo modelo, recorte de negativos a cero. La selección interna se fija una vez por entorno y no se reelige con cada semilla; así se mide dispersión del entrenamiento final, no se hace búsqueda de semillas favorable. No se usa 2020–2025 ni 2026 para elegir hiperparámetros. Código `data`, `cv_task`, `final_task`, `training`.
- Dos entornos aislados, ambos Python 3.12.16: (i) NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, SciPy 1.18.1; (ii) NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0. El original indica Python 3.13.18, NumPy 2.5.3, pandas 3.0.5 y scikit-learn 1.9.1 (`03.2/results/run_manifest.json`, `env` de las celdas). El entorno (i) iguala las tres bibliotecas principales; el intérprete no es idéntico. No se atribuye el efecto a una única dependencia sin ensayo factorial.

### B2. Entrenamiento, hiperparámetros y comparación de celdas

| Estación fuera | n entreno publicado / replicado | Hojas publicadas | Hojas réplica 1.9.1 | Hojas alternativa 1.8.0 | RMSE CV publicado / replicado 1.9.1 |
|---|---:|---:|---:|---:|---:|
| IB01 | 42958 / 42958 | 31 | 31 | 31 | 0.419870 / 0.419870 |
| IB02 | 42791 / 42791 | 31 | 31 | 31 | 0.419422 / 0.419422 |
| IB03 | 42792 / 42792 | 15 | 15 | 15 | 0.452951 / 0.452951 |
| IB04 | 42883 / 42883 | 31 | 31 | 31 | 0.418578 / 0.418578 |
| IB05 | 42794 / 42794 | 31 | 31 | 15 | 0.429719 / 0.429719 |
| IB06 | 42800 / 42800 | 31 | 31 | 15 | 0.420586 / 0.420586 |
| IB08 | 43512 / 43512 | 31 | 31 | 31 | 0.420203 / 0.420203 |
| IB10 | 43589 / 43589 | 31 | 31 | 31 | 0.429613 / 0.429613 |
| IB11 | 43641 / 43641 | 31 | 31 | 31 | 0.401969 / 0.401969 |

El learning rate es 0,1 en todas las particiones en los dos entornos. Fuente de las cifras originales: `studies/03_2_loso_openmeteo_ml/results/model_selection.csv`, líneas 170–178 y `results/cells/F1_IBxx__S0__HGB.json.gz` (claves `cv`, `params`, `n_train`). Salidas propias: `salida_191/cv.csv`, `cv_comparison.csv`, `fits.csv`; `salida_180/cv_comparison.csv`. El error máximo de las 36 medias CV frente a las celdas originales es 5,56·10⁻¹⁷ mm/día en el entorno principal. Los 180 ajustes finales no recortan ninguna predicción negativa.

**Identidad de las predicciones.** En el entorno principal el máximo error absoluto frente al CSV de cinco decimales es 0,000005 mm/día. Cotejando adicionalmente un ajuste de semilla 0 con las celdas JSON originales sin redondear (`03.2/results/cells/F1_IBxx__S0__HGB.json.gz`, clave `pred`; `03.5/results/cells/F1_IBxx__HGB-S0.json.gz`, clave `pred_2026`), por clave estación–fecha, se obtiene **error máximo absoluto = 0 y RMSE de diferencias = 0 en las 21.915 predicciones**. Es una igualdad numérica exacta, no una comparación de medias. Código `verifica_celdas.py`, resultado `salida_191/unrounded_check.csv`. Estos JSON se usan únicamente después de seleccionar y ajustar, para cotejo.

### B3. Publicado / reentrenado / diferencia y dispersión

Fuente publicada de alta precisión: `studies/08_4_revision_externa_5/results/e33_metricas.csv`, líneas 2–3 y 9–10; réplica de semillas: `salida_191/seed_metrics.csv`. La diferencia es la media de las 20 semillas menos el publicado. Desviación estándar muestral y amplitud max−min (mm/día o puntos porcentuales según métrica).

| Período | Método | Métrica | Publicado | Reentrenado (media 20) | Diferencia | DE | Amplitud |
|---|---|---|---:|---:|---:|---:|---:|
| 2020-2025 | HGB | RMSE diario | 0.432948 | 0.432948 | -0.000000 | 0.000000 | 0.000000 |
| 2020-2025 | HGB | Sesgo diario | 0.041760 | 0.041761 | +0.000001 | 0.000000 | 0.000000 |
| 2020-2025 | HGB | MAE semanal % | 7.909373 | 7.909375 | +0.000002 | 0.000000 | 0.000000 |
| 2020-2025 | HGB | MAE abr–sep % | 7.000147 | 7.000148 | +0.000001 | 0.000000 | 0.000000 |
| 2020-2025 | MEDIA | RMSE diario | 0.376958 | 0.376958 | -0.000000 | 0.000000 | 0.000000 |
| 2020-2025 | MEDIA | Sesgo diario | 0.044330 | 0.044330 | +0.000000 | 0.000000 | 0.000000 |
| 2020-2025 | MEDIA | MAE semanal % | 7.438282 | 7.438283 | +0.000001 | 0.000000 | 0.000000 |
| 2020-2025 | MEDIA | MAE abr–sep % | 6.229213 | 6.229213 | -0.000000 | 0.000000 | 0.000000 |
| 2026 | HGB | RMSE diario | 0.439171 | 0.439171 | -0.000000 | 0.000000 | 0.000000 |
| 2026 | HGB | Sesgo diario | -0.071016 | -0.071015 | +0.000001 | 0.000000 | 0.000000 |
| 2026 | HGB | MAE semanal % | 6.922819 | 6.922823 | +0.000004 | 0.000000 | 0.000000 |
| 2026 | HGB | MAE abr–sep % | 6.110421 | 6.110423 | +0.000002 | 0.000000 | 0.000000 |
| 2026 | MEDIA | RMSE diario | 0.387552 | 0.387552 | -0.000000 | 0.000000 | 0.000000 |
| 2026 | MEDIA | Sesgo diario | -0.006088 | -0.006087 | +0.000001 | 0.000000 | 0.000000 |
| 2026 | MEDIA | MAE semanal % | 6.122019 | 6.122018 | -0.000001 | 0.000000 | 0.000000 |
| 2026 | MEDIA | MAE abr–sep % | 5.290785 | 5.290784 | -0.000001 | 0.000000 | 0.000000 |

No hay discrepancias por encima de los umbrales solicitados en este entorno. IDW, OM y AHC no dependen de la semilla ni se reaprenden desde las predicciones HGB. Su resultado es el de A2.

| Hipótesis (20 semillas) | Δ RMSE publicado (tabla 2) | Δ réplica | Diferencia | IC95 bloques réplica | IC95 jackknife réplica | Cumplen bloques | Cumplen jackknife | Δ ≤ −0,05 |
|---|---:|---:|---:|---|---|---:|---:|---:|
| H1 | -0.0498 | -0.049809 | -0.000009 | [-0.068926; -0.029069] | [-0.101343; +0.001725] | 20/20 | 0/20 | 0/20 |
| H2 | -0.0510 | -0.050964 | +0.000036 | [-0.083996; -0.018149] | [-0.115062; +0.013134] | 20/20 | 0/20 | 20/20 |
| C1 | -0.0520 | -0.051619 | +0.000381 | [-0.072248; -0.031957] | [-0.089475; -0.013763] | 20/20 | 20/20 | 20/20 |
| C2 | -0.0690 | -0.069078 | -0.000078 | [-0.093328; -0.046061] | [-0.113712; -0.024444] | 20/20 | 20/20 | 20/20 |

**C1 y C2 se mantienen en las 20/20 semillas, tanto con bloques como con jackknife, y ambas pasan 0,05 mm/día en el estimador puntual.** La desviación estándar y la amplitud de RMSE entre semillas son exactamente cero en ambos períodos; también para C1 y C2. No es redondeo: la máxima diferencia fila a fila entre las 20 predicciones es 0 en las 18 combinaciones estación–período (`salida_191/prediction_comparison.csv`). Por tanto, la amplitud observada es 0% del tamaño de C1=0,051619 y C2=0,069078. Distinto del efecto de muestrear estaciones/años: este tiene los IC anteriores, mucho mayores.

La ausencia de dispersión es compatible con el estimador fijado: early_stopping=False, max_features=1, sin submuestreo de filas para ajustar el árbol y ningún conjunto de desarrollo llega al umbral de 200.000 de submuestreo para bins; no se está probando un algoritmo estocástico como una red neuronal. Esto es una interpretación del mecanismo, no una garantía de invariancia a otros entornos o cambios de datos. Se hicieron los 20 ajustes reales, no se copiaron las predicciones de semilla 0.

### B4. Discrepancia detectada y aislada: entorno de software

La primera ejecución con scikit-learn 1.8.0 (y las otras dependencias distintas) también mantuvo C1/C2 en 20/20 semillas, sin dispersión. Sin embargo, no fue reproducción exacta: cambia la rejilla elegida en IB05 e IB06 (31 → 15 hojas), y aún en estaciones de igual configuración cambian predicciones. Máxima discrepancia diaria con el HGB guardado: 0,732957 mm/día en IB08 (2020–2025); no equivale a ese cambio en RMSE global. El siguiente control de entorno iguala las bibliotecas principales y recupera las predicciones originales exactamente, por lo que queda explicado como **sensibilidad al entorno de software**, no al uso de datos posteriores ni a semillas. No se ha aislado una biblioteca individual.

| Período | Métrica | Réplica con bibliotecas originales | Réplica alternativa | Diferencia alternativa − original |
|---|---|---:|---:|---:|
| 2020-2025 | HGB RMSE diario | 0.432948 | 0.430502 | -0.002445 |
| 2020-2025 | HGB Sesgo diario | 0.041761 | 0.046636 | +0.004876 |
| 2020-2025 | HGB MAE semanal % | 7.909375 | 7.892621 | -0.016754 |
| 2020-2025 | HGB Sesgo semanal % | 1.442423 | 1.610620 | +0.168197 |
| 2020-2025 | HGB MAE abr–sep % | 7.000148 | 6.954501 | -0.045646 |
| 2020-2025 | MEDIA RMSE diario | 0.376958 | 0.376439 | -0.000518 |
| 2020-2025 | MEDIA Sesgo diario | 0.044330 | 0.046768 | +0.002438 |
| 2020-2025 | MEDIA MAE semanal % | 7.438283 | 7.436766 | -0.001517 |
| 2020-2025 | MEDIA Sesgo semanal % | 1.531188 | 1.615287 | +0.084098 |
| 2020-2025 | MEDIA MAE abr–sep % | 6.229213 | 6.218728 | -0.010485 |
| 2026 | HGB RMSE diario | 0.439171 | 0.438816 | -0.000355 |
| 2026 | HGB Sesgo diario | -0.071015 | -0.067056 | +0.003959 |
| 2026 | HGB MAE semanal % | 6.922823 | 6.855593 | -0.067230 |
| 2026 | HGB Sesgo semanal % | -2.084357 | -1.966841 | +0.117516 |
| 2026 | HGB MAE abr–sep % | 6.110423 | 6.062204 | -0.048219 |
| 2026 | MEDIA RMSE diario | 0.387552 | 0.388116 | +0.000564 |
| 2026 | MEDIA Sesgo diario | -0.006087 | -0.004108 | +0.001979 |
| 2026 | MEDIA MAE semanal % | 6.122018 | 6.085033 | -0.036984 |
| 2026 | MEDIA Sesgo semanal % | -0.318203 | -0.259445 | +0.058758 |
| 2026 | MEDIA MAE abr–sep % | 5.290784 | 5.263025 | -0.027758 |
| 2020-2025 | H1 Δ | -0.049809 | -0.052254 | -0.002445 |
| 2020-2025 | H1 bloques inferior | -0.068926 | -0.071565 | -0.002640 |
| 2020-2025 | H1 bloques superior | -0.029069 | -0.030367 | -0.001298 |
| 2020-2025 | H1 jackknife inferior | -0.101343 | -0.105305 | -0.003963 |
| 2020-2025 | H1 jackknife superior | +0.001725 | +0.000797 | -0.000928 |
| 2020-2025 | H2 Δ | -0.050964 | -0.053410 | -0.002445 |
| 2020-2025 | H2 bloques inferior | -0.083996 | -0.085896 | -0.001900 |
| 2020-2025 | H2 bloques superior | -0.018149 | -0.021531 | -0.003382 |
| 2020-2025 | H2 jackknife inferior | -0.115062 | -0.113037 | +0.002025 |
| 2020-2025 | H2 jackknife superior | +0.013134 | +0.006218 | -0.006916 |
| 2026 | C1 Δ | -0.051619 | -0.050700 | +0.000919 |
| 2026 | C1 bloques inferior | -0.072248 | -0.072225 | +0.000023 |
| 2026 | C1 bloques superior | -0.031957 | -0.029975 | +0.001982 |
| 2026 | C1 jackknife inferior | -0.089475 | -0.088012 | +0.001464 |
| 2026 | C1 jackknife superior | -0.013763 | -0.013388 | +0.000375 |
| 2026 | C2 Δ | -0.069078 | -0.068514 | +0.000564 |
| 2026 | C2 bloques inferior | -0.093328 | -0.092104 | +0.001223 |
| 2026 | C2 bloques superior | -0.046061 | -0.044591 | +0.001470 |
| 2026 | C2 jackknife inferior | -0.113712 | -0.111345 | +0.002366 |
| 2026 | C2 jackknife superior | -0.024444 | -0.025682 | -0.001238 |

Las discrepancias que superan 0,002 mm/día o 0,1 puntos se muestran junto con el resto para que se puedan auditar. Las explica el cambio de entorno: la reconstrucción de IDW/OM/AHC y las mismas claves no varían; la segunda ejecución iguala las celdas originales. En particular H1 pasa de −0,049809 a −0,052254 (cambia su etiqueta puntual de relevancia), mientras que C1 pasa de −0,051619 a −0,050700 y C2 de −0,069078 a −0,068514. Ninguna conclusión C1/C2 cambia. El cambio de RMSE HGB por software es 0,002446 en histórico y 0,000355 en confirmación, mucho menor que C1/C2; no es dispersión por semillas. Para preservar exactamente los resultados del congreso, fijar versiones, incluidas las transitivas y el manifiesto de entorno.

**Control de datos de entrenamiento:** el manifiesto 03.2 registra el SHA `41a790d6…`; la tabla actual (03.5) tiene `6a2739f0…`. Se recuperó en solo lectura `data/processed/openmeteo_archive.csv` del commit `01ee365b9335ced4bec92916ae452aec96ab45f4`, con SHA original exacto, y se cotejaron las 72.324 filas ≤ 2025-12-31 tras ordenar por fecha y estación: identidad completa, todas las columnas incluyendo fecha de captura. Véase `verifica_archive.py` y `archive_check.json`. Las dos referencias PM históricas, coordenadas, protocolo y cohorte V2 también coinciden con los hashes del manifiesto 03.2 (ver `salida_191/manifest.json`), de modo que no se explica la divergencia entre entornos por una revisión del insumo histórico. El hash completo de los datos PM 2026 y de las entradas de sensor se conserva para trazabilidad.

## C. Dictamen para el congreso

1. Mantener las cifras ET0 del artículo y los contrastes H1/H2/C1/C2 solicitados: las réplicas A y B los confirman. H1/H2 siguen sin ser concluyentes con estación como unidad; C1/C2 se mantienen aun así en 2026, pero los IC no demuestran una mejora de al menos 0,05 mm/día.
2. Dejar explícita la versión del software. La estabilidad frente a semillas de HGB en el protocolo no garantiza estabilidad ante distintas versiones de librerías. No reinterpretar H1 usando el entorno alternativo.
3. Actualizar la frase de la comunicación que dice que no se evaluó la mezcla cruda; el control 08.4 se reproduce. No elevar el control exploratorio a conclusión confirmatoria.
4. Los resultados replican el mismo conjunto de datos y protocolo; no son una confirmación nueva ni evidencia causal del viento, ni nuevo test independiente de estaciones. No se recalculó la PM desde observaciones meteorológicas (se usó la referencia exportada solicitada); no se evaluó riego, la previsión ni los datos reservados desde noviembre de 2026. Se fijó la CV interna a semilla 0 como la especificación original; las 20 semillas varían el ajuste final.

## D. Reproducibilidad y procedencia

Instrucciones ejecutables en [`13_replica_baleares/README.md`](13_replica_baleares/README.md), resultado de los 4 controles sintéticos: PASS (semanas completas, contraste constante/IC, mezclas y corte). CSV completos de la ejecución principal y de sensibilidad dentro de la carpeta de código. Fechas de corte verificadas al cargar, ausencia de solapamiento espacial por construcción del ajuste LOSO y del entrenamiento interno.

Fuentes de los datos: **SiAR (2026), Sistema de Información Agroclimática para el Regadío, Ministerio de Agricultura, Pesca y Alimentación (MAPA)**, https://servicio.mapa.gob.es/siarweb/; **Open-Meteo, Historical Weather API**, https://open-meteo.com/en/docs/historical-weather-api, Zippenfenig, P. (2023), *Open-Meteo.com Weather API*, Zenodo, https://doi.org/10.5281/zenodo.7970649. Fuente de las atribuciones: comunicación, referencias líneas 365, 374 y documentación de datos del repositorio. Datos usados: copias archivadas del proyecto, no nuevas consultas a los proveedores.
