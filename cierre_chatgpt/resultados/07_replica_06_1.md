# Encargo 7 · Réplica independiente del estudio 06.1

**Fecha** 17 de diciembre de 2026  
**Modelo** GPT-6 (Codex)

**Sí, se sostienen las cifras del 06.1.** Los cinco MAE y los tres contrastes se reproducen. H61.1 conserva su solidez, H61.2 conserva la equivalencia y H61.3 sigue siendo sensible a la unidad de remuestreo.

## 1. MAE de la suma semanal en TEST

Reconstruí la cohorte `r=0` del 06 a partir del CSV de predicciones y su regla de elegibilidad. Obtuve 275.529 días de 127 estaciones. Tras excluir J01 quedaron **273.376 pares estación–día de 126 estaciones, 38.242 semanas completas y 754 bloques estación–año**. Comprobé la unicidad de la clave estación–fecha y la disponibilidad simultánea de los cuatro modelos del 06.1 en toda la cohorte. La primera y última semana de cada año solo se incluyeron si los siete días entraban en TEST y estaban presentes en la cohorte. Las semanas que cruzan el 31 de diciembre se asignaron al año de su lunes. La ET₀ semanal de referencia media fue **24,568490 mm**. [Regla de cohorte del 06](https://github.com/lependens/Capitulo-2/blob/main/studies/06_andalucia_extremadura/run.py#L523-L535) · [Decisiones E1–E5 y resultados del 06.1](https://github.com/lependens/Capitulo-2/blob/f317b9d46a3b03a172ace1903fe2e0f5dee4d737/studies/06_1_limpieza_hgb/README.md).

| Método | Publicado, README | Publicado, tabla con 6 decimales | Replicado | Diferencia frente a la tabla (pp) |
|---|---:|---:|---:|---:|
| M\* (B6, sin altitud) | 8,8 % | 8,812113 % | 8,812113 % | 0,000000 |
| Open-Meteo × AHC, pool limpio | 9,8 % | 9,774958 % | 9,774958 % | 0,000000 |
| IDW, pool limpio | 9,1 % | 9,149813 % | 9,149813 % | 0,000000 |
| 0,5·M\* + 0,5·IDW, pool limpio | 8,6 % | 8,563434 % | 8,563434 % | 0,000000 |
| Media del 06 | 8,9 % | 8,934209 % | 8,934209 % | 0,000000 |

Comparé los valores publicados a seis decimales y confirmé el redondeo del README. La diferencia máxima frente a las cifras del README es de **0,049813 pp**, en la IDW. [Métricas publicadas](https://github.com/lependens/Capitulo-2/blob/f317b9d46a3b03a172ace1903fe2e0f5dee4d737/studies/06_1_limpieza_hgb/results/metrics.csv) · [Resultados publicados con precisión completa](https://github.com/lependens/Capitulo-2/blob/f317b9d46a3b03a172ace1903fe2e0f5dee4d737/studies/06_1_limpieza_hgb/results/interpretation.json).

### Cálculo

Usé las predicciones diarias de B6 de `celdas_061.zip`, la PM FAO-56 de referencia con su precisión original y la `media` del CSV del 06. Reconstruí la IDW del 06.1 con la PM válida del mismo día, distancia de círculo máximo, potencia 2 y exclusión de J01 y de la estación evaluada. Para OM × AHC ajusté por separado, en cada estación donante y mes, el coeficiente por el origen `Σ(OM·PM) / Σ(OM²)` en 2004–2019. Apliqué a Open-Meteo la media aritmética de los coeficientes de las donantes del fold. Como control, reconstruí AHC e IDW con el pool del 06 y cotejé también la media histórica `0,5·HGB-S0 + 0,5·IDW₀₆`. Las tres diferencias máximas fueron de **0,000005 mm/día**, coherentes con los cinco decimales del CSV. La media del 06 conserva su pool histórico. [Definición de IDW](https://github.com/lependens/Capitulo-2/blob/main/studies/03_1_2_loso_sensor_red/network.py#L25-L62) · [Definición de AHC](https://github.com/lependens/Capitulo-2/blob/main/studies/03_2_loso_openmeteo_ml/loso_common.py#L160-L187) · [Comparadores del 06.1](https://github.com/lependens/Capitulo-2/blob/f317b9d46a3b03a172ace1903fe2e0f5dee4d737/studies/06_1_limpieza_hgb/informe.py#L107-L130).

Para cada método sumé las siete ET₀ diarias de la predicción y de la referencia por separado. Calculé el valor absoluto de la diferencia entre ambas sumas y dividí el MAE de todas las semanas-estación por la media de la suma semanal de referencia. Equivalentemente, `MAE (%) = 100 × Σ|predicción semanal − PM semanal| / Σ PM semanal`. Cada semana-estación aporta una observación. [Definición publicada del estimando](https://github.com/lependens/Capitulo-2/blob/main/studies/06_andalucia_extremadura/run.py#L937-L955).

## 2. Contrastes H61.1–H61.3

Programé un bootstrap pareado por bloques estación–año con **2.000 réplicas** y semilla `20261126`. Cada réplica extrae 754 bloques con reemplazo. Ambos métodos y la PM de referencia comparten la misma muestra. Recalculé el denominador en cada réplica y tomé los percentiles 2,5 y 97,5. Repliqué también la sensibilidad jerárquica mediante remuestreo de estaciones y, dentro de cada estación seleccionada, de sus bloques anuales.

| Hipótesis (A − B) | Δ publicado (pp) | Δ replicado (pp) | Diferencia (pp) | IC95 de bloques publicado (pp) | IC95 de bloques replicado (pp) | IC95 jerárquico replicado (pp) |
|---|---:|---:|---:|---|---|---|
| H61.1 M\* − OM × AHC | −0,962845 | −0,962845 | 0,000000 | [−1,125857, −0,796246] | [−1,120343, −0,800398] | [−1,333256, −0,589316] |
| H61.2 M\* − IDW | −0,337699 | −0,337699 | 0,000000 | [−0,567597, −0,095884] | [−0,563955, −0,104679] | [−0,876572, +0,137300] |
| H61.3 media\* − media del 06 | −0,370775 | −0,370775 | 0,000000 | [−0,594781, −0,158774] | [−0,588490, −0,159673] | [−0,880941, +0,144024] |

Los extremos de los IC95 de bloques difieren como máximo **0,006292 pp**. La réplica de la tabla ordena por la pareja `(estación, año)` y el estudio ordena las cadenas `estación_año`. El orden asigna de forma distinta los índices de la misma secuencia aleatoria a los bloques con códigos de longitud variable. Al repetir mi cálculo con el orden publicado, los seis extremos del IC95 coincidieron con diferencias inferiores a **10⁻¹² pp**. Los IC95 jerárquicos también coincidieron a esa precisión. Ninguna discrepancia supera 0,1 pp. [IC y veredictos publicados](https://github.com/lependens/Capitulo-2/blob/f317b9d46a3b03a172ace1903fe2e0f5dee4d737/studies/06_1_limpieza_hgb/results/interpretation.json) · [Orden publicado de los bloques](https://github.com/lependens/Capitulo-2/blob/f317b9d46a3b03a172ace1903fe2e0f5dee4d737/studies/06_1_limpieza_hgb/informe.py#L45-L64).

- **H61.1:** el límite superior es negativo en ambos IC95. La ventaja de M\* sobre OM × AHC es sólida según la regla del estudio.
- **H61.2:** el IC95 de bloques queda por debajo de cero. El IC90 de bloques **[−0,5311, −0,1454]** y el jerárquico **[−0,7825, +0,0745]** quedan dentro de ±5 pp. Con la estación como unidad, el resultado respalda la equivalencia y el IC95 incluye cero.
- **H61.3:** la media nueva mejora en el IC95 de bloques. El IC95 jerárquico incluye cero, por lo que la regla conserva la media del 06.

## 3. Separación de estaciones y años

**LOSO.** Inspeccioné las **508 celdas `r=0` de 06.1** (127 estaciones × cuatro modelos, incluido el informativo de J01) y las **127 celdas `r=0` de HGB-S0 del 06** que sustentan el comparador histórico. Reconstruí el conjunto de estaciones donantes de cada fold, excluí la estación etiquetada como `test` y contrasté el número de filas y de estaciones de entrenamiento con cada cabecera. Los 635 registros coincidieron. Crucé también las predicciones HGB-S0 de las celdas con el CSV en la cohorte principal, con una diferencia máxima de 0,000005 mm/día. Los comparadores que reconstruí directamente excluyeron a la estación objetivo en cada operación. La implementación versionada incluye la misma exclusión por código de estación y comprueba su ausencia justo antes de `fit`. Los archivos de predicción registran conteos y estación evaluada. La pertenencia de las filas en cada ejecución histórica se infiere de esos controles y del código auditado. [Folds y ajuste del 06.1](https://github.com/lependens/Capitulo-2/blob/f317b9d46a3b03a172ace1903fe2e0f5dee4d737/studies/06_1_limpieza_hgb/run061.py#L216-L254) · [Folds del 06](https://github.com/lependens/Capitulo-2/blob/main/studies/06_andalucia_extremadura/run.py#L293-L301) · [Ajuste del 06](https://github.com/lependens/Capitulo-2/blob/main/studies/06_andalucia_extremadura/run.py#L414-L441).

**Selección de M\*.** El código versionado limita el ajuste a `DEV`, arranca B5 y B6 en 2017, valida en 2017–2019 y aborta la selección si el panel contiene fechas posteriores a 2019. La selección reserva grupos enteros de estaciones. Reconstruí los tamaños de las **35 combinaciones candidato–grupo** con las fechas y los grupos declarados. En las 35 coincidieron las filas de ajuste y validación y el número de estaciones donantes. El JSON del ZIP y el JSON versionado son idénticos byte a byte. A partir de la tabla por estación obtuve **8,690180 %** para B6 y **9,102710 %** para B3, el segundo, a **0,412530 pp**, fuera de la tolerancia de 0,2 pp. El registro de selección se incorporó en el PR #185, antes del informe TEST del PR #187. El 06 ya había estudiado 2020–2025 y sus observaciones motivaron los candidatos del 06.1. La separación temporal verificada se refiere a la elección formal entre esos candidatos. [Código de selección](https://github.com/lependens/Capitulo-2/blob/600b99263050c62107818e7b5c0d3c9993ea4468/studies/06_1_limpieza_hgb/run061.py) · [Registro de selección](https://github.com/lependens/Capitulo-2/blob/600b99263050c62107818e7b5c0d3c9993ea4468/studies/06_1_limpieza_hgb/results/seleccion_061.json) · [Puntuaciones por estación](https://github.com/lependens/Capitulo-2/blob/600b99263050c62107818e7b5c0d3c9993ea4468/studies/06_1_limpieza_hgb/results/seleccion_061_por_estacion.csv) · [PR #185](https://github.com/lependens/Capitulo-2/pull/185) · [PR #187](https://github.com/lependens/Capitulo-2/pull/187).

**Reajustes independientes de B6.** Repetí desde los datos diarios los cinco ajustes de selección con scikit-learn 1.9.1. El resultado sobre **136.933 días** fue **8,690182897232056 %**, frente al **8,690182897232060 %** publicado. El residuo máximo por estación fue **0,0000497 pp**, dentro del redondeo de la tabla a cuatro decimales. Reajusté también los folds de TEST de **AL12** y **BA210**, una estación andaluza y una extremeña. Excluí cada estación de su ajuste y reproduje las **4.369 predicciones** de la cohorte entre ambas, con una diferencia máxima de **0,000000500 mm/día**, dentro del redondeo de las celdas a seis decimales. El reajuste directo de TEST cubrió esas dos estaciones. Las demás se auditaron con las celdas, los conteos de filas y el código, según el control LOSO anterior. [Ficha y entradas del B6](https://github.com/lependens/Capitulo-2/blob/f317b9d46a3b03a172ace1903fe2e0f5dee4d737/studies/06_1_limpieza_hgb/modelo/ficha.json).

## 4. Integridad y procedencia

| Fuente | Verificación SHA256 |
|---|---|
| `lista.manifest.json` del 06 | 9/9. Cinco CSV versionados y cuatro CSV de la release hasheados tras descomprimir, incluidos los dos de 2000–2003. |
| `limpieza.manifest.json` del 06.1 | 2/2. Coinciden `limpieza.csv` y `excluidas.csv`. |
| `predictions.csv.gz` | Coincide con GitHub. `dd56f32270387f8d1736a4562bc83a79ef52b8df70089a44731c191a6c473bd4` |
| `celdas_06.zip` | Coincide con GitHub. `7792b11c243acab7dab3a1118036f694ca94425399320533aa416e21ac452d4a` |
| `celdas_061.zip` | `4e68821f7150e4d27471d7fe5e947978c51ecd34736fa568020832c38cd4d0a1`. Coincide con el prefijo y sufijo publicados y con la descarga independiente del mismo ZIP en Windows. |
| `openmeteo_archive.csv.gz` consolidado | `caadede62c0a440968ec097e59ed044952dbff5c3bc6ef983e1fc2299fcd7b5a`. La copia usada coincide con el objeto Git del commit `9b39ee72a86fd420db04299c50ed30d4b5530ac1`. |

El SHA del CSV descomprimido de referencia fue `7323eb39af9938abb5afef61dba0671e6ddb7bde0dac0f1ad3430fe4b4af7505`. El de las entradas SiAR fue `15ccc2a559bb1af6504b43cee331942ae5ab0678c3cd312f93f81464ef6a1e87`. Verifiqué también sus `.gz` frente a los digests de la release. El alcance corresponde a los datos preparados y a las predicciones consumidas por la réplica. Los tarballs de crudos meteorológicos y los mosaicos de terreno quedan fuera de este cotejo. [Manifiesto del 06](https://github.com/lependens/Capitulo-2/blob/main/studies/06_andalucia_extremadura/data/lista.manifest.json) · [Manifiesto de limpieza](https://github.com/lependens/Capitulo-2/blob/main/studies/06_1_limpieza_hgb/data/limpieza.manifest.json) · [Release datos-06](https://github.com/lependens/Capitulo-2/releases/tag/datos-06) · [ZIP del 06.1](https://github.com/lependens/Capitulo-2/blob/f317b9d46a3b03a172ace1903fe2e0f5dee4d737/studies/06_1_limpieza_hgb/results/celdas_061.zip).

Datos de referencia de [SiAR, Ministerio de Agricultura, Pesca y Alimentación](https://www.mapa.gob.es/es/desarrollo-rural/temas/gestion-sostenible-regadios/sistema-informacion-agroclimatica-regadio/). Datos de rejilla de [Open-Meteo, Patrick Zippenfenig, DOI 10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649).

## 5. Código de la métrica y del bootstrap principal

El núcleo ejecutado se muestra abajo. `cohort` es la tabla diaria común verificada, con una fila única por estación y fecha y las columnas `pm`, `M*`, `AHC`, `IDW`, `media*` y `media06`. Ejecuté el script `replica_061.py` en el directorio temporal `/tmp/replica061.v9pufx8O` del servidor y guardé allí `resultado.log`. El SHA256 del script es `fb4e1a3122cf7d6727cb9ce2ae58a2d2c39f7ce5ed8809bb71a76c310bd65fc9`. Usé NumPy 2.5.3, pandas 3.0.5 y scikit-learn 1.9.1. El script calcula los comparadores, las métricas y los intervalos a partir de sus definiciones con código propio.

```python
import numpy as np
import pandas as pd

methods = ['M*', 'AHC', 'IDW', 'media*', 'media06']
pairs = [(0, 1), (0, 2), (3, 4)]
assert not cohort.duplicated(['station_code', 'date']).any()
assert np.isfinite(cohort[['pm'] + methods]).all(axis=None)

dates = pd.to_datetime(cohort.date)
monday = dates - pd.to_timedelta(dates.dt.weekday, unit='D')
calendar = cohort.assign(monday=monday).groupby(['station_code', 'monday'])
weeks = calendar[['pm'] + methods].sum().loc[calendar.size().eq(7)]
losses = weeks[methods].sub(weeks.pm, axis=0).abs()
weekly = pd.concat([weeks.pm, losses], axis=1)
totals = weekly.sum().to_numpy()
mae_pct = 100 * totals[1:] / totals[0]

year = weekly.index.get_level_values('monday').year
blocks = weekly.groupby(['station_code', year], sort=True).sum().to_numpy()
rng = np.random.default_rng(20261126)
draws = rng.integers(len(blocks), size=(2000, len(blocks)))
sample_totals = np.array([
    np.bincount(draw, minlength=len(blocks)) @ blocks for draw in draws
])
sample_pct = 100 * sample_totals[:, 1:] / sample_totals[:, [0]]
for a, b in pairs:
    delta = mae_pct[a] - mae_pct[b]
    ic95 = np.quantile(sample_pct[:, a] - sample_pct[:, b], [0.025, 0.975])
    print(delta, ic95)
```
