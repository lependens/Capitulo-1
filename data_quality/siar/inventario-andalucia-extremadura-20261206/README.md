# Inventario de datos SIAR: Andalucía y Extremadura (2000–2025)

Corte: 6 de diciembre de 2026. Analiza los CSV de [`datos_siar_v3/`](../../../datos_siar_v3) una vez completada la recogida con SIAR Sync V3 desde el 01/01/2000 hasta el 31/12/2025: ninguna de las dos regiones tiene fechas de ese periodo pendientes de consultar. La información de las estaciones (instalación, baja, coordenadas y altitud) procede del catálogo SIAR guardado por V3 en el servidor ([copia usada](scripts/catalogo_raw.csv)).

Es un inventario de **cantidad y cobertura**, con unos pocos controles de rango. No es una validación científica de los valores.

## Resumen

| | Andalucía | Extremadura | Baleares (referencia) |
|---|---:|---:|---:|
| Estaciones con datos | 125 | 56 | 12 |
| Activas al cierre de 2025 | 102 | 41 | — |
| Días con algún dato | 886.322 | 323.963 | — |
| Días con ET0 (EtPMon) | **868.720** | **323.829** | 75.323 |
| Años-estación con ET0 | **2.378** | **887** | 206 |
| Cobertura de ET0 sobre días en servicio | 96,5 % | 97,9 % | — |
| Estaciones con al menos 10 años de ET0 | 101 | 39 | — |
| Altitud (mín. / mediana / máx.) | 1 / 145 / 1.201 m | 174 / 283 / 740 m | — |

Entre las dos regiones suman unos **3.265 años-estación de ET0, unas 16 veces los de Baleares**, con un gradiente climático mucho más amplio: costa atlántica y mediterránea, valle del Guadalquivir, interior continental extremeño y montaña de hasta 1.200 m.

Las variables que necesita Penman-Monteith (temperatura máxima y mínima, humedad media, viento y radiación) están completas en más del 98,8 % de los días con datos de las dos regiones.

## Por provincia

| Región | Provincia | Estaciones | Días con ET0 | Años-estación | Cobertura (%) |
|---|---|---:|---:|---:|---:|
| Andalucía | Almería | 13 | 92.708 | 253,8 | 98,3 |
| Andalucía | Cádiz | 12 | 78.932 | 216,1 | 97,4 |
| Andalucía | Córdoba | 11 | 86.249 | 236,1 | 96,4 |
| Andalucía | Granada | 14 | 100.873 | 276,2 | 98,3 |
| Andalucía | Huelva | 19 | 99.302 | 271,9 | **86,1** |
| Andalucía | Jaén | 21 | 154.686 | 423,5 | 98,7 |
| Andalucía | Málaga | 12 | 86.902 | 237,9 | 98,4 |
| Andalucía | Sevilla | 23 | 169.068 | 462,9 | 98,0 |
| Extremadura | Badajoz | 28 | 160.229 | 438,7 | 96,4 |
| Extremadura | Cáceres | 28 | 163.600 | 447,9 | 99,3 |

![Mapa de estaciones](mapa_estaciones.png)

![Evolución anual](evolucion_anual.png)

## Aspectos a tener en cuenta antes de usar los datos

1. **Estaciones bajo plástico de Huelva (H102, H103, H104, H106, H107; H105 parcialmente).** Son estaciones dentro de invernadero: tienen filas de datos, pero casi nunca ET0 de referencia, y H105 solo la tiene en 116 días. Explican la cobertura del 86 % de Huelva y la bajada de Andalucía en la gráfica anual. **Deben excluirse de cualquier estudio de ET0 de referencia**, porque no representan una superficie de referencia al aire libre.
2. **Estaciones de Extremadura con huecos antiguos.** BA202, BA208 y BA209 no tienen datos entre su instalación en el catálogo (1996–1997) y mayo de 2004, y se dieron de baja en 2004–2006, así que aportan poco. BA207 cubre el 74 %.
3. **Estaciones con cobertura del 75–80 %**: CO09, SE21 y CC107. Para series largas conviene revisar en qué años están sus huecos ([mapa de calor](cobertura_estacion_anio.png)).
4. **Valores extremos que hay que revisar.** Hay 121 días con ET0 > 12 mm/día, 70 de ellos en J01 (Huesa, Jaén), y 124 días con humedad > 100 %, 36 de ellos en H02 (Lepe). Son pocos frente a 1,2 millones de días, pero conviene filtrarlos o revisarlos antes de entrenar modelos.
5. **Filas sin variables**: 982 en Andalucía y 165 en Extremadura. Son días en los que SIAR devuelve un registro con todos los valores nulos; deben tratarse como ausentes.
6. Algunas estaciones son **sustituciones en el mismo sitio** (por ejemplo, BA03 → BA08 en Don Benito, CC08 → CC18 en Valdesalor o J10 → J16 en Marmolejo). En una validación que deje estaciones fuera conviene agrupar cada pareja para que una no filtre información a la otra.

## Qué permite hacer

- **Validación externa con un volumen grande**: 140 estaciones con al menos 10 años de ET0 para probar sin reentrenar los modelos de Baleares.
- **Modelos regionales con estaciones fuera del entrenamiento**: el volumen y la diversidad de altitudes y climas bastan para medir la generalización espacial con solidez.
- **Comparación con fuentes externas** (Open-Meteo, reanálisis) a escala de dos comunidades.

## Archivos

| Archivo | Contenido |
|---|---|
| `inventario_estaciones.csv` | Una fila por estación: periodo, días, cobertura, primera y última fecha, controles de rango |
| `resumen.json` | Totales por región y provincia, serie anual y controles |
| `mapa_estaciones.png`, `evolucion_anual.png`, `cobertura_estacion_anio.png` | Figuras |
| `scripts/` | `analisis.py` y `figuras.py` para regenerarlo (`python3 scripts/analisis.py <repo> <salida>`), y la copia del catálogo usada |

Criterios: el periodo de servicio de cada estación va de la fecha de instalación (o el 01/01/2000) a la de baja (o el 31/12/2025). Las fechas del catálogo están en UTC y se convierten al día local. Se cuenta un día con ET0 cuando `EtPMon` no está vacío, y un día con datos cuando al menos una variable meteorológica tiene valor.
