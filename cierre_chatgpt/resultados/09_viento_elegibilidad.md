# Encargo 9 · Viento en calma y elegibilidad en Andalucía y Extremadura

**Fecha** 17 de diciembre de 2026  
**Modelo** OpenAI GPT-6 (Codex)

## Resultados principales

- **E1.** El 5,27 % de los días con viento válido registró menos de 0,5 m/s en 2004–2025. El mínimo de FAO-56 elevaría la PM en **0,0047 mm/día** en promedio y en **0,0326 mm por semana completa**. El mayor aumento semanal fue **3,9659 mm** en CO04. En TEST, la calma alcanzó el 6,86 % y el cambio medio semanal fue **+0,0453 mm**.
- **E3.** El lector del estudio 06 admitió **18 filas prealta con PM válida** en la ventana principal, diez de CC16 y ocho de CC17, todas de octubre de 2006. **Cero filas en TEST 2020–2025**. En la ampliación 2000–2003 admitió una fila prealta adicional de H10, con PM nula.
- **E4.** En **1.123.248 filas** de los 127 CSV se encontraron **cero fechas imposibles y cero celdas con `n/d`**.

## Fuentes y comprobaciones

Cohorte cerrada de 127 estaciones SiAR (MAPA), 91 de Andalucía y 36 de Extremadura, incluida J01. Solo se abrieron los 127 CSV explícitos de `datos_siar_v3/`; todos coinciden con el SHA-256 por estación del QA del estudio 06. El commit de Capitulo-1 que registra el manifiesto es `e747fe2bfc851121c488e3c75e15e62dfffcc785`. También cotejé los identificadores Git de estos archivos con el corte publicado `e79ff8b0780a1cf459f7d3b2589c025dd9eaa16c`; coinciden los 127. En Capitulo-2 usé el corte `3d939ed854323320438f318baf6ccc799c9a7d4b`, con SHA-256 de lista, catálogo, QA y recuentos confrontados con su manifiesto. [CSV de Capitulo-1](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/datos_siar_v3) · [Segundo corte](https://github.com/lependens/Capitulo-1/commit/e79ff8b0780a1cf459f7d3b2589c025dd9eaa16c) · [Lista](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/data/estaciones_incluidas.csv) · [Manifiesto](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/data/lista.manifest.json) · [QA](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/data/qa_automatico.csv) · [SiAR (MAPA)](https://servicio.mapa.gob.es/siarweb/consultaDatos/inicio)

La fracción de calma divide los días con `VelViento < 0,5` entre los días observados con viento finito y no negativo. En 2004–2025 faltó viento utilizable en 842 filas, hubo 12 ceros válidos y ningún viento negativo. Para la PM se aplicaron la elegibilidad y la ecuación de Capitulo-1 con la latitud del catálogo redondeada a seis decimales, la altitud de catálogo en metros y el viento tratado como medido a 2 m, según la convención del estudio. Recalculé con `max(u₂, 0,5)` manteniendo las otras entradas. El signo de Δ es PM con mínimo menos PM original. [FAO-56, capítulo 3](https://www.fao.org/4/x0490e/x0490e07.htm) · [PM de Capitulo-1](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/scientific_pipeline/src/siar_science/penman_monteith.py#L66-L110) · [Elegibilidad de la PM](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/scientific_pipeline/src/siar_science/quality.py#L40-L96) · [Metadatos y referencia del 06](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/referencia.py#L42-L88)

Verifiqué los recuentos de PM válida para los **2.921 cruces estación-año de 2004–2026** hasta el 31 de octubre de 2026, incluidos los recuentos cero. Los 961.259 pares diarios de 2004–2025 incluyen los días sin calma, con Δ = 0. En TEST, el recuento de PM finita y no negativa fue 275.529 y coincidió por estación con el `n` publicado para HGB-S0 en `r0_TEST`. La comprobación de la cohorte usa recuentos por estación. En cada semana de lunes a domingo sumé los siete Δ diarios con PM calculable en ambas variantes. Se excluyeron las semanas con días ausentes, PM nula o que cruzan el límite del periodo de comparación. [Recuentos de PM](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/data/conteos_pm_validos.csv) · [Métricas por estación](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/results/metrics_by_station.csv) · [Definición de PM válida del 06](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/referencia.py#L157-L162)

## E1 · Sensibilidad al viento en calma

Los agregados de frecuencia y de impacto ponderan por día o semana, según la unidad. La mediana de la fracción de calma de las 127 estaciones es **1,79 %** en 2004–2025.

| Ámbito | Estaciones | Calma / viento válido 2004–2025 | Calma / viento válido TEST | Pares PM 2004–2025 | Δ medio diario |
| --- | --- | --- | --- | --- | --- |
| Conjunto | 127 | 50.873 / 965.292 (5,27 %) | 18.963 / 276.543 (6,86 %) | 961.259 | +0,0047 |
| Andalucía | 91 | 40.563 / 704.470 (5,76 %) | 15.478 / 197.989 (7,82 %) | 700.800 | +0,0053 |
| Extremadura | 36 | 10.310 / 260.822 (3,95 %) | 3.485 / 78.554 (4,44 %) | 260.459 | +0,0030 |

| Periodo y unidad | n | Δ medio | Media de |Δ| | Δ mínimo | Δ máximo |
| --- | --- | --- | --- | --- | --- |
| 2004–2025, todos los días PM | 961.259 | +0,0047 | +0,0047 | −0,0320 (GR11, 2021-01-07) | +0,8287 (SE19, 2022-09-11) |
| 2004–2025, días PM en calma | 50.612 | +0,0886 | +0,0887 | −0,0320 (GR11, 2021-01-07) | +0,8287 (SE19, 2022-09-11) |
| 2004–2025, semanas completas | 134.071 | +0,0326 | +0,0326 | −0,0222 (CA07, 2015-03-16) | +3,9659 (CO04, 2009-10-26) |
| TEST, todos los días PM | 275.529 | +0,0065 | +0,0065 | −0,0320 (GR11, 2021-01-07) | +0,8287 (SE19, 2022-09-11) |
| TEST, días PM en calma | 18.902 | +0,0946 | +0,0947 | −0,0320 (GR11, 2021-01-07) | +0,8287 (SE19, 2022-09-11) |
| TEST, semanas completas | 38.537 | +0,0453 | +0,0453 | −0,0185 (CC13, 2025-11-17) | +3,8362 (SE19, 2022-09-05) |

Los Δ diarios se expresan en mm/día y los semanales en mm por semana. De los 50.612 pares diarios con viento en calma, 49.943 subieron y 669 bajaron. El cambio puede ser negativo porque el viento interviene en el numerador y el denominador de la ecuación. En SE19, el máximo diario corresponde a un viento de 0,03 m/s. En CO04, la semana del 26/10 al 01/11/2009 registra **0,03 m/s de media y 0,05 m/s de máximo todos los días**. Esa repetición aconseja interpretar el máximo como sensibilidad a las lecturas registradas. En TEST, el máximo semanal fue **+3,8362 mm** en SE19. [Ecuación implementada](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/scientific_pipeline/src/siar_science/penman_monteith.py#L66-L85) · [CSV SE19](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/datos_siar_v3/SE19_datos_completos.csv) · [CSV CO04](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/datos_siar_v3/CO04_datos_completos.csv)

### Relieve y error del estudio 06

El catálogo carece de una clasificación de abrigo del anemómetro. Usé cuatro indicadores del DEM publicados por el 06 como aproximación al abrigo topográfico. Los valores bajos del TPI corresponden a una cota local inferior a la del terreno circundante. La calma es algo más frecuente en posiciones topográficas bajas (ρ de −0,16 a −0,22 en 2004–2025), con dispersión considerable. J102, la estación con más calma, tiene **TPI a 5 km de +43,1 m**. El relieve a estas escalas deja sin medir la exposición local del sensor. [Definiciones del DEM](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/terreno.py#L12-L19) · [Datos de terreno](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/data/terreno.csv)

| Indicador | ρ con calma 2004–2025 | ρ con calma TEST |
| --- | --- | --- |
| Altitud relativa en la celda de 0,1° | −0,206 | −0,222 |
| TPI a 1 km | −0,160 | −0,177 |
| TPI a 5 km | −0,216 | −0,232 |
| TPI a 20 km | −0,181 | −0,206 |

Cada correlación de Spearman usa una observación por estación. En TEST, las estaciones con más calma suelen tener mayor RMSE de **Open-Meteo crudo** (ρ = **+0,791**), también al excluir J01. La asociación con el RMSE de **HGB-S0** es pequeña (ρ = **+0,039**) y con el de la **media HGB-S0 e IDW** es prácticamente nula. El patrón es descriptivo y compara los errores publicados frente a la PM original. El efecto de cambiar la referencia sobre el error de cada modelo requeriría volver a puntuar predicciones y, para medir el efecto en el entrenamiento, reajustarlas. [Métricas por estación, `r0_TEST`](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/results/metrics_by_station.csv) · [Diagnóstico del 06](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/README.md#L195-L238)

| Método | ρ RMSE vs. calma TEST | ρ RMSE vs. Δ diario medio TEST | ρ RMSE vs. calma TEST sin J01 |
| --- | --- | --- | --- |
| HGB-S0 | 0,040 | 0,066 | 0,063 |
| Media HGB-S0 e IDW | 0,000 | 0,034 | 0,023 |
| IDW | −0,107 | −0,051 | −0,087 |
| Open-Meteo crudo | 0,791 | 0,791 | 0,829 |

Las cuatro estaciones con mayor RMSE de HGB-S0 fueron AL12, J01, J04 y GR10. En las tres primeras el cambio medio semanal fue como máximo **0,0016 mm** en 2004–2025. GR10 registró **+0,0224 mm/semana**. El umbral ofrece poca explicación para esos errores. En el otro extremo, CO02 y J08 encabezaron la calma en TEST con **62,18 %** y **60,58 %**, respectivamente. Sus RMSE de Open-Meteo crudo fueron **1,475 y 1,263 mm/día**. [Métricas del 06](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/results/metrics_by_station.csv) · [Diagnóstico publicado de AL12, J01, J04 y GR10](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/README.md#L208-L238)

| Estación | Nombre | Calma 2004–2025 | Calma TEST | Δ semanal medio (mm) | RMSE HGB-S0 TEST (mm/día) |
| --- | --- | --- | --- | --- | --- |
| AL12 | Tíjola | 0,09 % | 0,18 % | +0,0001 | 2,043 |
| J01 | Huesa | 0,00 % | 0,00 % | 0,0000 | 1,788 |
| J04 | Sabiote | 0,25 % | 0,91 % | +0,0016 | 1,224 |
| GR10 | Padul | 5,24 % | 10,45 % | +0,0224 | 1,143 |
| J102 | Villacarrillo | 73,38 % | 56,87 % | +0,7561 | 0,618 |
| J103 | Jódar | 46,58 % | 44,46 % | +0,3119 | 0,800 |
| J104 | IFAPA Centro Mengibar | 37,49 % | 40,10 % | +0,3173 | 0,496 |
| J14 | Santo Tomé | 35,22 % | 40,87 % | +0,2351 | 1,088 |
| MA101 | IFAPA Centro de Campanillas | 27,96 % | 29,20 % | +0,1122 | 0,674 |

Las cinco últimas filas de esta tabla son las de mayor calma en 2004–2025. En la tabla completa figuran todas las estaciones.

## E3 · Filas admitidas fuera del periodo oficial

Ejecuté el lector del 06 con su ventana principal (2004-01-01 a 2026-10-31) y su ampliación (2000-01-01 a 2003-12-31). Contrasté las fechas admitidas con el alta y la baja civiles del catálogo SiAR archivado por el 06. Ambos extremos se tomaron como inclusivos. El catálogo registra baja para CC106 (2025-01-23) y CC13 (2026-10-22). Ninguna de las filas admitidas es posterior a una baja registrada. [Ventanas del 06](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/referencia.py#L30-L33) · [Lector](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/tools/build_reference_from_raw.py#L87-L124) · [Catálogo](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/data/catalogo_descarga.csv) · [Conversión a fecha civil](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/catalogo.py#L84-L96)

| Estación | Ventana del 06 | Alta | Baja | Motivo | Filas admitidas | Con PM válida | Filas TEST | Fechas admitidas |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CC16 | Principal | 2006-10-19 | — | Antes del alta | 10 | 10 | 0 | 2006-10-09 a 2006-10-18 |
| CC17 | Principal | 2006-10-19 | — | Antes del alta | 8 | 8 | 0 | 2006-10-11 a 2006-10-18 |
| H10 | Ampliación | 2000-11-16 | — | Antes del alta | 1 | 0 | 0 | 2000-11-15 |

Los intervalos de la tabla son inclusivos y consecutivos. Las 18 filas de la ventana principal están en desarrollo. Al aplicar el alta, el recuento de PM válida de 2006 pasaría de **82 a 72** en CC16 y de **82 a 74** en CC17. Ese año ya quedaba por debajo de los 300 días y su exclusión no cambia el cumplimiento del umbral anual ni la inclusión de ambas estaciones. **La elegibilidad de las observaciones de TEST queda intacta.** Si se volviera a entrenar, podrían cambiar las predicciones por la retirada de filas de desarrollo. Este encargo cuantifica la diferencia al leer el CSV, sin repetir el entrenamiento. [Criterios del 06](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/config/thresholds_v6.json) · [Recuentos 2006](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/data/conteos_pm_validos.csv)

La fila de H10 de 2000-11-15 conserva las temperaturas, pero carece de humedad, viento y radiación. El lector la admite en la ampliación y la PM queda nula. [CSV H10](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/datos_siar_v3/H10_datos_completos.csv) · [Elegibilidad de la PM](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/scientific_pipeline/src/siar_science/quality.py#L60-L80)

## E4 · Fechas y literales del CSV

Validé como fecha civil ISO cada campo `Fecha` en los archivos completos (extremos observados 1999-05-26 y 2026-11-30). Examiné las 23 columnas por fila para detectar el literal `n/d` tras eliminar espacios externos y comparar sin distinguir mayúsculas. El resultado fue **0 fechas imposibles, 0 fechas sin formato ISO canónico y 0 campos `n/d`**. Tampoco aparecieron filas mal dimensionadas ni problemas reportados por el lector en sus dos ventanas. Los campos vacíos se conservaron como nulos. [Lector y tratamiento de campos](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/tools/build_reference_from_raw.py#L95-L121) · [CSV originales](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/datos_siar_v3)

## Tabla por estación

Salvo las columnas TEST y E3, el periodo es 2004–2025. El máximo absoluto conserva el signo del Δ que lo alcanza. `Días PM` y `Semanas` son los denominadores de las respectivas medias, en mm/día y mm/semana. `E3 principal` cuenta filas de 2004-01-01 a 2026-10-31 y `E3 extensión`, filas de 2000–2003. [Lista de estaciones](https://github.com/lependens/Capitulo-2/blob/3d939ed854323320438f318baf6ccc799c9a7d4b/studies/06_andalucia_extremadura/data/estaciones_incluidas.csv) · [CSV originales](https://github.com/lependens/Capitulo-1/blob/e747fe2bfc851121c488e3c75e15e62dfffcc785/datos_siar_v3)

| Estación | Calma / viento válido | Calma % | Calma TEST % | Días PM | Δ día medio | Δ día máximo abs. | Semanas | Δ semana medio | Δ semana máximo abs. | E3 principal | E3 TEST | E3 extensión |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AL01 | 163 / 8.018 | 2,03 % | 4,89 % | 7.944 | +0,0008 | +0,2049 | 1.087 | +0,0053 | +0,3197 | 0 | 0 | 0 |
| AL02 | 232 / 7.983 | 2,91 % | 3,93 % | 7.949 | +0,0015 | +0,3516 | 1.096 | +0,0106 | +1,0139 | 0 | 0 | 0 |
| AL04 | 9 / 8.015 | 0,11 % | 0,18 % | 7.939 | +0,0001 | +0,1680 | 1.105 | +0,0004 | +0,1680 | 0 | 0 | 0 |
| AL05 | 12 / 8.025 | 0,15 % | 0,55 % | 7.981 | +0,0001 | +0,2535 | 1.095 | +0,0008 | +0,3552 | 0 | 0 | 0 |
| AL06 | 21 / 8.030 | 0,26 % | 0,27 % | 7.999 | +0,0003 | +0,3943 | 1.118 | +0,0020 | +0,6824 | 0 | 0 | 0 |
| AL07 | 257 / 8.012 | 3,21 % | 1,88 % | 7.988 | +0,0016 | +0,3065 | 1.118 | +0,0109 | +1,2020 | 0 | 0 | 0 |
| AL08 | 480 / 7.323 | 6,55 % | 4,52 % | 7.245 | +0,0041 | +0,3966 | 999 | +0,0280 | +1,0675 | 0 | 0 | 0 |
| AL10 | 279 / 8.019 | 3,48 % | 0,50 % | 7.981 | +0,0013 | +0,2770 | 1.106 | +0,0087 | +0,3820 | 0 | 0 | 0 |
| AL11 | 31 / 7.966 | 0,39 % | 0,64 % | 7.946 | +0,0002 | +0,2634 | 1.106 | +0,0014 | +0,3845 | 0 | 0 | 0 |
| AL12 | 7 / 7.996 | 0,09 % | 0,18 % | 7.964 | 0,0000 | +0,0414 | 1.100 | +0,0001 | +0,0414 | 0 | 0 | 0 |
| BA01 | 33 / 8.003 | 0,41 % | 0,09 % | 7.991 | +0,0002 | +0,2273 | 1.128 | +0,0016 | +0,5543 | 0 | 0 | 0 |
| BA02 | 351 / 8.036 | 4,37 % | 6,25 % | 8.029 | +0,0027 | +0,4987 | 1.140 | +0,0189 | +1,6459 | 0 | 0 | 0 |
| BA04 | 270 / 8.031 | 3,36 % | 5,61 % | 8.010 | +0,0017 | +0,3203 | 1.130 | +0,0120 | +0,8249 | 0 | 0 | 0 |
| BA05 | 408 / 8.031 | 5,08 % | 7,34 % | 8.027 | +0,0037 | +0,5122 | 1.140 | +0,0262 | +1,3799 | 0 | 0 | 0 |
| BA06 | 190 / 8.021 | 2,37 % | 2,28 % | 8.010 | +0,0007 | +0,2179 | 1.134 | +0,0052 | +0,5924 | 0 | 0 | 0 |
| BA08 | 15 / 5.820 | 0,26 % | 0,14 % | 5.819 | +0,0001 | +0,1687 | 830 | +0,0008 | +0,3272 | 0 | 0 | 0 |
| BA09 | 7 / 5.819 | 0,12 % | 0,32 % | 5.815 | +0,0001 | +0,1515 | 826 | +0,0005 | +0,3465 | 0 | 0 | 0 |
| BA101 | 9 / 8.021 | 0,11 % | 0,32 % | 8.011 | 0,0000 | +0,0723 | 1.133 | +0,0002 | +0,0817 | 0 | 0 | 0 |
| BA102 | 1 / 7.056 | 0,01 % | 0,00 % | 7.054 | 0,0000 | +0,0163 | 1.005 | 0,0000 | +0,0163 | 0 | 0 | 0 |
| BA103 | 15 / 6.943 | 0,22 % | 0,27 % | 6.931 | 0,0000 | +0,0313 | 977 | +0,0002 | +0,0313 | 0 | 0 | 0 |
| BA104 | 0 / 6.459 | 0,00 % | 0,00 % | 6.448 | 0,0000 | 0,0000 | 909 | 0,0000 | 0,0000 | 0 | 0 | 0 |
| BA105 | 193 / 5.858 | 3,29 % | 4,01 % | 5.852 | +0,0020 | +0,4993 | 830 | +0,0137 | +0,8468 | 0 | 0 | 0 |
| BA106 | 29 / 5.145 | 0,56 % | 0,68 % | 5.135 | +0,0002 | +0,1669 | 726 | +0,0015 | +0,2680 | 0 | 0 | 0 |
| BA203 | 212 / 8.035 | 2,64 % | 5,52 % | 8.031 | +0,0012 | +0,2113 | 1.142 | +0,0082 | +0,3458 | 0 | 0 | 0 |
| BA204 | 485 / 8.033 | 6,04 % | 8,76 % | 8.026 | +0,0053 | +0,5044 | 1.140 | +0,0374 | +1,3650 | 0 | 0 | 0 |
| BA205 | 174 / 8.020 | 2,17 % | 2,51 % | 8.012 | +0,0009 | +0,1937 | 1.134 | +0,0066 | +0,5436 | 0 | 0 | 0 |
| BA206 | 14 / 8.033 | 0,17 % | 0,18 % | 8.023 | 0,0000 | +0,0968 | 1.135 | +0,0002 | +0,0968 | 0 | 0 | 0 |
| BA210 | 2.185 / 7.984 | 27,37 % | 19,48 % | 7.976 | +0,0306 | +0,5073 | 1.131 | +0,2143 | +2,4933 | 0 | 0 | 0 |
| CA01 | 59 / 7.901 | 0,75 % | 0,90 % | 7.885 | +0,0004 | +0,4139 | 1.098 | +0,0028 | +0,4488 | 0 | 0 | 0 |
| CA02 | 135 / 7.974 | 1,69 % | 4,66 % | 7.940 | +0,0006 | +0,1711 | 1.095 | +0,0039 | +0,2927 | 0 | 0 | 0 |
| CA04 | 136 / 7.870 | 1,73 % | 3,62 % | 7.846 | +0,0021 | +0,5292 | 1.094 | +0,0141 | +1,4320 | 0 | 0 | 0 |
| CA05 | 1.120 / 7.532 | 14,87 % | 7,66 % | 7.522 | +0,0107 | +0,4641 | 1.039 | +0,0753 | +1,5223 | 0 | 0 | 0 |
| CA06 | 7 / 8.007 | 0,09 % | 0,00 % | 7.987 | +0,0001 | +0,1991 | 1.118 | +0,0004 | +0,1991 | 0 | 0 | 0 |
| CA07 | 742 / 7.950 | 9,33 % | 15,65 % | 7.870 | +0,0071 | +0,4343 | 1.083 | +0,0500 | +0,9901 | 0 | 0 | 0 |
| CA101 | 315 / 7.752 | 4,06 % | 0,32 % | 7.725 | +0,0027 | +0,3111 | 1.076 | +0,0186 | +1,0109 | 0 | 0 | 0 |
| CC01 | 41 / 8.028 | 0,51 % | 0,73 % | 8.011 | +0,0002 | +0,1680 | 1.130 | +0,0011 | +0,1680 | 0 | 0 | 0 |
| CC04 | 59 / 8.029 | 0,73 % | 1,00 % | 8.018 | +0,0004 | +0,3297 | 1.133 | +0,0026 | +1,0046 | 0 | 0 | 0 |
| CC07 | 459 / 8.035 | 5,71 % | 6,02 % | 8.032 | +0,0034 | +0,2380 | 1.143 | +0,0239 | +0,8340 | 0 | 0 | 0 |
| CC09 | 33 / 8.030 | 0,41 % | 0,78 % | 8.006 | +0,0001 | +0,1203 | 1.127 | +0,0006 | +0,2388 | 0 | 0 | 0 |
| CC10 | 1.568 / 8.036 | 19,51 % | 19,98 % | 8.030 | +0,0102 | +0,5939 | 1.142 | +0,0715 | +1,7279 | 0 | 0 | 0 |
| CC101 | 396 / 7.951 | 4,98 % | 13,91 % | 7.944 | +0,0037 | +0,4674 | 1.127 | +0,0259 | +2,2183 | 0 | 0 | 0 |
| CC103 | 3 / 6.864 | 0,04 % | 0,00 % | 6.833 | 0,0000 | +0,0528 | 948 | +0,0001 | +0,0528 | 0 | 0 | 0 |
| CC104 | 40 / 6.602 | 0,61 % | 0,55 % | 6.589 | +0,0001 | +0,0633 | 929 | +0,0004 | +0,0633 | 0 | 0 | 0 |
| CC105 | 0 / 5.651 | 0,00 % | 0,00 % | 5.622 | 0,0000 | 0,0000 | 781 | 0,0000 | 0,0000 | 0 | 0 | 0 |
| CC106 | 331 / 5.041 | 6,57 % | 5,57 % | 5.036 | +0,0045 | +0,3807 | 713 | +0,0311 | +1,5745 | 0 | 0 | 0 |
| CC11 | 34 / 8.023 | 0,42 % | 0,05 % | 8.022 | +0,0002 | +0,1777 | 1.139 | +0,0015 | +0,4085 | 0 | 0 | 0 |
| CC12 | 110 / 8.026 | 1,37 % | 0,46 % | 8.010 | +0,0005 | +0,2460 | 1.127 | +0,0033 | +0,5098 | 0 | 0 | 0 |
| CC13 | 738 / 8.019 | 9,20 % | 12,96 % | 8.008 | +0,0046 | +0,4516 | 1.133 | +0,0326 | +1,0996 | 0 | 0 | 0 |
| CC14 | 699 / 8.014 | 8,72 % | 6,57 % | 7.999 | +0,0065 | +0,4558 | 1.124 | +0,0448 | +1,2393 | 0 | 0 | 0 |
| CC16 | 47 / 7.004 | 0,67 % | 1,00 % | 6.992 | +0,0001 | +0,1363 | 988 | +0,0010 | +0,1363 | 10 | 0 | 0 |
| CC17 | 31 / 7.021 | 0,44 % | 0,36 % | 7.015 | 0,0000 | +0,0214 | 996 | +0,0002 | +0,0214 | 8 | 0 | 0 |
| CC18 | 4 / 5.787 | 0,07 % | 0,18 % | 5.780 | 0,0000 | +0,0667 | 815 | +0,0002 | +0,1007 | 0 | 0 | 0 |
| CC19 | 1.126 / 5.313 | 21,19 % | 25,96 % | 5.312 | +0,0249 | +0,6112 | 757 | +0,1728 | +2,7547 | 0 | 0 | 0 |
| CO01 | 21 / 8.008 | 0,26 % | 0,87 % | 7.979 | +0,0002 | +0,2114 | 1.113 | +0,0012 | +0,4099 | 0 | 0 | 0 |
| CO02 | 1.511 / 7.243 | 20,86 % | 62,18 % | 7.227 | +0,0267 | +0,6564 | 1.016 | +0,1887 | +3,2452 | 0 | 0 | 0 |
| CO04 | 585 / 8.007 | 7,31 % | 17,38 % | 7.892 | +0,0058 | +0,7053 | 1.098 | +0,0406 | +3,9659 | 0 | 0 | 0 |
| CO05 | 16 / 7.936 | 0,20 % | 0,14 % | 7.908 | +0,0002 | +0,1990 | 1.095 | +0,0012 | +0,5257 | 0 | 0 | 0 |
| CO06 | 96 / 8.015 | 1,20 % | 1,28 % | 7.965 | +0,0009 | +0,3480 | 1.102 | +0,0058 | +1,0202 | 0 | 0 | 0 |
| CO07 | 21 / 8.014 | 0,26 % | 0,32 % | 7.961 | +0,0004 | +0,6925 | 1.108 | +0,0030 | +1,6603 | 0 | 0 | 0 |
| CO08 | 309 / 7.994 | 3,87 % | 5,84 % | 7.976 | +0,0025 | +0,4049 | 1.114 | +0,0178 | +1,9823 | 0 | 0 | 0 |
| CO09 | 209 / 6.844 | 3,05 % | 5,59 % | 6.816 | +0,0012 | +0,4162 | 956 | +0,0085 | +0,4162 | 0 | 0 | 0 |
| CO101 | 1.003 / 7.996 | 12,54 % | 14,01 % | 7.952 | +0,0074 | +0,5070 | 1.106 | +0,0519 | +2,0742 | 0 | 0 | 0 |
| CO102 | 933 / 7.064 | 13,21 % | 18,20 % | 7.048 | +0,0111 | +0,3369 | 988 | +0,0771 | +1,3356 | 0 | 0 | 0 |
| GR01 | 153 / 8.029 | 1,91 % | 4,52 % | 8.009 | +0,0009 | +0,2039 | 1.122 | +0,0064 | +0,5397 | 0 | 0 | 0 |
| GR02 | 1 / 7.943 | 0,01 % | 0,00 % | 7.889 | 0,0000 | +0,0039 | 1.094 | 0,0000 | +0,0039 | 0 | 0 | 0 |
| GR03 | 3 / 8.008 | 0,04 % | 0,09 % | 7.975 | 0,0000 | +0,2227 | 1.107 | +0,0002 | +0,2227 | 0 | 0 | 0 |
| GR05 | 0 / 7.998 | 0,00 % | 0,00 % | 7.977 | 0,0000 | 0,0000 | 1.115 | 0,0000 | 0,0000 | 0 | 0 | 0 |
| GR06 | 15 / 7.912 | 0,19 % | 0,42 % | 7.878 | 0,0000 | +0,0285 | 1.073 | +0,0001 | +0,0285 | 0 | 0 | 0 |
| GR07 | 138 / 7.950 | 1,74 % | 2,79 % | 7.929 | +0,0012 | +0,2652 | 1.102 | +0,0081 | +0,9343 | 0 | 0 | 0 |
| GR08 | 534 / 7.941 | 6,72 % | 5,96 % | 7.873 | +0,0050 | +0,5848 | 1.076 | +0,0305 | +1,9009 | 0 | 0 | 0 |
| GR10 | 420 / 8.016 | 5,24 % | 10,45 % | 7.976 | +0,0032 | +0,3877 | 1.115 | +0,0224 | +1,1453 | 0 | 0 | 0 |
| GR101 | 708 / 7.435 | 9,52 % | 6,53 % | 7.419 | +0,0093 | +0,4574 | 1.036 | +0,0626 | +2,3275 | 0 | 0 | 0 |
| GR11 | 538 / 6.677 | 8,06 % | 14,47 % | 6.629 | +0,0077 | +0,5896 | 906 | +0,0531 | +2,1441 | 0 | 0 | 0 |
| H02 | 143 / 8.008 | 1,79 % | 2,28 % | 7.984 | +0,0007 | +0,1655 | 1.108 | +0,0049 | +0,2960 | 0 | 0 | 0 |
| H03 | 104 / 8.001 | 1,30 % | 1,55 % | 7.971 | +0,0005 | +0,2305 | 1.112 | +0,0034 | +0,2846 | 0 | 0 | 0 |
| H05 | 808 / 7.971 | 10,14 % | 10,04 % | 7.935 | +0,0074 | +0,4828 | 1.115 | +0,0512 | +1,2934 | 0 | 0 | 0 |
| H06 | 172 / 8.010 | 2,15 % | 5,35 % | 7.983 | +0,0010 | +0,2572 | 1.114 | +0,0067 | +0,6845 | 0 | 0 | 0 |
| H07 | 79 / 8.025 | 0,98 % | 0,14 % | 7.893 | +0,0004 | +0,1769 | 1.089 | +0,0029 | +0,2794 | 0 | 0 | 0 |
| H08 | 20 / 8.026 | 0,25 % | 0,05 % | 7.986 | +0,0001 | +0,2780 | 1.108 | +0,0009 | +0,2780 | 0 | 0 | 0 |
| H09 | 167 / 8.004 | 2,09 % | 3,61 % | 7.961 | +0,0013 | +0,2809 | 1.091 | +0,0077 | +0,8759 | 0 | 0 | 0 |
| H10 | 337 / 7.979 | 4,22 % | 5,72 % | 7.921 | +0,0022 | +0,2801 | 1.105 | +0,0153 | +0,5207 | 0 | 0 | 1 |
| H101 | 256 / 8.012 | 3,20 % | 5,61 % | 7.985 | +0,0015 | +0,2939 | 1.112 | +0,0105 | +0,4021 | 0 | 0 | 0 |
| J01 | 0 / 7.990 | 0,00 % | 0,00 % | 7.923 | 0,0000 | 0,0000 | 1.079 | 0,0000 | 0,0000 | 0 | 0 | 0 |
| J02 | 5 / 8.026 | 0,06 % | 0,05 % | 7.989 | 0,0000 | +0,0329 | 1.113 | +0,0001 | +0,0329 | 0 | 0 | 0 |
| J03 | 4 / 8.021 | 0,05 % | 0,05 % | 7.953 | 0,0000 | +0,0039 | 1.092 | 0,0000 | +0,0039 | 0 | 0 | 0 |
| J04 | 20 / 7.976 | 0,25 % | 0,91 % | 7.884 | +0,0002 | +0,3079 | 1.064 | +0,0016 | +0,5120 | 0 | 0 | 0 |
| J05 | 774 / 8.015 | 9,66 % | 11,50 % | 7.970 | +0,0031 | +0,1861 | 1.107 | +0,0212 | +0,7642 | 0 | 0 | 0 |
| J06 | 650 / 8.022 | 8,10 % | 18,39 % | 7.979 | +0,0075 | +0,7015 | 1.100 | +0,0527 | +2,6435 | 0 | 0 | 0 |
| J07 | 0 / 7.987 | 0,00 % | 0,00 % | 7.963 | 0,0000 | 0,0000 | 1.109 | 0,0000 | 0,0000 | 0 | 0 | 0 |
| J08 | 2.120 / 7.909 | 26,80 % | 60,58 % | 7.886 | +0,0339 | +0,6254 | 1.094 | +0,2415 | +2,9359 | 0 | 0 | 0 |
| J101 | 10 / 6.882 | 0,15 % | 0,09 % | 6.857 | +0,0002 | +0,2797 | 943 | +0,0009 | +0,2711 | 0 | 0 | 0 |
| J102 | 5.228 / 7.125 | 73,38 % | 56,87 % | 7.081 | +0,1079 | +0,6928 | 981 | +0,7561 | +2,8619 | 0 | 0 | 0 |
| J103 | 3.334 / 7.158 | 46,58 % | 44,46 % | 7.141 | +0,0446 | +0,5029 | 1.003 | +0,3119 | +1,7423 | 0 | 0 | 0 |
| J104 | 2.420 / 6.455 | 37,49 % | 40,10 % | 6.428 | +0,0448 | +0,5026 | 896 | +0,3173 | +2,6016 | 0 | 0 | 0 |
| J11 | 487 / 7.939 | 6,13 % | 8,52 % | 7.864 | +0,0041 | +0,3581 | 1.074 | +0,0288 | +1,2554 | 0 | 0 | 0 |
| J12 | 688 / 7.951 | 8,65 % | 11,41 % | 7.865 | +0,0050 | +0,4363 | 1.082 | +0,0348 | +1,6507 | 0 | 0 | 0 |
| J14 | 2.816 / 7.995 | 35,22 % | 40,87 % | 7.959 | +0,0334 | +0,6555 | 1.092 | +0,2351 | +2,5329 | 0 | 0 | 0 |
| J15 | 532 / 8.000 | 6,65 % | 9,28 % | 7.947 | +0,0021 | +0,3255 | 1.091 | +0,0148 | +0,7009 | 0 | 0 | 0 |
| J16 | 107 / 5.321 | 2,01 % | 2,33 % | 5.298 | +0,0008 | +0,2076 | 739 | +0,0050 | +0,4486 | 0 | 0 | 0 |
| MA01 | 146 / 8.022 | 1,82 % | 1,96 % | 8.008 | +0,0010 | +0,3655 | 1.124 | +0,0073 | +0,6134 | 0 | 0 | 0 |
| MA02 | 16 / 7.966 | 0,20 % | 0,50 % | 7.908 | +0,0003 | +0,5819 | 1.094 | +0,0018 | +1,5888 | 0 | 0 | 0 |
| MA04 | 246 / 7.736 | 3,18 % | 8,11 % | 7.686 | +0,0020 | +0,3434 | 1.039 | +0,0138 | +0,5850 | 0 | 0 | 0 |
| MA06 | 2 / 8.017 | 0,02 % | 0,09 % | 7.904 | +0,0001 | +0,3299 | 1.088 | +0,0004 | +0,4515 | 0 | 0 | 0 |
| MA07 | 25 / 7.995 | 0,31 % | 0,60 % | 7.949 | +0,0002 | +0,1856 | 1.103 | +0,0012 | +0,5116 | 0 | 0 | 0 |
| MA08 | 87 / 7.993 | 1,09 % | 0,64 % | 7.955 | +0,0002 | +0,0884 | 1.106 | +0,0014 | +0,0884 | 0 | 0 | 0 |
| MA09 | 896 / 7.964 | 11,25 % | 6,12 % | 7.943 | +0,0064 | +0,5567 | 1.107 | +0,0437 | +1,6241 | 0 | 0 | 0 |
| MA10 | 248 / 5.406 | 4,59 % | 4,84 % | 5.396 | +0,0028 | +0,2775 | 761 | +0,0189 | +0,6682 | 0 | 0 | 0 |
| MA101 | 1.858 / 6.646 | 27,96 % | 29,20 % | 6.620 | +0,0160 | +0,6016 | 919 | +0,1122 | +2,1144 | 0 | 0 | 0 |
| SE02 | 3 / 7.972 | 0,04 % | 0,09 % | 7.946 | 0,0000 | +0,0368 | 1.106 | 0,0000 | +0,0368 | 0 | 0 | 0 |
| SE03 | 10 / 7.995 | 0,13 % | 0,00 % | 7.955 | +0,0002 | +0,5800 | 1.117 | +0,0015 | +0,5800 | 0 | 0 | 0 |
| SE05 | 16 / 7.924 | 0,20 % | 0,00 % | 7.899 | +0,0002 | +0,1874 | 1.099 | +0,0011 | +0,2017 | 0 | 0 | 0 |
| SE07 | 15 / 7.959 | 0,19 % | 0,42 % | 7.927 | +0,0001 | +0,0716 | 1.102 | +0,0003 | +0,0716 | 0 | 0 | 0 |
| SE08 | 7 / 7.986 | 0,09 % | 0,14 % | 7.953 | 0,0000 | +0,0849 | 1.110 | +0,0001 | +0,0849 | 0 | 0 | 0 |
| SE09 | 622 / 7.975 | 7,80 % | 18,39 % | 7.956 | +0,0068 | +0,5570 | 1.106 | +0,0481 | +1,8475 | 0 | 0 | 0 |
| SE10 | 761 / 8.019 | 9,49 % | 14,55 % | 7.968 | +0,0054 | +0,3542 | 1.103 | +0,0374 | +0,7861 | 0 | 0 | 0 |
| SE101 | 6 / 7.990 | 0,08 % | 0,00 % | 7.961 | +0,0001 | +0,2282 | 1.114 | +0,0006 | +0,2282 | 0 | 0 | 0 |
| SE11 | 154 / 7.949 | 1,94 % | 5,32 % | 7.897 | +0,0012 | +0,3121 | 1.090 | +0,0069 | +1,2934 | 0 | 0 | 0 |
| SE12 | 34 / 7.999 | 0,43 % | 0,91 % | 7.896 | +0,0003 | +0,2150 | 1.096 | +0,0025 | +0,3462 | 0 | 0 | 0 |
| SE13 | 1.277 / 7.752 | 16,47 % | 24,63 % | 7.708 | +0,0233 | +0,5752 | 1.071 | +0,1623 | +2,6701 | 0 | 0 | 0 |
| SE15 | 122 / 8.031 | 1,52 % | 2,24 % | 8.016 | +0,0006 | +0,3208 | 1.129 | +0,0045 | +0,7029 | 0 | 0 | 0 |
| SE16 | 20 / 8.028 | 0,25 % | 0,87 % | 7.978 | +0,0001 | +0,1494 | 1.113 | +0,0010 | +0,4033 | 0 | 0 | 0 |
| SE17 | 374 / 7.885 | 4,74 % | 12,91 % | 7.869 | +0,0026 | +0,6574 | 1.092 | +0,0175 | +0,7776 | 0 | 0 | 0 |
| SE18 | 137 / 8.031 | 1,71 % | 5,61 % | 8.021 | +0,0018 | +0,4197 | 1.132 | +0,0124 | +1,3965 | 0 | 0 | 0 |
| SE19 | 754 / 7.300 | 10,33 % | 23,81 % | 7.267 | +0,0086 | +0,8287 | 1.018 | +0,0598 | +3,8362 | 0 | 0 | 0 |
| SE20 | 41 / 7.740 | 0,53 % | 0,00 % | 7.701 | +0,0015 | +0,6706 | 1.057 | +0,0097 | +2,6521 | 0 | 0 | 0 |
| SE21 | 4 / 6.642 | 0,06 % | 0,14 % | 6.617 | 0,0000 | +0,0400 | 915 | +0,0001 | +0,0400 | 0 | 0 | 0 |
| SE22 | 182 / 5.337 | 3,41 % | 6,39 % | 5.301 | +0,0014 | +0,2057 | 730 | +0,0090 | +0,3125 | 0 | 0 | 0 |
