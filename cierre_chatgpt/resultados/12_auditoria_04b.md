**¿Invalida algo lo ya capturado? NO hay evidencia de invalidación de los RAW Open-Meteo examinados; SÍ hay defectos reproducibles de tratamiento de fechas, selección de capturas y comparadores que impedirían certificar el veredicto si se reutiliza el código actual sin resolverlos. No equivale a certificar toda la fase B.**

Fecha: 2026-12-30 (Europe/Madrid). Modelo: ChatGPT GPT-6.2. Encargo 12, auditoría independiente, no veredicto.

# 12 — Auditoría de previsión ET0, estudio 04 fase B

## Alcance, fuentes y límites

Corte inmutable leído: [Capitulo-2 aad7fddfaa7117d4c870d7d0d3c7a140a2bf7613](https://github.com/lependens/Capitulo-2/tree/aad7fddfaa7117d4c870d7d0d3c7a140a2bf7613). Todas las rutas y líneas de este informe se refieren a ese commit, salvo que se indique lo contrario. Se leyeron los tres JSON de criterios, README, CAPTURAS, scripts de fase B, sus dependencias y tests, y el código exploratorio de fase A para distinguir qué se puede reutilizar. No se ejecutó el seguimiento, ni la evaluación, ni se consultaron sus resultados posteriores al corte. No se cruzó ninguna previsión real con la PM de fechas posteriores al 08-12-2026; las capturas posteriores se inspeccionaron exclusivamente en estructura, procedencia, calendario, unidades y hashes, no habilidad. Los ensayos de errores y predicciones son sintéticos. No se ejecutaron capturadores, consultas a APIs meteorológicas ni reentrenamientos. Capitulo-2 solo lectura, informe único en Capitulo-1.

Fuentes externas oficiales (consultadas 30-12-2026):
- [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api): offsets de plazo por hora válida (24 h por día de horizonte); distingue esta serie de una pasada individual.
- [Open-Meteo Weather Forecast API](https://open-meteo.com/en/docs): unidades, corrección de elevación, agregaciones diarias y uso del offset fijo de la consulta para las fechas ISO, sin aplicar cambios DST dentro del rango.
- [SiAR — Ministerio de Agricultura, Pesca y Alimentación](https://servicio.mapa.gob.es/siarweb/) y [descripción de la red](https://servicio.mapa.gob.es/siarweb/masInformacion): observaciones agroclimáticas para cálculo de ET0 Penman-Monteith. PM_FAO56_V1 es referencia calculada, no medición instrumental directa; EtPMon de SiAR es otra referencia calculada. Datos de previsión Open-Meteo, observaciones SiAR (MAPA).

## 1. Hallazgos ordenados por gravedad

| ID | Gravedad | Estado | Hallazgo y efecto |
|---|---|---|---|
| A1 | Alta | Error reproducido, no observado en las capturas OM del corte | UTC en vez de fecha civil para emisión, deduplicación y L; una captura nocturna cae en otro día y puede ocultar la captura correcta o perderla. No se debe concluir que una captura existente esté invalidada. |
| A2 | Alta | Diferencia comprobada de definición, impacto no medido | Previous runs usa offset de la consulta (UTC+1 en los RAW históricos de diciembre); forecast consultado en verano usará potencialmente UTC+2; ECMWF usa día civil DST real. No son exactamente el mismo intervalo físico en verano. |
| A3 | Alta | Error reproducido en ECMWF | Una primera captura que devuelve cero días se marca vista y descarta una posterior completa. Puede perder emisiones válidas pese a v4.2. |
| A4 | Alta | Riesgo operativo, no medido | PERS_Dm1 debe estar disponible a la hora real de emisión; tomar PM consolidada posteriormente puede hacer optimista al rival. No hay evaluador B que imponga esa disponibilidad. |
| A5 | Alta | Bloqueo de reproducibilidad parcial | Los binarios LOSO no están versionados. Los finales sí; no sirven para evaluar LOSO. El entrenamiento/regeneración actual puede reescribir el manifiesto esperado. |
| A6 | Alta | Error reproducido si se reutiliza función A | weekly de fase A admite siete filas aunque haya L duplicado y otro ausente, y suma NaN como si el día faltante no contribuyera. Bootstrap disponible es diario RMSE, no MAE semanal. No es fallo de un evaluador B (aún no existe). |
| M1 | Media | Reproducido / defensas ausentes | parse_previous_runs acepta día de una hora; parse_response acepta HR/viento parciales; vector comprueba finitud, no cobertura, rango ni unidades. No se encontró día con n_hours distinto de 24 en la tabla de entrenamiento. |
| M2 | Media | Error de horizonte si se interpretase como confirmación | Seguimiento L0..6, finales que vieron la estación y verdad mixta: descriptivo, no P4. Riesgo de reutilizar su salida como veredicto. |
| M3 | Media | Error de robustez por lectura estática | seguimiento divide por suma real cero; referencia por defecto excluye archivos reference_2027*.csv; acepta EtPMon intradiaria o revisada sin corte de disponibilidad. |
| M4 | Media | Integración pendiente | ECMWF tiene nombres de dos columnas distintos, no existe adaptación confirmatoria revisable; L0 completo no existe para 00z local. P4_5 primario solo L1..7. |
| M5 | Media | Protocolo incompleto | Fechas de borde, cohorte común de comparadores, vacíos prolongados, bloques y elección del rival oficial, criterio de ciclo meteorológico. Detalle §6. |

La gravedad se refiere a la posibilidad de comprometer la interpretación o cobertura del estudio, no al tamaño de un error real desconocido. A1–A3 no justifican descartar RAW conservados.

## 2. Alineación temporal: del horizonte nominal a la fecha

Reglas efectivas: v4 líneas 5–20, 36–50, 67–70; v4.1 líneas 8–29 y 32–37; v4.2 líneas 7–20. Entrenamiento hasta fecha objetivo 2026-10-31, prueba por fecha objetivo 2026-12-09–2027-11-30; emisión OM primera captura del día local; ECMWF pasada 00z, aunque se recupere posteriormente y satisfaga la prueba de réplica. Primaria suma L1..7; informativa semana civil L0..6 (lunes), L0..4 (miércoles), L0..2 (viernes), días anteriores con S0 y captura L=-1. No confundir ambas semanas. 

| L | Entrenamiento: fecha válida T | Servicio: emisión civil D |
|---|---|---|
| 0 | T, sin sufijo; previsión de plazo ~0 | D (incluye horas ya transcurridas) |
| 1 | T, _previous_day1 (24 h por hora válida) | D+1 |
| 2 | T, _previous_day2 (48 h) | D+2 |
| 3 | T, _previous_day3 (72 h) | D+3 |
| 4 | T, _previous_day4 (96 h) | D+4 |
| 5 | T, _previous_day5 (120 h) | D+5 |
| 6 | T, _previous_day6 (144 h) | D+6 |
| 7 | T, _previous_day7 (168 h) | D+7 |

Fuente: normalize.py:114–161; entrenar.py:64–87; run.py:80–93; prevision04.py:73–122; documentación del proveedor. En entrenamiento T es el día objetivo agrupado; D=T-L solo sería una emisión nominal, no el instante de una pasada única. A las 00:00 y 23:00 del mismo día válido, _previous_day1 corresponde a previsiones de distinta hora precedente. El servicio D+1 no da un plazo fijo de 24 horas desde la captura; depende de la hora de consulta, disponibilidad y ciclo del modelo. Esto es una diferencia prevista (v4:54; README:170), no fuga de referencia en el entrenamiento de B. No se conoce el instante efectivo de inicialización de best_match por cada horizonte en el JSON diario.

### Diez trazas RAW → manifiesto → horizonte → CSV

Selección deliberada de IB01, incluye inicio, captura tardía, primer día con HR/viento, inicio de prueba, lunes, cambio de año. Las fechas posteriores al corte se usan solo como metadatos de alineación, no como prueba de habilidad. Todos los nombres son relativos a data/raw/forecast/IB01/, todos de 2026 salvo enero indicado. Cada celda L corresponde a una fecha diaria real en el array daily.time (no a una predicción de valor). Columna hora civil obtenida convirtiendo fetched_at_utc mediante ZoneInfo. Para cada captura se comprobó hash del cuerpo descomprimido vs manifiesto, y existencia/coincidencia de lead_days en data/processed/openmeteo_forecast.csv (clave estación, tag, fecha prevista, fetched_at_utc). 

| Archivo .json.gz (sin extensión) | UTC → local | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-26__20261126T002103Z | 00:21:03 → 01:21:03 | 26/11 | 27/11 | 28/11 | 29/11 | 30/11 | 01/12 | 02/12 | 03/12 |
| 2026-11-27__20261127T135750Z | 13:57:50 → 14:57:50 | 27/11 | 28/11 | 29/11 | 30/11 | 01/12 | 02/12 | 03/12 | 04/12 |
| 2026-12-01__20261201T224650Z | 22:46:50 → 23:46:50 | 01/12 | 02/12 | 03/12 | 04/12 | 05/12 | 06/12 | 07/12 | 08/12 |
| 2026-12-03__20261203T035726Z | 03:57:26 → 04:57:26 | 03/12 | 04/12 | 05/12 | 06/12 | 07/12 | 08/12 | 09/12 | 10/12 |
| 2026-12-07__20261207T153748Z | 15:37:48 → 16:37:48 | 07/12 | 08/12 | 09/12 | 10/12 | 11/12 | 12/12 | 13/12 | 14/12 |
| 2026-12-08__20261208T153900Z | 15:39:00 → 16:39:00 | 08/12 | 09/12 | 10/12 | 11/12 | 12/12 | 13/12 | 14/12 | 15/12 |
| 2026-12-09__20261209T180003Z | 18:00:03 → 19:00:03 | 09/12 | 10/12 | 11/12 | 12/12 | 13/12 | 14/12 | 15/12 | 16/12 |
| 2026-12-14__20261214T210508Z | 21:05:08 → 22:05:08 | 14/12 | 15/12 | 16/12 | 17/12 | 18/12 | 19/12 | 20/12 | 21/12 |
| 2026-12-16__20261216T002934Z | 00:29:34 → 01:29:34 | 16/12 | 17/12 | 18/12 | 19/12 | 20/12 | 21/12 | 22/12 | 23/12 |
| 2026-12-29__20261229T123842Z | 12:38:42 → 13:38:42 | 29/12 | 30/12 | 31/12 | 01/01/27 | 02/01/27 | 03/01/27 | 04/01/27 | 05/01/27 |

Cada array empieza D-1 y termina D+15, contiene L0..7, timezone Europe/Madrid y offset 3600 s. Primeras cinco filas de la tabla no tienen rh_hours en L0; las cinco restantes tienen 24, conforme a incorporación de HR/viento el día 8. Ejemplo manual: captura 08-12 a 15:39Z = 16:39 civil; daily.time comienza 07-12, índice 0=L-1, índice 1=08-12 L0, índice 2=09-12 L1, índice 8=15-12 L7. normalize.py:98–108 usa tag y diferencia de fechas; CSV reproduce esa cadena. La selección de captura del servicio (prevision04.py:113–122) escoge el mínimo fetched_at_utc por estación dentro de issue_date. No certifica hora meteorológica de inicialización.

Control exhaustivo estructural OM: 288 entradas forecast del manifiesto, 288 hashes correctos, 288 offsets 3600, cero tag distinto de fecha Madrid; 4896 filas derivadas daily.time, 4896 claves únicas en CSV y cero diferencias de L o faltas de clave. No se leyó referencia real de esos días. Código reproducible (§7).

### A1: error de medianoche, demostración

cli.py:86–100 fija now una vez al inicio, usa fecha UTC como tag y omite la estación si ya existe ese tag; store.py:27–31 y 34–56 conserva fecha recibida y la misma hora de inicio para todas las estaciones. normalize.py:91–108 vuelve a usar directamente tag. prevision04.py:117–122 filtra por esa fecha y no por fecha civil. v4.1:19 exige día local.

Caso sintético 2025-07-01 22:30Z = 2025-07-02 00:30 Madrid. JSON con daily.time=["2025-07-02"]; save_raw con tag "2025-07-01"; build_forecast devuelve issue_date 01-07, lead_days=1 en vez de 0. Si ya hay otra captura con tag 01-07, el capturador ni intenta la nueva primera del 02-07. Además un lote que atraviese medianoche guarda la hora de inicio para todas las estaciones, así que no puede demostrar la hora real de cada petición y de respuesta. El cron actual tiene seis intentos en horas 4,7,10,13,16,19 UTC (.github/workflows/daily_forecast.yml:8–11); retrasos pueden sobrepasar medianoche. Hoy no se observa el caso en las 288 filas del manifiesto; en el futuro sí es posible. Una pérdida por deduplicación no puede reconstruirse como forecast histórico equivalente; el RAW existente con timestamp correcto sí admite relectura. 

## 3. Equivalencia de variables y día físico

| Columna HGB | Previous runs | Captura diaria OM | ECMWF propia |
|---|---|---|---|
| et0_om_mm | suma horarios mm | daily.et0_fao_evapotranspiration mm | et0_pm_mm, PM diaria propia, distinta formulación de agregación |
| tmax_c/tmin_c | extremos de temperature_2m °C por día | daily.temperature_2m_max/min °C | extremos de T instantánea, K−273,15 |
| shortwave_sum_mj_m2 | suma shortwave_radiation W/m² ×0,0036 | daily.shortwave_radiation_sum MJ/m² | rs_mj_m2, diferencia acumulada J/m² ÷10^6 |
| wind10_mean_ms | media horaria m/s | media de hourly.wind_speed_10m m/s | media de módulos de viento a 10 m m/s |
| wind10_max_ms | máximo horario m/s | daily.wind_speed_10m_max m/s | máximo de pasos m/s |
| rh_mean_pct, rh_max_pct, rh_min_pct | media, máximo, mínimo horarios % | mismos estadísticos horarios % | HR desde T,Td en los pasos, % |
| doy_sin, doy_cos, Ra, altitude_m | calendario objetivo, latitud y altitud de catálogo | mismo cálculo y catálogo | requiere mismo calendario y metadatos explícitos |

Fuentes: client.py:12–27, 64–86, 90–114; normalize.py:35–73, 114–147; ecmwf_daily.py:77–115; pm.py:13,30–45; entrenar.py:52,64–77; prevision04.py:33–34,63–89. No hay error de factor 3,6, MJ/J, HR fracción/procentaje ni viento 2/10 m en el código examinado de OM. No confundir u2_ms de ECMWF (para PM, factor FAO-56) con wind10_mean_ms, que es entrada del HGB. ECMWF interpola cuatro vecinos por IDW y no corrige altitud meteorológica (ecmwf_daily.py:4–5,37–60); OM solicita downscaling a elevación de estación. v4.1:33 anticipa diferencias 3/6 h, pero distintas bases de ET0 y altitud también importan. La equivalencia de métodos sin adaptación no se demuestra.

Comprobado en los RAW: 27 previous_runs, 27 previous_runs_ifs025, 288 forecast con hash válido, timezone Europe/Madrid, petición wind_speed_unit=ms y elevación de respuesta=petición=catálogo. Ejemplos con unidades reales: IB01/2026-01-01_2026-11-30__20261207T224348Z.json.gz (best_match) y __20261207T231259Z.json.gz (IFS025), y forecast IB01/2026-12-08__20261208T153900Z.json.gz; todos elevación 120 m (config/stations.csv:2). Unidades del JSON horario previo: ET0 mm, temperatura °C, HR %, viento m/s, radiación W/m², precip mm; daily de forecast: ET0 mm, Tmax/Tmin °C, Rs MJ/m², max viento m/s; hourly HR % y viento m/s. Sumas de valores horarios redondeados pueden no coincidir exactamente con agregados internos diarios del proveedor; no se ha probado igualdad numérica de las dos API para la misma pasada (por definición no ofrecen la misma pasada). Las conversiones son correctas.

**A2 — día de verano:** los dos RAW anuales IB01 2026 citados fueron consultados en diciembre y tienen utc_offset_seconds=3600 y 334 fechas con 24 horas cada una, también 29-03-2026 y 25-10-2026 (contar hourly.time[:10]). En los CSV de entrenamiento hasta 31-10-2026: 73134 filas previous_runs y 69417 IFS025, todas n_hours=24, sin claves duplicadas en ambos CSV completos. La documentación de OM dice que el offset se fija al consultar y no se cambia dentro del rango ISO. Por tanto, en verano el histórico descargado en invierno representa 00–24 UTC+1, 23–23 UTC, mientras día civil de verano Europe/Madrid es 22–22 UTC. Diferencia de una hora (ejemplo calculado 01-07-2025). Una captura viva con offset UTC+2 seguirá esos límites de verano; si su ventana atraviesa cambio DST, empleará potencialmente el offset inicial para todo el rango. ECMWF calcula límites día a día con ZoneInfo (ecmwf_daily.py:86–95). Esta diferencia puede importar para extremos, viento, radiación/suma de ET0 y semanas; ni signo ni magnitud estimados. El propio proyecto ya documenta offset fijo en tools/agg_hourly.py:35–37 y tests/test_agg_hourly.py:63–67 para archivo; falta tratarlo explícitamente para fase B y acreditar qué intervalo de día usa SiAR. El MAPA documenta variables, no se verificó aquí la convención horaria del día diario del dato de referencia. No asumir que una fecha textual igual sea siempre el mismo día físico.

**M1 — integridad diaria:** normalize.py:117–118 promete días completos, pero :135–146 solo comprueba None y cuenta índices. Caso sintético con hourly.time=["2025-01-02T00:00"], todas las seis variables=[1] sin sufijo: acepta L0, n_hours=1, ET0=1, Rs=0,0036. parse_response:57–72 permite HR y viento de una sola hora, sin comprobar cobertura de cada variable; prevision04.vector:75–89 acepta cualquier valor finito. No hay validación de daily_units ni hourly_units en parsers o de duplicados horarios/horas únicas. No se demuestra vicio en el histórico de entrenamiento del corte (recuento anterior), ni en los RAW por venir.

### ECMWF: A3 y M4

ecmwf_daily.py:95 elimina L0 de pasada 00z porque inicio civil es anterior a la pasada (invierno una hora, verano dos); tests/test_ecmwf_daily.py:34–38 confirma L1..9 en RAW real anterior al corte. Correcto para primaria L1..7. No trasladar sin más L0 de semana informativa OM a ECMWF. build_ecmwf_daily:137–159 deduplica por estación y pasada, admite tanto 00z como 12z (evaluador debe filtrar 00z). Marca recuperada según source y >=24 h, compatible con v4.2; el normalizador no comprueba por sí mismo el expediente de equivalencia de cada réplica. CAPTURAS.md:44 documenta comparación de réplica Google, no se reejecutó ni se cuantificó error meteorológico.

Reproducción sintética A3: dos RAW de IB01, pasada 2025-01-01_00z, primera a 08Z con todas las variables pero pasos 0,3,6, segunda a 12Z con pasos 0..192 cada 3 h, payload de tests/test_ecmwf_daily.py:13–20. daily_from_payload de primera devuelve []; build_ecmwf_daily de ambas devuelve 0 filas porque :150 ejecuta seen.add(key) aunque recs vacío. Conforme a v4.2:9 la primera no procesable no debería bloquear una válida. Incluso con un día válido aislado no está definido si basta esa salida para contar pasada válida frente a requisito de siete L. JSON malformado, archivo ausente, None en pasos pueden lanzar excepciones distintas de ValueError (lectura :142 fuera del try, operaciones :97–100). Si el RAW está preservado, esto es un problema de selección, no prueba de pérdida del RAW.

El esquema ECMWF (:29–32) usa et0_pm_mm y rs_mj_m2; vector espera et0_om_mm y shortwave_sum_mj_m2, así que no puede consumirse directamente. El README:91 declara código final pendiente: no se observó un adaptador en faseB. No hay error numérico de mapeo confirmado porque aún no existe código evaluador; el contrato debe poder probarse sintéticamente antes del veredicto. 

## 4. Fuga y modelos guardados

### 4.1 HGB principal y comparadores

**Comprobado en código:** entrenar.py:55–61,80–87 une PM por station_code,date, filtra <=2026-10-31 y la usa solo como y (111–125). FEATURES no incluye PM, error reciente, medidas SiAR del día, fecha de consulta ni ID de estación. Calendario y altitud son conocidos; selección LOSO interna está dentro de la tabla externa sin held (95–104,114–118). Es separación temporal y espacial correcta por diseño. La existencia de datos de noviembre en el archivo no introduce esos objetivos. El manifesto declara date_max 2026-10-31 para las 160 entradas; ninguna incluye held_out en stations (código §7). Esto acredita metadatos y ruta de cálculo, no reentrenamiento independiente.

**Final vs pliegue:** modelo final usa todas las estaciones, deliberadamente para servicio y seguimiento; cargar_modelos por defecto final, y seguimiento.py:40–42 lo usa. No es LOSO, aunque el periodo posterior no se haya visto. No reutilizar como resultado P4. Para AHC, fase A run.py:158–175 filtra DEV y estaciones train; los coeficientes del 03.2 (loso_common.py:161–186) se ajustan por estación y promedian solo train, sin periodo de prueba ni estación retenida. prototipo_web/semanal.py:206–215 AHC de todas las estaciones es para servicio, :223–235 AHC sin evaluada para marcador. Ninguno prueba que el evaluador B (pendiente) use el correcto. Climatología fase A :107–117 restringe DEV y train; falta decidir tratamiento del calendario bisiesto y denominadores de la cohorte final sin cambiar criterios. HGB-S0 de servicio para días pasados (v4.1:28) también pudo ver estación; informativo, no confirmatorio.

**A4 persistencia:** fase A :97–104 y :164–165 hace IDW de PM de D-1 mediante fecha y pliegue; no guarda publicación/as-of. PM posterior/revisada no es necesariamente conocida a la emisión. README:172 lo reconoce. Caso sintético: D=2025-01-03 04Z, D-1=02-01, primera disponibilidad 08Z, IDW sobre tabla consolidada obtiene valor aunque a las 04Z no existe. No es fuga del HGB sino del comparador, y puede alterar P4_1. PERS_D del día D es explícitamente no operativa (v4:29,60); no debe mezclarse. Para B no comprobada latencia real, estado de PM ni cobertura; sin usar resultados de test. 

### 4.2 Modelos: inventario y verificación

Manifiesto faseB/modelos/manifest.json:7–21 fija las 13 FEATURES y train_end; :22–31 entorno scikit-learn 1.9.1, Python 3.13.18, numpy 2.5.3, pandas 3.0.5. README:83 confirma 16 finales versionados y 144 pliegues no subidos, regenerables según sus autores; comprobación histórica de dos declarada, no repetida aquí.

| Producto | Finales presentes y hash OK | Pliegues declarados, ausentes | Carga y predicción sintética |
|---|---:|---:|---|
| previous_runs | 8/8 (L0..7) | 72/72 ausentes | 8/8 |
| previous_runs_ifs025 | 8/8 (L0..7) | 72/72 ausentes | 8/8 |
| Total | 16/16 | 144/144 ausentes | 16/16 disponibles |

Se calculó SHA256 del fichero comprimido (no confundido con SHA de Git) frente a cada entrada del manifiesto. En los presentes coincidencia íntegra; git ls-tree -r confirma que solo hay esos 16 .joblib en el árbol, no es problema de sparse checkout. Se cargaron los 16 y se predijo con matriz sintética 1×13 de unos; n_features_in_=13, predicción finita en todos y ninguno tiene feature_names_in_ porque entrenamiento usa numpy. Entorno local sklearn 1.8.0, todos emiten InconsistentVersionWarning por origen 1.9.1. Es prueba de carga/forma, **no** certificación de equivalencia predictiva en entorno distinto, ni de los 144 ausentes. No se intentó instalar una versión inexistente o asumir compatibilidad. Ningún pliegue se pudo cargar/verificar: pendiente absoluto, no PASS global.

Orden contractual cotejado literalmente: et0_om_mm, tmax_c, tmin_c, shortwave_sum_mj_m2, wind10_mean_ms, wind10_max_ms, rh_mean_pct, rh_max_pct, rh_min_pct, doy_sin, doy_cos, Ra, altitude_m. Comparación dinámica: matriz de entrenamiento add_calendar/matrix y vector del servicio para 9 estaciones y tres días sintéticos (29-02-2024, 01-07-2025, 01-12-2025), con 1..9 como marcadores de columna: 27×13, diferencia absoluta máxima 0.0. No se leyeron valores de test. Entrenar.py:52,64–77; 03_2/run.py:59–66; prevision04.py:33–34,73–89. Verificar que el orden histórico se usó al generar cada binario depende de hash, código y manifiesto (el modelo no registra nombres). cargar_modelos :43–55 coteja hash por modelo encontrado, pero no comprueba lista completa L0..7 ni man.features vs contrato ni versión sklearn; solo exige que out no esté vacío.

**A5** reproducibilidad: entrenar.py:146–153 lee el manifiesto antiguo, elimina filas con clave reemplazada y escribe nuevo JSON con hashes recién calculados. Si se usa tal cual para regenerar, modifica la evidencia contra la que debe verificarse. Aún no se ha acreditado regeneración de los 144 hashes originales en el entorno exacto ni identidad de todos los inputs procesados frente al entrenamiento original. Los hash RAW de previous runs son correctos al corte (54/54, §3); pero manifest de modelos registra features, fechas, entorno y hashes de salida, no hashes del CSV de entrada, catálogo y referencias utilizados. Conservar evidencia original es condición de auditabilidad, no cambiar criterio. Tampoco se verificó por reentrenamiento el código ni el entorno de creación del binario.

## 5. Evaluación futura y seguimiento: diferencias concretas

La evaluación final se declara pendiente en README:91 (no es omisión oculta). seguimiento.py:28–57 comienza el primer lunes 14-12-2026 y procesa semanas cerradas; prevision04.py:167–209 usa 0..6. Es informativo por v4.1:24–29, no el esquema principal 1..7 por cada emisión. Los errores descriptivos pueden mezclar PM y EtPMon dentro de una semana (véase verdad:126–163, acierto:180–186); no son el veredicto. M3: REFERENCIA en :30 solo enumera reference_2026*.csv y 2020_2025 al importar; futuros reference_2027*.csv no entran. verdad:133–149 itera incluso capturas posteriores a hasta y no comprueba que EtPMon fuera capturada tras acabar su día, ni que todas las variables estén completas. En seguimiento descriptivo puede actualizarse con las últimas revisiones, pero la referencia PM confirmatoria debe ser inequívoca y trazable. tools/siar_o1_a_crudo.py:22,28–37 tiene criterio distinto: completa y captura desde día siguiente por prefijo UTC. Paquetes de datos PM posteriores son necesarios; se conoce (README:91) que IB08 tiene interrupción, sin cuantificar habilidad. 

M3 adicional: caso de verdad sintética siete días todos 0 (se admiten valores >=0 en verdad:145,161), hgb completo, :194 divide por cero; :205 también si suma total cero. No se ejecutó acierto sobre datos reales. :175 convierte RAW a float sin controlar ValueError para texto no numérico o NaN; semanas con HGB ya excluyen muchas entradas no finitas, pero el contrato no se impone al CSV.

**A6, código de fase A NO reutilizable tal cual:** run.py:223–235 selecciona por count==7, no set de horizontes y claves únicas. Ensayo con L=[1,2,3,4,5,6,6], PM=1 en cada fila, rivales=1 salvo PERS_Dm1=NaN en primera: weekly incorpora la semana; suma PM=7, PERS_Dm1=6, pese a ausencia L7 y un valor no disponible. Es una demostración sintética anterior al corte, no error real de B. run.py:238–248 bootstrap_blocks llama paired_delta_ci sobre filas diarias, calcula delta RMSE según docstring, no MAE de sumas semanales ni IC90 TOST. Las pruebas existentes test_estudio_04:34–43 solo comparan cuenta siete vs seis, no duplicado/NaN. El evaluador nuevo tendrá que implementar las reglas congeladas; no se ofrece código ni criterio sustituto aquí.

## 6. Huecos para el veredicto (sin proponer modificaciones de criterio)

Ya está escrito: fecha fin, fecha objetivo inicial, primaria suma L1..7, necesidad de siete horizontes, referencia PM, LOSO por horizonte, comparadores, margen semanal de 5% de media cohorte, bootstrap estación-mes 2000 réplicas semilla 20261126, sensibilidad de semanas red para persistencia, regla de selección P4_1–P4_5, sensibilidad OM antes 09 UTC y ECMWF sin recuperadas (v4:5–50,67–70; v4.1:13–22; v4.2:11–20). Faltan estas especificaciones operativas concretas; se listan sin decidirlas:

1. **Bordes**: inicio y fin por fecha objetivo vs por emisión: qué ocurre cuando la ventana D+1..7 toca 09-12-26 o 30-11-27 sin estar íntegra dentro, emisiones del 08-12 y finales de noviembre, referencia revisada que llega después de la fecha de veredicto.
2. **Emisión perdida e incompleta**: OM no recuperable, primera captura del día local aun si incompleta, definición de válida (parcial vs siete horizontes) y deduplicación si timestamps iguales; para ECMWF v4.2 ya regula recuperadas, pero no fija inspección de integridad de cada L/variable ni cómo tratar 00z parcialmente procesable, ni prueba de réplica ante cambio posterior de origen/ciclo.
3. **Estación sin PM semanas**: criterio mínimo de cobertura por estación, mes, estación del año, referencia/tramos disponibles; diferencia entre falta de predicción, falta de verdad y falta de rival; sesgo por exclusión, ponderación relativa y qué conclusión si no hay soporte suficiente. CAPTURAS.md:33 y README:91 documentan ausencias de IB08 para distintos flujos. No se fija si estación-año incompleto obliga a aplazar o invalida solo comparación.
4. **Cohorte pareada**: qué intersección exacta para P4_1/2/3/4/5, denominador MAE relativo común, si el margen se calcula una vez global o en cada subconjunto, qué test de equivalencia ante faltantes, caso suma PM cero. v4:40 fija un margen una vez; no especifica todas las intersecciones y cómo se conservan en sensibilidades. También falta unidad de bloque para ventanas solapadas que cruzan mes/semana (fecha emisión o fecha objetivo), ponderación al muestrear bloques de tamaños distintos y tratamiento de semanas sin estaciones.
5. **Latencia**: as-of para PM D-1 operativa, retrasos en publicación, datos revisados, disponibilidad mínima de red de estaciones para IDW y tratamiento del día cuyo dato todavía no existe. v4:29 define D-1 suponiendo conocimiento, no latencia concreta. La estrategia de revisión de referencia de verdad posterior es distinta de la disponibilidad del predictor.
6. **Tiempo y modelo meteorológico**: cambio de offset DST, solape del calendario de entrenamiento/servicio y referencia, captura cuya hora no sea real, cambio de ciclo/resolución/nombre/versiones de best_match o IFS a mitad de campaña; v4:54–55 y v4.1:33 reconocen diferencias, pero falta definir registro de cambios y si se consideran cohorte única o presentan estratos sin modificar regla. El RAW OM no declara pasada individual. No confundir cambios de modelo con pérdida de habilidad sin medirla.
7. **Rival oficial P4_4**: CAPTURAS.md:9–12,16,25–27 indica SIAR 6–7 días, AEMET sin ET0 ni radiación, varias franjas por día. Falta elegir emisión por hora comparable (no una posterior a OM), tratamiento de solo 6 días, el método físico exacto para AEMET, calibración sin la estación ni test, cómo resolver si SIAR y AEMET divergen o solo uno está disponible. SiAR usa previsión AEMET; no son independientes. No se fija un margen práctico para esa comparación más allá de IC previsto.
8. **P4_5**: alinear misma estación, día y 00z vs captura propia OM (horas distintas), alias de columnas, si ambos rivales comparan sobre el mismo conjunto de semanas, denominador común y modelo del método elegido (AHC entrenado en misma definición vs transferido 03.2). v4.1:32–34 aclara no ajustar nada y asimetría de entradas, no concreta toda la implementación.
9. **Artefactos y congelación**: verificar los pliegues sin sustituir el manifiesto congelado; registrar versiones, entradas, procedencia, validación de hashes, quién y cuándo cierra datos y política de revisiones. Identidad de binarios es evidencia técnica, no resultado de habilidad. Archivo reference_2027 debe poder incorporarse. Evaluador final aún no existe; no hay puerta automatizada que bloquee ejecución antes del 30-11-2027 salvo la disciplina del protocolo.
10. **Informativos**: alcance de todas las variantes HGB_L, Ridge, HGB-S0, F2 y L0 a mitad de semana; v4:25–26,48 los menciona sin igual detalle de reproducibilidad, y no todos tienen artefacto fase B. No deben intervenir inadvertidamente en selección primaria.

## 7. Reproducibilidad de auditoría

Se ejecutaron unittest con PYTHONPATH=src OMP_NUM_THREADS=1, individualmente test_previous_runs.py (3), test_prevision04.py (5), test_ecmwf_daily.py (11), test_estudio_04.py (3), test_agg_hourly.py (7), test_pipeline.py (20): **49 OK**, ninguno sobre resultados reales de B. Los tests con fechas de diciembre posteriores al corte usan datos creados en tempfile, no observaciones. test_ecmwf_daily usa RAW real del 27-11 solo para comprobar normalización y física, no error de previsión. No se ejecutó la red ni se calcularon errores sobre datos reales posteriores al corte. pytest no estaba instalado; se usó unittest. El entorno de esta ejecución no es el exacto del manifiesto. Evidencia reproducible de los recuentos, ejecutable desde raíz de Capitulo-2 (sin escrituras):

```python
import csv, gzip, json, hashlib, collections
from pathlib import Path
from datetime import datetime, date
from zoneinfo import ZoneInfo
from urllib.parse import urlparse, parse_qs

raw = Path("data/raw")
man = list(csv.DictReader(open(raw/"manifest.csv")))
st = {r["station_code"]:r for r in csv.DictReader(open("config/stations.csv"))}
for prod in ("forecast","previous_runs","previous_runs_ifs025"):
    rows = [r for r in man if r["product"] == prod]
    counts = collections.Counter()
    for r in rows:
        b = gzip.decompress((raw/r["file"]).read_bytes())
        j = json.loads(b); q = parse_qs(urlparse(r["url"]).query)
        counts["raw"] += 1
        counts["hash_ok"] += hashlib.sha256(b).hexdigest()==r["sha256_response"]
        counts["alt_ok"] += float(j["elevation"])==float(q["elevation"][0])==float(st[r["station_code"]]["altitude_m"])
        counts["ms"] += q["wind_speed_unit"]==["ms"]
        counts["tz_"+j["timezone"]] += 1
        if prod == "forecast":
            counts["offset_"+str(j["utc_offset_seconds"])] += 1
            d = datetime.fromisoformat(r["fetched_at_utc"].replace("Z","+00:00")).astimezone(ZoneInfo("Europe/Madrid")).date()
            counts["wrong_tag"] += d.isoformat()!=r["tag"]
    print(prod, counts)
fc = list(csv.DictReader(open("data/processed/openmeteo_forecast.csv")))
idx = {(r["station_code"],r["issue_date"],r["date"],r["fetched_at_utc"]):r for r in fc}
bad = []; total = 0
for r in man:
    if r["product"]!="forecast": continue
    j = json.loads(gzip.decompress((raw/r["file"]).read_bytes()))
    for d in j["daily"]["time"]:
        total += 1
        x = idx.get((r["station_code"],r["tag"],d,r["fetched_at_utc"]))
        if not x or int(x["lead_days"]) != (date.fromisoformat(d)-date.fromisoformat(r["tag"])).days:
            bad.append((r["file"],d))
print(total,len(fc),len(idx),len(bad))
for prod in ("previous_runs","previous_runs_ifs025"):
    rs = list(csv.DictReader(open("data/processed/openmeteo_"+prod+".csv")))
    print(prod,collections.Counter(r["n_hours"] for r in rs if r["date"]<="2026-10-31"),
          len(rs)-len({(r["station_code"],r["date"],r["lead_days"]) for r in rs}))
m = json.load(open("studies/04_prevision_et0/faseB/modelos/manifest.json"))
for r in m["models"]:
    p = Path(r["file"])
    print(r["product"], r["lead"],r["model"],"absent" if not p.exists() else
          hashlib.sha256(p.read_bytes()).hexdigest()==r["sha256"],
          r["date_max"],r["held_out"] in r["stations"])
```

Para reproducir A1, M1, A3 y A6 (solo sintético), emplear exactamente los inputs descritos en sus secciones. Para cotejo de vectores: cargar entrenar.py con importlib.util.spec_from_file_location (sin main), usar matrix(add_calendar(df)); generar df con station_code de ESTACIONES, las tres fechas descritas y columnas FC_COLS con valores consecutivos 1..9, cotejar con np.array([p4.vector(r,p4._estaciones()[r["station_code"]]) for r in df.to_dict("records")]); np.max(np.abs(...))=0. Para los finales presentes, verificar primero SHA256 y luego joblib.load, comprobar n_features_in_ y predict(np.ones((1,13))) finita, solo en entorno de confianza y la versión fijada; en esta ejecución versión diferente con aviso, ya explicitado.

## 8. Conclusión

Corte examinado preserva RAW OM utilizables y alineados en calendario invernal; comprobaciones de nombres, unidades y orden no muestran un error de escala en OM. El peligro de perder un año está en los bordes UTC/local, el criterio de selección de una recuperación ECMWF, la comparabilidad física del día en verano, la disponibilidad efectiva de observaciones para persistencia y el evaluador final pendiente. No se afirma que haya ocurrido en el periodo de test ni se estima su efecto en habilidad. No se certifica el año ni se cambia ninguna hipótesis. Los modelos finales tienen integridad verificada, pero la confirmación requiere los pliegues congelados que no se han podido comprobar. Ningún resultado de error real de la fase B se ha calculado en este encargo.
