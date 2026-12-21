<!-- ChatGPT (Josep, 2026-12-17). Segunda ronda sobre el borrador 0.9 de la comunicación; se procesa en Capitulo-2 como articulo/REVISION_EXTERNA_5.md. -->

# Revisión externa 5 · Segunda ronda

**Comunicación al Congreso Nacional de Riegos · Borrador 0.9 · 17 de diciembre de 2026**

**Dictamen propuesto — Revisión menor.** Cambio el dictamen anterior porque el estudio 08.3 aporta los controles que faltaban. El resultado principal resiste las pruebas de sensibilidad. Para aceptar la comunicación bastan correcciones verificables de interpretación, método y trazabilidad. No exigiría otro experimento para responder a la pregunta retrospectiva.

Evalúo la copia recibida de la versión 0.9, fechada el 16 con adiciones del 17, la figura 1, la carta, los estudios 08.2 y 08.3 y el informe técnico (IT) 0.3. Las líneas sin otra indicación son las de `comunicacion_riegos.md`, incluidos los blancos. En la carta doy prioridad a las actualizaciones fechadas frente a las respuestas iniciales de la versión 0.8. He contrastado las cifras publicadas, los recuentos y la figura. La carpeta no contiene las predicciones diarias, los CSV específicos de E25–E31 ni el historial Git. No he ejecutado los análisis ni verificado los repositorios o el depósito externo. No evalúo extensión ni asuntos reservados al tutor.

## 1. Seguimiento del dictamen anterior

### Observaciones mayores y siete preguntas anteriores

| Punto anterior | Estado | Comprobación en la versión revisada |
|---|---|---|
| 3.1. Distancia y extrapolación | **Resuelta** en la comunicación | §§3.4 y 4, L234 y 295. Pitiusas −0,004 y −0,045 frente a Menorca +0,015 y +0,054 mm/día. Se reconoce que IB08 coincide con su isla y que ninguna partición tiene vecina a menos de 10 km. Corregir también IT 5.2, L48, que aún generaliza desde Menorca. |
| 3.2. Idoneidad de la PM | **Resuelta** | L52–65 y 310–316. La comparación con EtPMon tiene población definida y el objetivo es reconstruir la PM de SiAR. Para este objetivo acepto la referencia calculada. |
| 3.2. Mecanismo de HGB y atribución al abrigo | **Parcialmente resuelta** | L145 y 289 retiran la interpretación del mecanismo. L65, 268, 278, 280, 291, 303 y 324 siguen atribuyendo diferencias a exposición, rango térmico o deriva de SiAR. La carta exagera el alcance de la corrección. |
| 3.3 y pregunta 3. Mezclas sencillas | **Resuelta** como comparación diaria | E25 acredita coincidencia de filas y particiones, pesos 50/50, ambas alternativas y cuatro contrastes. S2 recoge sus errores. La interpretación necesita el ajuste de §2. Los MAE semanales de las mezclas se ofrecen sin IC pareados frente a HGB + IDW. Son deseables si se reivindica superioridad semanal entre mezclas. |
| 3.4.1. Selección de candidatos | **Resuelta** | L84 y 120 e IT 3.2, L27. Se distingue la validación interna de hiperparámetros de la elección posterior de la media. La altitud conocida es admisible. L297 aún presenta como demostrado su uso como identificador. |
| 3.4.2 y pregunta 1. Reserva de 2026 | **Parcialmente resuelta** | L120 e IT 3.7.4 aportan la secuencia documental solicitada. El lenguaje absoluto de los resúmenes y del IT supera lo acreditado. C3 aparece en L86. |
| 3.4.3 y pregunta 7. Disponibilidad | **Resuelta** para el objetivo declarado | L44, 203–205 y 297. Se incorpora O3 y se distingue la serie histórica de una emisión a hora fija. El lunes a las 08:00 sigue sin evaluarse, cuestión que queda fuera del objetivo. Acotar «solo sirve» a la sustitución concreta probada. |
| 3.5. Superioridad y relevancia | **Parcialmente resuelta** | Tabla 2, L184, 188 y conclusión 3 distinguen los dos criterios. L297 conserva la ambigüedad señalada en la primera ronda. |
| 3.5 y pregunta 2. Unidad del análisis | **Parcialmente resuelta** | L120 aclara qué filas se retiran sin reentrenar. L114 sigue atribuyendo al remuestreo de diez meses variabilidad entre años. Falta precisar la estratificación del remuestreo. |
| 3.5 y pregunta 3. Influencia y calendario | **Parcialmente resuelta** | E26 resuelve peso igual, exclusión de IB08 e IB10 y omisión de meses y años comunes. Falta la tabla conjunta de los nueve Δ individuales de C1 y C2. Los archivos citados no acompañan esta copia. |
| 3.5. Multiplicidad y signos | **Resuelta** para la hipótesis principal | L124 y 182 distinguen la decisión conjunta y la exploración. L188 debe reflejar las dos excepciones distintas. |
| 3.6. Contrastes semanales y 08.2 | **Resuelta** en cifras | L162 reproduce los cuatro contrastes de E27 con ambos IC. La línea 101 de 08.2 identifica correctamente el IC agregado. Falta trasladar dos detalles metodológicos a L97. |
| 3.6. Calendario y recalibración | **Parcialmente resuelta** | E28 y L206 comparan enero–octubre. L299 reconoce que no se evaluó actualizar el modelo. Persiste la afirmación sobre un año «más fácil» en L226, referida a otra métrica. |
| 3.6. Riego, hipótesis y unidades | **Parcialmente resuelta** | Los dos resúmenes y la conclusión 4 recogen los tres resultados negativos. L238 y tabla 4 separan signo y valor absoluto. L261–262 aún omiten partes de las reglas B5.1 y B5.2. Quedan expresiones de riego aplicado en L238 y 255. |
| 3.6 y pregunta 5. Exclusiones y pérdidas | **Resuelta** en recuentos | L52, 97 y 108 y E31 identifican días, semanas, seis unidades excluidas, imputación y reinicio del tomate. La demanda de los días perdidos sigue sin caracterizarse. No dar por aleatorias las pérdidas. |
| 3.6 y pregunta 6. Viña y lluvia | **Parcialmente resuelta** | E31 y L257 aportan signo, magnitud y evento. E29 resuelve la matriz solicitada para un cultivo. No cuantifica el cambio de lluvia de esa viña concreta. Acepto el ejemplo si se limita al escenario documentado. |
| 3.7 y pregunta 4. Viento, Ridge y calidad | **Parcialmente resuelta** | IT 3.7.2–3 especifica calmas, cociente de sumas, escalado interno y α. E31 reconcilia las poblaciones. Faltan la exposición de cada estación y una lista breve de marcas excluyentes. Se acepta la limitación horaria de E21. |
| 3.7. Reproducción y depósito | **Parcialmente resuelta** | IT 3.7.1 mejora la ruta hasta 08.2 y delimita las 794.286 predicciones. Falta 08.3. La versión citada y la pendiente se confunden en L330. |
| 3.7. Licencias y producto histórico | **Resuelta** en identificación documental | L205, 307 y 330 e IT 9, L13. Se distingue API de datos y se identifica la capa SIGPAC, la ausencia de versión en origen y la versión declarada para derivados. Esta revisión no certifica derechos de terceros. |

### Observaciones menores, bibliografía y presentación

| Observación | Estado | Verificación |
|---|---|---|
| Clasificación de la vecina | **Parcialmente resuelta** | L293 es correcta para la tabla 1. S2 incluye RMSE de 0,507 y 0,497, mayores que 0,484. Añadir «entre las fuentes de la tabla 1». |
| Kc, necesidad de datos y producto | **Resuelta** | L29, tabla 2.2 y L205 explican ETc, entradas y composición de la rejilla. |
| Etiqueta de periodo e IC | **Parcialmente resuelta** | Tabla 3 corregida. La objeción concernía a la nota de la tabla 1, no a las columnas de la tabla 2 que menciona la carta. L162 alterna tres convenciones de corchetes. |
| Signo de las ventajas y extremo −0,0 | **Resuelta** | L186 identifica el minuendo y L253 presenta −0,04. |
| Figura 1 | **Parcialmente resuelta** | El PNG dice Calvià. Coinciden los cinco sitios donde IDW vence a HGB y los cinco donde la media es la mejor de las seis fuentes dibujadas. Especificar «de las seis». L208 enlaza a `figuras/`, pero en la entrega el PNG está junto al manuscrito. |
| Percentil 90 | **Resuelta** | L257 separa la cola anual y el máximo. Con 48 unidades es preferible presentar el percentil observado a predecir una frecuencia futura. |
| Discusión en tres preguntas | **Resuelta** | L289, 295 y 301. |
| Extensión peninsular | **No resuelta**, preferencia | L305 mantiene el 10,1 % y el 9,8 % del coeficiente sin explicar la comparabilidad de 06 y 06.1. No condiciono la aceptación a trasladarlo. |
| Limpieza del documento de envío | **No resuelta**, editorial | Siguen la nota histórica y el inventario interno. Mantener el inventario como suplemento. |
| Paredes, Tunca, Veysi, Raimondi e IFAPA | **Resuelta** en el texto | L33, 97, 359, 361 y 368. La distinción entre partición temporal y espacial está corregida. La referencia de IFAPA satisface la finalidad del ejemplo. |
| Moratiel | **No resuelta** en el archivo | La carta comunica verificación, pero `informe_tecnico/referencias.md`, L38, conserva el título por comprobar. Incorporar el título, pp. 1401–1410 y DOI 10.5194/nhess-13-1401-2013. |
| Fusión multifuente y literatura de previsión | **Parcialmente resuelta**, preferencia | L297 acota las previsiones. EVAonline no se incorpora. No lo exigiría sin una reivindicación de prioridad en fusión. |

## 2. Qué cambia con los resultados nuevos

### E25. La comparación decisiva admite dos resultados simultáneos

**Problema de interpretación, L190, 295 y 320.** Con el mismo peso de IDW, sustituir HGB por una corrección sencilla eleva algo el RMSE global. Los cuatro IC del 95 % por bloques excluyen cero y los cuatro IC del 90 % por bloques caben dentro del margen de equivalencia. Es perfectamente posible detectar una diferencia pequeña y situarla dentro de una tolerancia previamente definida.

| Mezcla sencilla menos HGB + IDW | Δ diario | IC 90 % por bloques | IC 95 % por estación, jackknife | TOST por estación al 90 % según E25 |
|---|---:|---:|---:|---|
| Viento, 2020–25 | +0,026 | [+0,010, +0,042] | [−0,030, +0,082] | No, extremo +0,071 |
| Mensual, 2020–25 | +0,027 | [+0,017, +0,036] | [−0,001, +0,055] | Sí, al límite según los autores |
| Viento, 2026 | +0,022 | [+0,006, +0,038] | [−0,019, +0,063] | No, extremo +0,055 |
| Mensual, 2026 | +0,026 | [+0,013, +0,038] | [−0,004, +0,056] | No, extremo ≈ +0,0503 |

Unidades en mm/día. Fuente documental 08.3, L54–75. **El artículo informa de la pérdida de superioridad por estación y omite la pérdida de equivalencia en tres de cuatro contrastes.** Son preguntas distintas. Dos límites se imprimen como +0,050 y dan decisiones opuestas. Publicar cuatro o cinco decimales en ambos y los IC90 completos. No puedo verificar de forma independiente el único «sí» con límites redondeados.

El contraste permite decir que dos correcciones sencillas conservan parte de la mejora frente a IDW. En 2026 recuperan 0,047 y 0,043 de 0,069 mm/día, aproximadamente el 68 % y el 62 %. La fracción depende del comparador, del periodo y del uso del RMSE. No es una descomposición causal. Falta la media de IDW con Open-Meteo crudo para separar cuánto se debe a corregir antes de promediar. Aceptaría la descripción comparativa sin ese nuevo control.

La sensibilidad sin IB08 e IB10 es adicional y exploratoria. En 2026 la diferencia residual es 0,000 con viento y +0,017 con el coeficiente. L190 atribuye a esas dos estaciones toda la diferencia de HGB. Limitar esa lectura a la comparación con viento, especificando que se retiraron filas de evaluación.

**Título sugerido** · «¿Qué ET₀ usar en un punto sin estación? Open-Meteo corregido y la red SiAR en Baleares». Prefiero la variante ya contemplada en L3. El título actual es defendible, aunque destaca una técnica allí donde la contribución principal es comparar alternativas con la misma información.

### E30. Qué acredita la secuencia de 2026

El IT 3.7.4 documenta datos brutos con EtPMon en Capitulo-1 el 16 de noviembre. Para el 30 de noviembre recoge criterios a las 21:58:12 UTC (`57c83b2`), PM a las 22:20:41 (`1c6456a`), archivo de rejilla a las 22:26:10 (`9a66f54`) y predicciones a las 22:35:13 (`843c5a9`). La tabla `criterios_fechas_git.csv` respalda la fecha del protocolo. La carta menciona antes un único commit de diciembre. Marcar expresamente ese diagnóstico inicial como sustituido y explicar la diferencia entre historiales.

Acepto la secuencia como respaldo de una **comprobación temporal retrospectiva con criterios registrados antes de los resultados versionados**. Git acredita el orden de incorporación descrito. La hora de cálculo local y la primera consulta quedan abiertas. No encuentro evidencia de fuga. Cambiar «se generaron» por «se incorporaron al historial consultado» en L120. Acotar «único periodo no usado antes» en L15 y 21 y «antes de exportar ni mirar ningún dato» en IT 4.7, L11. El IT 3.7.4, L145, debe referirse a enero–octubre y al producto concreto. Distinguir las declaraciones de los autores de la evidencia documental. No utilizar esta ventana como confirmación independiente de E25–E31.

## 3. Coherencia interna y comprobaciones numéricas

**Cifras que concuerdan.** Las tablas 1 y 2, el resumen, la conclusión 1 y E26 sostienen 0,388 frente a 0,439 y 0,457 en 2026. Las diferencias se calcularon antes de redondear. Por ello 0,388 − 0,439 = −0,051 con cifras impresas es compatible con −0,052. Lo mismo vale para el +0,026 de la mezcla mensual y los valores redondeados de viña. Añadir una nota general y conservar un decimal adicional en 300 y 216 mm si se mantiene el 39,2 %.

- **Semanas.** Recontando lunes–domingo completos y asignando la temporada por el jueves, obtengo 2.808 y 378 semanas-estación posibles. En abril–septiembre obtengo 1.413 y 234. Al restar 65 y 22 quedan 1.348 y 212. IB10 pierde 11 de sus 26 semanas de riego de 2026, el 42,3 %. Es una de las estaciones influyentes en E25. Los contrastes pareados son válidos para las semanas completas disponibles. No garantizan que la selección sea inocua.
- **Filas.** 2.736 − 72 = 2.664. Los 43 descartes de IB10 se refieren al total de 72, incluido un día sin Tmin. En L52 separar ese desglose de las 70 faltas exclusivas de HR máxima. Los 67.690 pares de las activas más 31 PM sin pareja dan 67.721. Al sumar a los pares 2.928 y 243 de dos estaciones antiguas se recuperan 70.861. Etiquetar ambas poblaciones en IT 2.2.
- **Balance.** Las seis exclusiones suman 460 días. Con los 17 imputados de las unidades válidas se recupera el déficit total de 477 días respecto a 9 × 2.192. La fracción imputada es pequeña en los años retenidos. En los cinco cultivos continuos conviene indicar si un año excluido puede transmitir su déficit al año siguiente.
- **E27.** La diferencia de MAE semanal en 2026 es −0,27 mm frente a HGB y −0,33 frente a IDW. Solo la segunda mantiene su IC por estación bajo cero, con extremo −0,01. El resultado semanal es descriptivo. No equivale a ahorro de agua.

**Discrepancias que requieren corrección**

| Lugar | Hallazgo y corrección concreta |
|---|---|
| L143–145, 186, 289 y 321 | Para aislar la calibración del viento usar 0,737 → 0,463, descenso de 0,274. El contraste 0,752 → 0,463 de L186 parte del producto nativo y cambia también el cálculo. El 76 % procede de 0,542 → 0,128. Respecto a 0,521 la reducción es del 75,4 %. Nombrar la base. Una diferencia pequeña entre RMSE no descarta cualquier efecto de fórmula. |
| L186 y tabla 1 | Ridge da 0,484 y el coeficiente mensual 0,483. Sustituir «queda igual» por los dos valores. |
| L182, 188 y 320 | 8/9 en cada contraste. Solo 7/9 ganan ambos simultáneamente. En L320 un descenso expresado en positivo lleva IC negativos. Dar Δ negativos o invertir signos y orden de extremos para expresar reducciones positivas. |
| L15, 21, 206 y 324 | El cambio de signo demostrado por E28 corresponde al sesgo diario agregado de **HGB**. E25 muestra que el de viento + IDW sigue positivo (+0,087 → +0,018). En seis estaciones HGB cae por debajo del rango previo, lo cual tampoco significa que seis cambien de signo. |
| L226 frente a IT 4.12 | E28 compara sesgo diario. No resuelve la reponderación del MAE semanal. Usar el contraste enero–octubre de HGB de 7,5 % frente a 6,9 %, con denominadores explícitos, o quitar «año algo más fácil». El MAE de la vecina en temporada pasa de 2,5 a 2,4 mm, y el del coeficiente sube de 2,3 a 2,6. |
| L238, 255, 261–263, 301 y 323 | Distinguir necesidad neta simulada y riego aplicado. B5.1 exigía sesgo >10 % y límite inferior >5 % en las doce combinaciones. B5.2 exigía superar a IDW y a la vecina con IC en al menos cuatro cultivos. Delimitar las fuentes del estudio 05. No consta aquí balance de las dos nuevas mezclas sencillas. |
| L255 y 301, E29 | En césped el sesgo por cambiar solo la lluvia es −50 mm/año, solo ET₀ +8 y conjuntamente −46. La lluvia domina el sesgo firmado en este ejemplo. La diferencia de errores absolutos es +10 [−8, +26]. No adjudicarle todo el sesgo residual en todos los cultivos. |
| 08.3, L29 y 182, tabla S1 | E29 justifica el césped por Kc constante. S1 ofrece 0,80/0,85/0,85 sin fases. Precisar el Kc realmente aplicado y su calendario. Definir los 26 mm de interacción absoluta. Si son la media del valor absoluto de la interacción por unidad, distinguirlos de la interacción entre MAE, 63 − 50 − 60 = −47 mm. |
| L278, 282, 291, 303, 324 e IT | El «abrigo» sigue presentado como causa pese a que L282 reconoce que se desconoce. Comparar estaciones distintas no identifica el origen de la diferencia. Tampoco se ha probado que el rango térmico estrecho explique el exceso estival. IT 04b, L331 y 361, e IT 05, L24 y 72, conservan el mecanismo atribuido a HGB o el «empate». Corregir también el resumen ejecutivo del IT. |
| L330, IT 3.7.1 y carta | La versión citada no puede presentarse como congelación acreditada de 0.9 mientras se declara pendiente el depósito. Incluir 08.3 en la ruta y el inventario de reproducción. La comprobación de nivel 1 documentada llega a 08.2. No extenderla por analogía. |

## 4. Juicio estadístico

1. **C1 y C2.** El criterio conjunto exige las dos superioridades. Acepto la intersección–unión sin penalización por esos dos contrastes para esa única conclusión. En 2026 los IC95 por estación son [−0,089, −0,014] y [−0,114, −0,024]. Ambos excluyen cero y ambos incluyen mejoras inferiores a 0,05. La regla original basada en el punto se cumple. La regla más exigente basada en todo el IC no se cumple.
2. **E26.** Las 14 variantes de 2026 corresponden a peso igual, tres exclusiones y diez omisiones mensuales. Son sensibilidades solapadas. Conservan dirección e IC según el informe. En cinco variantes de C1 y una de C2 la mejora puntual cae por debajo del margen. El análisis detalla influencia en predicciones fijas. No equivale a repetir el entrenamiento con otra red.
3. **Bloques.** L114 debe decir qué incertidumbre se pretende describir en cada periodo. Noventa bloques estación–mes de un solo año no estiman variabilidad interanual. Los sitios comparten meteorología, vecinos y entrenamiento. Precisar si el muestreo se estratifica dentro de sitio y cómo se tratan los meses comunes. El *jackknife* es una sensibilidad con nueve sitios, sin garantía de independencia. La prueba de signos no constituye un tercer intervalo, como sugiere L116.
4. **H1 y H2.** Los IC por estación de 2026 [−0,104, −0,024] y [−0,155, −0,011] permiten afirmar ventaja estadística en esta comparación exploratoria. No demuestran el margen mínimo. En L297 sustituir «aunque en 2026 sí lo hace» por «En 2026 los IC por estación excluyen cero, pero siguen incluyendo mejoras inferiores a 0,05 mm/día».
5. **TOST y multiplicidad.** El margen define tolerancia en RMSE diario. No acredita equivalencia semanal, económica o de riego. El filtro de E25 «si alguna mezcla…» permite seleccionar entre dos candidatas. No hereda la justificación de multiplicidad de C1 y C2. Mantener los cuatro resultados exploratorios, sin reclamar una nueva confirmación. Las comparaciones por cultivo y las tendencias de viento también son exploratorias.
6. **Tiempo y sesgo.** E28 sí acredita un valor observado fuera del intervalo histórico en ventanas comparables. Un mínimo entre siete años no demuestra por sí solo ruptura estructural ni necesidad de recalibrar. La recomendación de vigilar el sesgo es adecuada.

## 5. Recomendación al comité

**Revisión menor.** El cambio respecto a la ronda anterior se apoya en la comparación E25, la estabilidad de C1/C2 y la cuantificación agrícola de E27–E31. Los hallazgos permiten una comunicación retrospectiva útil. Las reservas restantes afectan principalmente a cómo se comunican resultados ya obtenidos. La aceptación debería comprobarse sobre el texto corregido y el suplemento concordante.

## 6. Condiciones de aceptación

### Imprescindible

1. Distinguir en ambos resúmenes, discusión y conclusión 1 el resultado de C1/C2 del control exploratorio E25. Informar el TOST por estación y los extremos sin redondeo decisivo. Acotar a HGB el cambio de signo.
2. Armonizar la cronología con el alcance del historial. Corregir L114, 116, 188 y 297. Especificar en §2.4 el jueves como criterio de temporada y el denominador fijo de los IC porcentuales.
3. Eliminar las atribuciones físicas no identificadas, también del IT si se presenta como suplemento. Distinguir la PM recalculada de la ET₀ nativa en la comparación de viento.
4. Restaurar las definiciones de B5.1 y B5.2, concretar el Kc de césped y el significado de la interacción en E29. Limitar los resultados a escenarios efectivamente simulados.
5. Actualizar la ruta con `python studies/08_3_revision_externa_4/run.py` y adjuntar o enlazar de forma estable la tabla de C1/C2 por estación y los IC90 de E25. Identificar con precisión la versión disponible. Un identificador verificable de revisión es suficiente mientras se prepara el depósito definitivo.

### Deseable

- Añadir la mezcla con rejilla cruda si se quiere aislar el papel de la corrección. Dar los contrastes semanales de las mezclas sencillas si se pretende elegir entre ellas.
- Mostrar el resultado estacional con peso igual por sitio ante las pérdidas de IB10. Indicar el número de semanas por estación.
- Consolidar la carta en una versión fechada, retirar preguntas internas ya resueltas y actualizar el índice del IT hasta 4.16. Mantener separada la validación futura.

### Texto propuesto para el resultado principal

> En enero–octubre de 2026, la media de HGB e IDW redujo el RMSE diario frente a HGB en 0,052 mm/día (IC95 % por bloques de 0,032 a 0,072) y frente a IDW en 0,069 (0,046 a 0,093). En un análisis exploratorio, combinar IDW con el viento calibrado o el coeficiente mensual redujo el RMSE frente a IDW en 0,047 y 0,043 mm/día. La media con HGB obtuvo el menor error agregado. Las diferencias entre mezclas quedaron dentro del margen de ±0,05 mm/día por bloques, mientras que en 2026 ninguna de las dos comparaciones demostró equivalencia por estación. En el balance de 2020–2025 no se detectó una reducción concluyente del error anual de la media frente a HGB.

## 7. Preguntas finales a los autores

1. ¿Cuáles son los límites sin redondear de los IC90 por estación del coeficiente + IDW en ambos periodos? ¿Se aplicó el margen a los valores completos?
2. ¿Se remuestrean los bloques por separado dentro de cada estación o desde una bolsa común? ¿El RMSE principal se calcula agrupando todas las filas antes de extraer la raíz?
3. ¿Qué historial explica la diferencia entre el commit único de diciembre mencionado inicialmente y la secuencia del 30 de noviembre? ¿Hay registro del primer cruce local o solo de la incorporación al repositorio?
4. ¿Qué Kc diario se utilizó en césped y cómo se calcularon los 26 mm de interacción absoluta? ¿Los años excluidos del análisis transmiten déficit al siguiente año válido?
5. ¿Qué versión permite verificar los nueve pares de contrastes por estación y reproducir E25–E31 con las entradas congeladas?

**Conclusión del revisor.** La contribución más defendible es estimar cuánto mejora combinar fuentes para reconstruir la ET₀ de SiAR y hasta dónde se conserva esa ventaja al pasar del día a la semana y al balance. Los datos permiten defender ese resultado sin atribuir un mecanismo exclusivo ni prometer ahorro de riego.
