# Informe de revisión anónima

**Manuscrito** · ¿Qué ET₀ usar en un punto sin estación? Open-Meteo, la red SiAR y su corrección con aprendizaje automático en Baleares  
**Versión evaluada** · 0.7.1, 13 de diciembre de 2026  
**Dictamen** · **Revisión mayor** para el 41 Congreso Nacional de Riegos

Las líneas del manuscrito corresponden a `comunicacion_riegos.md`, contando desde el título e incluyendo líneas en blanco. «IT» remite al informe técnico 0.2. He cotejado el manuscrito con la figura suministrada, el IT y el suplemento 08.2. Las fuentes externas sirven para evaluar la novedad, la atribución bibliográfica y las condiciones de uso. La revisión es documental. No he ejecutado el código ni recalculado las predicciones. Distingo errores comprobables, limitaciones del diseño y preferencias editoriales.

## 1. Resumen del trabajo

El estudio estima la ET₀ diaria de una estación SiAR omitida mediante datos de rejilla, observaciones de otras estaciones y correcciones ajustadas en ocho emplazamientos de Baleares.  
Compara los métodos frente a la Penman–Monteith FAO-56 calculada en el sitio omitido, con entrenamiento en 2004–2019, evaluación en 2020–2025 y comprobación temporal en enero–octubre de 2026.  
Calibrar el viento reduce mucho el error de la rejilla. La media al 50 % de HGB e IDW obtiene el menor RMSE diario conjunto entre las alternativas sin sensor local evaluadas.  
La ventaja diaria no se traduce en una reducción concluyente del error de riego anual simulado frente a HGB.

## 2. Recomendación al comité

**Solicito revisión mayor.** El argumento más sólido del artículo es la mejora de una combinación fija frente a sus dos componentes en una ventana temporal reservada. El resumen y las conclusiones van más lejos al recomendar por distancia, atribuir al modelo un mecanismo físico y presentar como agua aplicada lo que se ha calculado en un balance. Una de esas generalizaciones contradice directamente los resultados suplementarios.

Conservaría el trabajo por tres motivos. El sitio evaluado se excluye del ajuste, las comparaciones importantes están emparejadas y los autores exponen hipótesis fallidas. El suplemento 08.2 documenta que la tabla 1a usa las mismas 19.251 claves estación–fecha y que C2 sigue siendo favorable con el *jackknife* por estación. Doy ambas cuestiones por resueltas a nivel documental.

**El resultado que aceptaría publicar tras la revisión** es que, en las nueve particiones de esta red y con datos del mismo día ya disponibles, la media redujo el RMSE diario en 2026 respecto a HGB y a IDW. Quedan abiertas la magnitud mínima de la mejora, su transferencia a una finca concreta y su utilidad para decidir una dosis de riego a una hora determinada.

## 3. Observaciones mayores

### 3.1. La recomendación por distancia contradice dos resultados del propio estudio

**Error de interpretación** · §§2.3, 3.4 y 4, líneas 84, 223 y 284. IT §§4.6, 4.7 y 5.2.

El texto afirma que lejos de la red añadir IDW empeora HGB. La tabla siguiente reconstruye los contrastes disponibles. Un signo negativo favorece a la combinación.

| Grupo excluido | Δ RMSE de media − HGB en 2020–2025 | Enero–octubre de 2026 |
|---|---:|---:|
| Pitiusas, IB01 e IB11 | −0,004 mm/día | −0,045 mm/día |
| Menorca, IB08 | +0,015 mm/día | +0,054 mm/día |

En las Pitiusas la estimación puntual favorece a la media en ambos periodos, muy poco en el primero. En Menorca ocurre lo contrario. Falta el IC de las Pitiusas para valorar la precisión. Además, excluir Menorca y excluir IB08 dan el mismo conjunto de entrenamiento. Contarlo dos veces como réplica independiente inflaría la evidencia.

El otro extremo también importa. Según el IT §4.13, E20, el vecino más próximo en la validación principal está a **10,7 km como mínimo**. El 71 % de la superficie regada que se invoca en la discusión está a **menos de 10 km** de una estación. La cobertura territorial describe dónde están las fincas, pero ninguna partición reproduce ese intervalo de distancias. El RMSE 0,377 incluye incluso IB08, a 92,8 km. Etiquetarlo «cerca de la red» induce a error.

**Cambio exigido.** Hablar del conjunto de las nueve estaciones y mostrar los dos grupos de islas por separado. Suprimir cualquier regla de distancia. Reservar la estimación de un umbral para otra red que cubra el intervalo y permita separar distancia, relieve e identidad del sitio.

### 3.2. El artículo confunde concordancia con SiAR, exposición al viento y mecanismo de HGB

**Validez de la referencia y atribución** · §§2.1, 3.1, 3.6 y 4, líneas 50–63, 135–137, 257–271, 278–280 y 292.

La PM calculada es una referencia defendible para reconstruir el indicador de SiAR. La cercanía a EtPMon (RMSE 0,028 mm/día) apoya la coherencia del cálculo con las mismas observaciones. Ambas estimaciones pueden compartir errores instrumentales. La [definición FAO-56 de ET₀](https://www.fao.org/4/x0490e/x0490e04.htm) presupone una superficie de referencia hipotética. Un lisímetro adecuado aportaría validación experimental independiente, pero **no lo exigiría para la pregunta de concordancia**. Sí suprimiría cualquier equivalencia con la evapotranspiración real de un cultivo o con la dosis óptima de una finca.

El IT §4.1 permite una lectura más rigurosa que la discusión. Al sustituir por separado viento, radiación, temperatura y humedad, los sesgos son +0,509, +0,147, −0,049 y −0,010 mm/día. Suman +0,597, frente a +0,521 al sustituir todo. La diferencia de 0,076 ilustra que las sustituciones no son aditivas. El viento produce el mayor cambio aislado. **La prueba no identifica qué aprendió HGB.** La línea 137 lo reconoce y la 278 lo contradice. Además, la temperatura sola cambia el sesgo en sentido negativo. Atribuir el residuo positivo al rango térmico estrecho omite la radiación y las interacciones.

Los pares AEMET–SiAR están separados hasta 9,7 km y solo cuatro alturas de AEMET están documentadas. El cociente detecta una diferencia relativa. Sin información de exposición, traslados e instrumentación, el reparto logarítmico 64/36 no identifica porcentajes de error imputables a cada red. La tendencia de un cociente tampoco identifica qué serie cambió. Un resultado impreciso de SIGPAC con nueve puntos no demuestra que la causa sea el abrigo. El dato de IB08 sin regadío circundante obliga a distinguir ubicación administrativa, cubierta bajo el sensor y entorno cartografiado.

**Cambio exigido.** Mantener el contraste sólido de la tabla 1a, de 0,737 a 0,463 mm/día al calibrar el viento, con Δ de −0,274 e IC por estación de −0,340 a −0,208. Eliminar las atribuciones causales. Si se conservan, aportar sustituciones en ambos sentidos por temporada y una ablación de HGB que considere también la ET₀ nativa, que ya incorpora viento. Retirar solo las columnas de velocidad deja información de viento en el modelo.

### 3.3. Falta el control que permitiría atribuir una ventaja al aprendizaje automático

**Comparación incompleta** · §§2.2 y 3.2, líneas 67–80 y 160–193. IT §4.4, línea 201, y §4.6.

C1 y C2 responden correctamente si promediar mejora a cada componente. Para saber si merece la pena entrenar HGB cuando ya se dispone de IDW hay que conceder la misma oportunidad a los métodos sencillos. Solicito dos medias adicionales con pesos fijos 0,5/0,5 y las mismas filas.

- PM con viento calibrado + IDW.
- Open-Meteo con coeficiente mensual transferido + IDW.

La razón se puede comprobar sin ajustar otro modelo. Para errores diarios $e_A$ y $e_B$ sobre las mismas filas,

$$
\operatorname{MSE}\left(\frac{A+B}{2}\right)
=\frac{\operatorname{MSE}(A)+\operatorname{MSE}(B)}{2}
-\frac{\operatorname{E}[(e_A-e_B)^2]}{4}.
$$

El segundo término cuantifica cuánto aporta el desacuerdo entre predicciones. Con los RMSE redondeados de 2020–2025, el promedio de los dos MSE es 0,1879 y el MSE de la media es 0,1421 (mm/día)². El IT informa de una correlación de errores de 0,51. Un método algo peor por separado podría combinar mejor con IDW. En 2026, además, los sesgos de HGB e IDW tienen signos opuestos (−0,071 y +0,059 mm/día, IT §4.7). En 2020–2025 ambos eran positivos.

**Petición.** Comparar cada nueva media con HGB + IDW en RMSE diario y MAE semanal de riego con IC pareados. Declarar el análisis exploratorio. Si se omite, circunscribir la conclusión al contraste con los dos componentes y retirar cualquier implicación de que el aprendizaje automático es necesario para combinar fuentes.

### 3.4. La validación espacial es razonable. La confirmación temporal tiene límites precisos

**Riesgo de selección y disponibilidad** · §§2.2–2.5, líneas 78–84 y 108–116. IT §§3.2, 4.7 y 8.

No encuentro evidencia escrita de que se incluya la PM de la estación objetivo en el entrenamiento de HGB-S0, los coeficientes o los vecinos. El ajuste interno agrupado por estación es apropiado. Usar vecinos contemporáneos es legítimo para reconstruir un día cerrado. Usar la altitud conocida tampoco constituye por sí mismo una fuga. Puede inducir un ajuste específico de la red. Quitarla mejora seis sitios y perjudica especialmente a IB08 e IB10. El seno y coseno del día junto con Ra también aportan información geográfica. Evitar la afirmación de que la ablación demuestra memorización.

Hay tres riesgos que sí afectan a lo que puede afirmarse.

1. **Selección.** La prueba previa hasta 2022 y las sucesivas consultas a 2020–2025 convierten ese intervalo en evaluación reutilizada. El IT §3.2 dice que nunca se miró el test para elegir nada. Restringir esa afirmación a los hiperparámetros de cada ajuste. La elección de la media como candidata sí aprovechó los resultados previos.
2. **Cronología.** El protocolo 03.5 se fechó el 30 de noviembre, una vez terminado octubre. Es compatible con una reserva retrospectiva de resultados. Documentar la primera extracción y el primer cruce con PM, junto al identificador de la versión de criterios. El IT §4.7 incluye además C3 con sensor. Explicar que queda fuera de la pregunta sin sensor y remitir a su resultado. Las pruebas posteriores ya no disponen de un 2026 intacto. Los meses nuevos de la línea 114 deben informarse aparte.
3. **Disponibilidad.** Una fuente que requiere la observación de hoy y otra que requiere un archivo retrospectivo tienen plazos distintos. El IT §4.7, O3, registra un RMSE de **0,526** al usar IDW del día anterior, frente a **0,388** con la contemporánea y **0,439** con HGB de archivo. Este resultado merece estar en el cuerpo. O2 da 0,462 para HGB con `historical_forecast`, sin evaluar por sí solo la combinación disponible el lunes por la mañana.

Según la documentación de [Historical Weather](https://open-meteo.com/en/docs/historical-weather-api), la selección automática combina IFS, ERA5 y ERA5-Land. La [serie de previsiones históricas](https://open-meteo.com/en/docs/historical-forecast-api) encadena las primeras horas de sucesivas ejecuciones. Evitar presentar una transición exacta por variable en 2017 sin metadatos o una serie compuesta como si fuera una emisión única disponible a la hora de decisión. La asimilación de observaciones cercanas en la rejilla limita la interpretación de «sin estación». No prueba que SiAR haya entrado en ella.

**Cambio exigido.** Separar reconstrucción histórica, estimación disponible a una hora de corte y pronóstico. El primer objetivo sustenta esta comunicación. Para afirmar utilidad operativa, usar las capturas previstas en O1 y 03.6, con hora local, proporción de días disponibles y regla de sustitución ante retrasos.

### 3.5. Superioridad media, equivalencia y relevancia práctica son decisiones diferentes

**Error inferencial** · §§2.4–2.5, tabla 2, líneas 90, 108–116, 164–180, 286, 310–312.

| Contraste de RMSE diario, enero–octubre de 2026 | Δ, mm/día | IC 95 % por bloques | IC 95 % por estación, *jackknife* |
|---|---:|---:|---:|
| Media − HGB, C1 | −0,052 | [−0,072, −0,032] | [−0,089, −0,014] |
| Media − IDW, C2 | −0,069 | [−0,093, −0,046] | [−0,114, −0,024] |
| HGB − PM con viento calibrado | −0,016 | [−0,050, +0,019] | [−0,092, +0,060] |

C1 y C2 satisfacen la regla original con sus estimaciones puntuales. Los intervalos admiten mejoras inferiores a 0,05 mm/día. La conclusión 3 lo expresa bien. La línea 286 es ambigua porque puede leerse como demostración de relevancia para H1 y H2 en 2026. Tampoco sus IC completos superan el margen exigido.

**Retirar «equivalente» de las líneas 286 y 312** o identificar el comparador, el margen y una prueba de equivalencia válida para ese contraste. Con PM calibrada, el *jackknife* de 2020–2025 va de −0,128 a +0,068. Los datos admiten ventajas importantes en ambos sentidos. El TOST aplicado a periodos de entrenamiento o a ERA5 responde a otras preguntas. Tampoco es correcto llamar equivalentes a dos métodos solo porque se redondeen a cifras parecidas.

**Dependencia.** Los 90 bloques estación–mes comparten episodios meteorológicos y observaciones de los vecinos. Los nueve modelos comparten gran parte del entrenamiento. Un *jackknife* que elimina las predicciones de un sitio deja ese sitio como vecino o entrenador de otros pliegues. Es útil para medir influencia en el resultado agregado, pero no simula su retirada de la red. Con diez meses no se estima la variación entre años. Especificar si el remuestreo de 2020–2025 estratifica por estación y si el RMSE se calcula sobre todas las filas o promediando RMSE por estación.

**Sensibilidad solicitada.** Mostrar los nueve Δ de C1 y C2 juntos, el promedio con igual peso por sitio y la influencia de retirar cada estación. Añadir una comprobación temporal que mantenga juntas las nueve series por fecha, por ejemplo, omitir un mes común cada vez en 2026 y un año común en 2020–2025. Informar el rango de resultados como sensibilidad. Mantener el IC previsto por protocolo.

**Multiplicidad.** Los 39 contrastes del programa no forman automáticamente una sola familia. Si la única afirmación primaria exige que C1 **y** C2 se cumplan, es una prueba de intersección–unión. No exigiría Bonferroni para esa conclusión conjunta. Para declaraciones individuales seleccionadas entre varios resultados, definir las familias y usar, por ejemplo, Holm, o conservar el carácter exploratorio. La prueba bilateral de signos con 8/9 da 0,0391 bajo independencia, supuesto discutible aquí. Además, las excepciones son diferentes, IB08 en C1 e IB02 en C2 (IT §4.7 y 08.2, E22). **La media supera a ambos a la vez en 7/9 estaciones**, según esos dos listados.

### 3.6. La métrica útil para el regante está peor documentada que la métrica diaria

**Alcance agronómico** · §§2.4, 3.3 y 3.5, líneas 91–104, 154, 203–219, 227–252 y 309–314.

El porcentaje semanal es un MAE normalizado por la media de la referencia. Está correctamente definido y evita dividir por cada semana de invierno. La tabla 3, sin embargo, no presenta el contraste central de la temporada de riego. En abril–septiembre la diferencia entre la media y HGB es aproximadamente **0,2 mm/semana** en 2020–2025 y **0,3** en 2026, a partir de valores redondeados. Los IC marginales de cada método no resuelven la incertidumbre de esa diferencia.

- Informar las diferencias pareadas media − HGB y media − IDW en mm/semana para las 1.348 y 212 semanas-estación. Indicar la regla del jueves de 08.2, línea 44. En esa misma nota, aclarar que el denominador se mantiene fijo para el IC porcentual.
- Corregir 08.2, línea 101. El intervalo 1,2–2,5 es el IC del MAE agregado por *jackknife*. **No es un rango entre fincas.** El rango observado por estación requiere nueve MAE individuales.
- La reponderación de 2026 no puede reconstruir noviembre y diciembre sin supuestos. Indicar qué meses tienen peso positivo. El IT §4.12 ya ofrece el contraste comparable de enero a octubre, 7,5 % frente a 6,9 % para HGB. Añadir los mm de ambas ventanas y repetir esa comparación para el sesgo diario antes de aconsejar recalibración. Comparar un modelo actualizado con el congelado en una ventana posterior si se quiere acreditar que actualizar ayuda.

**Riego.** El balance estima una necesidad neta teórica, corregida por almacenamiento, con plena dotación y parámetros tabulados. No se midieron aplicaciones, drenaje, estrés ni rendimiento. La línea 278 convierte esa simulación en un coste de agua observado. La tabla 4 presenta la media de |e|, mientras que el 10,2–29,2 % es el sesgo con signo en suelo franco-arenoso. Son magnitudes distintas. Para tomate y cítricos los valores absolutos son 12,6 y 29,9 %. Especificar si el sesgo es la media de cocientes o un cociente de sumas.

**B5.1–B5.3 fallaron.** Preservar ese resultado en el resumen. B5.1 exigía también el límite inferior del IC por encima del 5 % y B5.2 comparaba HGB específicamente con IDW y la vecina (IT §4.10, líneas 160–162). No equivale a ganar a todas las fuentes. Que 9,996 % no alcance 10 % importa para el protocolo y carece de resolución agronómica propia. Al incluir las 54 unidades cambia el veredicto de B5.2. Identificar las seis excluidas, la fracción de temporada imputada, la lluvia usada en los huecos y el tratamiento del tomate entre campañas. El relleno idéntico puede atenuar diferencias y alterar riegos posteriores.

El rango −2 a −12 % con lluvia de rejilla depende de la distribución diaria y del balance. Para afirmar que la lluvia pesa tanto como la ET₀, presentar para un cultivo la matriz de dos fuentes de ET₀ por dos fuentes de lluvia, con mm/año y sesgo, incluida la combinación PM local + lluvia de rejilla. De lo contrario, limitarse al cambio de signo observado y precisar a qué tratamientos se aplicó la variante de lluvia.

### 3.7. Reproducibilidad y licencias

**Documentación insuficiente para una réplica independiente** · Líneas 57–63, 72–78 y 318–322. IT §§2, 3.6, 9 y anexo D.

El archivo de criterios, las huellas SHA256 y la reproducción interna de 794.286 predicciones son fortalezas. La línea 320 generaliza ese control concreto a todas las predicciones. El [DOI de versión declarado](https://doi.org/10.5281/zenodo.25065552) no se pudo comprobar en esta revisión. Esto no demuestra que sea inválido. El IT 0.2 y la comunicación 0.7.1 citan la misma versión, aunque el índice del IT termina en 08.1 y 09. Confirmar que el depósito incluye 08.2, la figura, los datos congelados necesarios y el texto al que corresponde.

- Añadir una ruta mínima desde la instantánea hasta tablas 1a, 1 y 2, figura 1 y tabla 4. El anexo D ofrece ejemplos, omite la ejecución explícita de 03.5 y 08.2 y solo muestra la descarga 2020–2025. Una descarga actual de `best_match` no garantiza que se recupere la serie evaluada.
- Definir el cociente mensual de viento, distinguiendo cociente de medias y media de cocientes, tratamiento de calmas, días comunes y ponderación por estación. Especificar unidades del viento, conversión, controles de calidad que excluyen filas, hiperparámetros de Ridge y si se estandariza dentro de cada pliegue. El IT §2.2 enumera 2.736 registros en 2026 y 2.664 PM válidas. Localizar los 72 descartes por estación y mes. Aclarar también la población de las 70.861 comparaciones con EtPMon frente a las 67.721 PM válidas de las nueve activas hasta 2025.
- El desfase horario de verano está bien declarado. El inventario E21 justifica por qué faltan variables para recalcularlo. No sustituir el producto por una previsión para imitar la prueba. Para revista, medir la sensibilidad en una muestra horaria homogénea si se obtiene.

**Condiciones de reutilización.** No identifico un impedimento para comunicar estos resultados a partir de lo escrito. El [aviso de SiAR](https://servicio.mapa.gob.es/siarweb/avisoLegal) admite la reutilización comercial y no comercial y exige mantener la atribución y, cuando proceda, la fecha y los metadatos. Los [términos de Open-Meteo](https://open-meteo.com/en/terms) distinguen la licencia CC BY 4.0 de los datos del acceso gratuito a la API, limitado a usos no comerciales. Mantener esa distinción también en el encabezado de la línea 296. Conservar la atribución de [AEMET](https://www.aemet.es/es/nota_legal). Para SIGPAC, adjuntar la ficha de la capa exacta de agosto de 2026 y la versión de la licencia compartida que se declara. El [servicio IDEIB](https://ideib.caib.es/geoserveis/rest/services/public/GOIB_SIGPAC_IB/MapServer) identifica a FOGAIBA, pero por sí solo no me ha permitido confirmar esa versión. Separar en el depósito datos ajenos, derivados propios y agregados sujetos a condiciones específicas.

## 4. Observaciones menores

| Localización | Tipo | Corrección o sugerencia |
|---|---|---|
| Líneas 13, 19, 282 y 310 | Error de alcance | La vecina es una fuente directa. En abril–septiembre de 2026 obtiene 7,4 %, mejor que el 7,8 % del coeficiente mensual. En 2020–2025 empata por redondeo con Ridge en RMSE diario. Precisar métrica, conjunto y periodo al decir «la peor». |
| Líneas 27 y 95–102 | Precisión agronómica | Kc × ET₀ estima ETc en condiciones estándar. La dosis también depende de lluvia efectiva, almacenamiento y manejo. Remitir al [balance FAO-56, capítulo 8](https://www.fao.org/4/x0490e/x0490e0e.htm). |
| Líneas 67–76 | Claridad | Separar «sensor en la finca» de «datos externos requeridos». La vecina también requiere SiAR del día. Sustituir «nada» por la información concreta. |
| Líneas 154 y 203 | Presentación | Separar IC por bloques e IC por estación en dos columnas inequívocas. Cambiar «todo el año» por «periodo completo disponible» en 2026. |
| Líneas 178 y 190 | Convención de signo | Cuando se habla de ventajas positivas en IB08 e IB10, identificar el minuendo. La tabla 2 usa HGB menos comparador. Evitar extremos redondeados a −0,0 en la línea 242. |
| Líneas 192–199 y figura 1 | Cotejo y preferencia | El recuento de cinco victorias de la media concuerda con la imagen. Se distinguen las seis fuentes. Conservar la explicación de las barras grises. Enumerar los sitios donde IDW supera a HGB (IB03, IB04, IB05, IB06 e IB11), y separar esa descripción de la ubicación geográfica. Corregir «Calviá» a «Calvià». Verificar la referencia a PNG frente al WebP facilitado. |
| Manuscrito, línea 246, e IT 04b, línea 285 | Error de unidad | El p90 de HGB corresponde a errores anuales por estación-año. No es el peor caso, una probabilidad de futuro ni la cola del error semanal. |
| Línea 294 | Preferencia editorial | Trasladar 06 y 06.1 al suplemento. El IT §8 es anterior y aún los presenta en curso. Explicar la diferencia de versiones y no mezclar los dos porcentajes del coeficiente mensual sin indicar si cambia la cohorte. |
| Líneas 3–7, 40, 301, 359–360 y 397–450 | Preparación del envío | Retirar instrucciones internas, pendientes y comentarios de edición. Conservar la trazabilidad de las cifras en el suplemento. Si se retira 09, revisar también las frases sobre exposición, deriva y cobertura en los dos idiomas. |

**Preferencia de redacción.** Reducir la discusión a tres preguntas. ¿Qué mejora al combinar? ¿Qué puede obtenerse sin la red del día? ¿Cuánto cambia el balance? Conservaría la figura 1 y movería el detalle de las tres familias de intervalos al suplemento. En la tabla principal daría prioridad a C1 y C2 sobre H1 y H2.

## 5. Novedad frente a la literatura

**Novedad aplicada moderada.** La corrección de ET₀ de reanálisis con aprendizaje automático, la transferencia espacial, la interpolación y la fusión de fuentes tienen precedentes. En la búsqueda dirigida no he identificado una réplica exacta que reúna la misma comparación balear, el promedio fijo, la reserva temporal y el balance por cultivos. Evitaría reivindicar prioridad mundial.

| Antecedente contrastado | Implicación para el manuscrito |
|---|---|
| [Paredes et al. (2018)](https://doi.org/10.1016/j.agwat.2018.08.003), ERA-Interim en 24 estaciones portuguesas | La corrección aditiva trimestral recomendada y el multiplicador mensual transferido de este artículo pertenecen a la misma familia de soluciones sencillas. No son el mismo estimador. Corregir líneas 31 y 278. |
| [Garcia-Prats et al. (2023)](https://doi.org/10.1016/j.agwat.2023.108415) y [Garcia-Prats et al. (2025)](https://doi.org/10.1016/j.ejrh.2025.102531) | Ya hay cartografía diaria con redes agrícolas y comparación con AgERA5 y ERA5-Land en Júcar y Sicilia. La IDW de ET₀ es un comparador operativo sencillo. No representa toda la interpolación espacial. |
| [Veysi et al. (2025)](https://doi.org/10.1061/JIDEDH.IRENG-10487), *Journal of Irrigation and Drainage Engineering* 151(4) | **Referencia ausente de alta prioridad.** Corrige ET₀ diaria de ERA5 con cinco modelos de IA y 14 estaciones costeras del Caspio, 2003–2023. Coinciden la corrección del sesgo, la referencia calculada y el contexto costero. |
| [Tunca et al. (2026)](https://doi.org/10.3390/agronomy16020253), métodos, partición de datos | **Cita mal encuadrada en la línea 31.** Entrenaron en 1981–2000 y probaron en 2001–2010 sobre las mismas 33 estaciones. Sirve para ERA5-Land y aprendizaje automático, no para acreditar transferencia a estaciones excluidas. |
| [Fan et al. (2019)](https://doi.org/10.1016/j.agwat.2019.105758) y [Raimondi, Bonato y Maucieri (2026)](https://doi.org/10.1016/j.eja.2026.128132) | Separar transferencia espacial de corrección de reanálisis. El segundo trabajo considera lugares y años no vistos en 16 estaciones del Véneto con entradas limitadas. Añadirlo por su relación con el diseño. |
| [EVAonline (2026)](https://doi.org/10.1016/j.envsoft.2026.107113) | Existe fusión multifuente de ET₀ con filtro de Kalman adaptativo en Brasil. La comparación pertinente aquí es cuánto aporta una regla muy sencilla y transparente dentro de una red agrícola. |
| [Medina y Tian (2020)](https://doi.org/10.5194/hess-24-1011-2020) y [Yang et al. (2021)](https://doi.org/10.5194/hess-25-4773-2021) | Dan contexto a la previsión y a la corrección de entradas. No validan el uso prospectivo del archivo en Baleares. Bastaría una frase si se conserva esa perspectiva. |

Para resolver el pendiente de la línea 359, [IFAPA, *Recomendaciones semanales de riego. Provincia de Sevilla*, 1–7 de diciembre de 2020](https://www.juntadeandalucia.es/agriculturaypesca/ifapa/servifapa/index.php/registro-servifapa/c92748c2-cee7-4b91-a83a-26a4eae3b4d6/download), acredita la existencia de asesoramiento semanal en España. No acredita que todas las explotaciones baleares operen con esa periodicidad. Completar en el IT [Moratiel, Martínez-Cob y Latorre (2013), NHESS 13, 1401–1410](https://doi.org/10.5194/nhess-13-1401-2013). Evitar extrapolar su incertidumbre instrumental a emplazamientos sin verificar.

## 6. Preguntas a los autores

1. ¿En qué momento se consultaron por primera vez los errores de enero–octubre de 2026 y qué documento permite comprobar que la media y sus dos contrastes ya estaban fijados?
2. ¿Al excluir una estación en el *jackknife* se eliminan únicamente sus filas de evaluación o se rehacen entrenamiento, calibración e IDW para las ocho restantes?
3. ¿Cuánto cambian C1 y C2 al ponderar igual cada estación y al retirar por separado IB08 e IB10? ¿Qué ocurre con las dos medias sencillas propuestas?
4. ¿Cómo se calcula exactamente el factor de viento para cada mes y pliegue? ¿En qué estaciones se han comprobado exposición, altura, mantenimiento y cambios de instrumental?
5. ¿Cuántas semanas completas se pierden por estación y qué demanda tenían los días descartados según una fuente disponible? ¿Se concentran en verano los seis estación-años excluidos?
6. ¿Qué riego de referencia, en mm, corresponde al 39,2 % de error de viña en IB05 en 2024? ¿Fue exceso o defecto? ¿Qué parte del cambio aparece al sustituir solo la lluvia?
7. ¿Qué valor habría podido obtener de verdad un agricultor a las 08:00 del lunes, y para cuántas semanas? Si aún no se sabe, ¿aceptan formular el estudio como reconstrucción retrospectiva?

## 7. Condiciones para aceptar la comunicación

**Imprescindibles para una nueva evaluación**

1. Corregir las conclusiones de distancia, equivalencia, causalidad y agua aplicada en ambos resúmenes, discusión y conclusiones. Hacer visibles los tres resultados negativos de riego.
2. Presentar juntos los dos grupos de islas, los nueve pares de resultados de C1/C2 y la sensibilidad a un mes común omitido. Separar el protocolo original del criterio de relevancia más estricto.
3. Dar los contrastes semanales de abril–septiembre en mm, con incertidumbre pareada. Distinguir sesgo firmado y error absoluto en la tabla de riego, e identificar las unidades excluidas.
4. Incorporar las mezclas sencillas o limitar la afirmación de superioridad a los dos componentes probados. Incluir O3 para explicitar el efecto del retraso de la red.
5. Completar la definición de la calibración del viento, la cronología de 2026, las referencias corregidas y la versión reproducible del suplemento.

**Para una revista que aspire a generalizar el resultado** pediría además validación con ubicaciones independientes y cobertura de distancias cortas, varios periodos nuevos, comparación de mezclas con idéntica información y evaluación a hora fija si hay una recomendación operativa. Una campaña con lisímetro o riego medido solo sería necesaria si se amplía la pregunta hacia validación física o ahorro real.

### Redacción propuesta para la conclusión principal

> En las nueve estaciones SiAR de Baleares evaluadas por exclusión espacial, la media de HGB e IDW redujo en enero–octubre de 2026 el RMSE diario frente a HGB en 0,052 mm/día y frente a IDW en 0,069 mm/día. Los intervalos admiten mejoras inferiores a 0,05 mm/día. Entre abril y septiembre de 2026, el error absoluto medio de la suma semanal fue de 1,7 mm con la media, 2,0 con HGB y 2,1 con IDW. En el balance de 2020–2025 no se detectó una reducción concluyente del error de riego anual de la media frente a HGB. La utilidad de la combinación depende de disponer de datos contemporáneos de la red.

## 8. Destino editorial

**Primera opción · [41 Congreso Nacional de Riegos, Pamplona](https://aeryd.es/).** La decisión sobre qué fuente utilizar en una red insular y cuánto cambia un balance de riego es pertinente para técnicos y gestores. Para este formato mantendría Baleares como único caso principal, una figura por estación y dos tablas de resultados. La comparación con AEMET puede quedar como análisis complementario.

**Segunda opción · *Spanish Journal of Agricultural Research*.** Tendría sentido con una exposición metodológica completa, las sensibilidades anteriores y una interpretación regional acotada. Para *Agricultural Water Management* priorizaría un artículo posterior centrado en la transferencia entre redes y el efecto sobre decisiones de riego verificables. La repetición de más algoritmos sobre las mismas nueve estaciones aportaría menos que una validación independiente a la hora real de decisión.

*Fuentes externas consultadas el 13 de diciembre de 2026. La valoración editorial y las condiciones de aceptación son recomendaciones del revisor.*
