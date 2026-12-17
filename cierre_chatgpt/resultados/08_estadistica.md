# Encargo 8 · Auditoría estadística de Capitulo-2

**Fecha:** 2026-12-17  
**Modelo:** OpenAI GPT-6 (Codex)

## Dictamen

**La estación entera debe ser la unidad de incertidumbre cuando se quiere generalizar a ubicaciones nuevas.** Seis años de una estación aportan información sobre su comportamiento, pero comparten características del sitio. En la simulación con estaciones independientes entre sí, el IC95 de bloques estación-año incluyó la diferencia verdadera en **59,9–65,4 %** de las repeticiones, según la métrica y el número de estaciones. El modelo mixto con solo intercepto por estación fue aún más optimista, con **22,9–23,6 %** de cobertura. El jackknife con corrección t alcanzó **94,1–95,5 %** y el jerárquico alcanzó **89,7–94,7 %**.

Con **9 estaciones**, usaría como principal el **jackknife de estación entera con t de 8 grados de libertad** para conservar la métrica agregada del proyecto. Con **126 estaciones**, usaría el **bootstrap pareado de estaciones enteras**, con el jackknife-t como comprobación. Si se pretende generalizar también a años nuevos y el contraste cambia al mismo tiempo en muchas estaciones, hace falta incorporar el calendario compartido al diseño. En esa situación, tener más sitios puede dar una falsa sensación de precisión.

Revisé el código y los resultados publicados en [Capitulo-2, commit auditado](https://github.com/lependens/Capitulo-2/commit/1ac2d7229400bc0abd4aec696deed25086ae7fbb). Ejecuté funciones extraídas de ese commit sobre casos pequeños con resultado comprobable y ejecuté una simulación independiente. Las cifras de estudios reales que se citan proceden de sus resultados publicados. La simulación utiliza exclusivamente datos sintéticos.

## 1. Qué hace el código y dónde falla

| Método | Comprobación |
|---|---|
| **Bootstrap pareado estación-año del 03.2 y 06** | La implementación calcula bien la diferencia de RMSE global, A menos B. Los dos métodos usan las mismas filas y los mismos bloques sorteados. Cada réplica acumula los errores al cuadrado y los recuentos, calcula las dos raíces y resta. El fallo es de **inferencia** para estaciones nuevas. El sorteo trata cada estación-año como intercambiable con cualquier otro y permite que distintos años del mismo sitio cuenten como evidencia independiente. El 06 toma la decisión principal con este IC. [03.2, loso_common.py, líneas 229–252](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/03_2_loso_openmeteo_ml/loso_common.py#L229-L252) · [03.2, report.py, líneas 203–240](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/03_2_loso_openmeteo_ml/report.py#L203-L240) · [06, run.py, líneas 547–594](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/run.py#L547-L594) · [03.4, report.py, líneas 140–157](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/03_4_agera5/report.py#L140-L157) |
| **`weekly_mae_delta_ci` del 06 y `weekly_ci` del 06.1, reutilizado por 06.2** | El cálculo es correcto para semanas completas y pareadas. Primero suma las ET0 diarias de lunes a domingo, luego toma el error absoluto de cada suma. El delta en puntos es `100 × (suma de errores absolutos A − suma de errores absolutos B) / suma de ET0 semanal de referencia`. El denominador se recalcula en cada réplica. El 06.1 añade el IC90 a partir de las mismas réplicas. Persisten los problemas de independencia entre años de una estación. En la rama peninsular de confirmación de 2026, estas funciones usan un bloque por estación al haber un solo año; la rama balear post hoc del 06.1 usa estación-mes para ese periodo. [06, run.py, líneas 782–809](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/run.py#L782-L809) · [06.1, informe.py, líneas 46–64 y 286–306](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_1_limpieza_hgb/informe.py#L46-L64) · [06.1, baleares.py, líneas 148–197](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_1_limpieza_hgb/baleares.py#L148-L197) · [06.2, informe062.py, líneas 376–395 y 444–447](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_2_sesgo_sitio/informe062.py#L444-L447) |
| **Validación de semanas** | `weekly_abs` y `weekly_sums` comprueban que hay siete filas, sin comprobar siete fechas distintas ni exigir valores finitos antes de sumar. Reproduje dos casos: pasan seis fechas distintas con una duplicada, y una predicción diaria ausente se omite de la suma mientras sigue contando para el criterio de siete filas. Sin semanas válidas o con referencia semanal total cero, las funciones de IC tampoco ofrecen una salida explícita para el caso. Las cohortes principales aplican filtros de valores finitos aguas arriba, por lo que estos casos son fallos comprobados de las funciones bajo entradas anómalas y su impacto en las cifras publicadas queda sin demostrar. [06, run.py, líneas 530–544 y 782–809](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/run.py#L782-L809) · [06.1, informe.py, líneas 249–264](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_1_limpieza_hgb/informe.py#L249-L264) · [06.2, informe062.py, líneas 80–88 y 349–367](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_2_sesgo_sitio/informe062.py#L80-L88) |
| **`hier_boot` diario y `hier_weekly` semanal** | Implementan el esquema anunciado. Cada aparición de una estación se sortea con reemplazo y recibe su propio sorteo de años completos, con los dos métodos juntos. La estadística mantiene el peso de los días o de la ET0 de referencia, de modo que usar la estación como unidad del sorteo no implica dar el mismo peso final a todas. El IC percentil puede quedarse corto con 9 estaciones. Además, los años se sortean por separado en cada estación, así que este esquema no conserva una anomalía regional del mismo año. Para generalizar a estaciones nuevas con el calendario de evaluación fijo, sortear solo estaciones enteras responde directamente a esa pregunta. [06, run.py, líneas 832–850](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/run.py#L832-L850) · [06.1, informe.py, líneas 67–89](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_1_limpieza_hgb/informe.py#L67-L89) |
| **Jackknife de estaciones** | Es correcto para la diferencia de RMSE. Quita una estación completa cada vez, estima el error estándar con la dispersión de esos resultados y centra el intervalo t en la diferencia con todas las estaciones. Usa el número real de estaciones, aunque el comentario mencione 9. Verifiqué el cálculo a mano en un ejemplo de bloques desiguales. Conviene devolver un diagnóstico para una sola estación, donde el cálculo queda indefinido. El IC sigue siendo aproximado para diferencias de RMSE y puede sufrir si un sitio domina el conjunto. El 06 invierte correctamente el signo y los límites para informar HGB-S0 menos PM_VIENTO. [08, run.py, líneas 223–233 y 245–271](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/08_robustez_comunicacion/run.py#L223-L233) · [06, run.py, líneas 812–827](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/run.py#L812-L827) |
| **TOST de equivalencia** | La regla de que el IC90 quede completamente dentro del margen bilateral es correcta para TOST al 5 % **si el IC está calibrado**. El 06 usa ±0,05 mm/día en RMSE y el 06.1/06.2 usa ±5 puntos de MAE semanal relativo a la referencia. Son escalas distintas. «Equivalente o mejor» es la regla compuesta prerregistrada y puede cumplirse por cualquiera de las dos vías. Puede haber una diferencia detectable y aun así equivalencia práctica, como en H62.2. El problema es usar un IC demasiado estrecho para declarar equivalencia. [06, run.py, líneas 547–554 y 587–595](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/run.py#L547-L554) · [06.1, informe.py, líneas 92–104](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_1_limpieza_hgb/informe.py#L92-L104) · [06.2, informe062.py, líneas 385–395](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_2_sesgo_sitio/informe062.py#L385-L395) · [Lakens, 2017](https://doi.org/10.1177/1948550617697177) |
| **Modelo mixto del 06** | Ajusta por REML el modelo descrito. El intercepto deja variar cuánto error tienen ambos métodos en una estación, pero obliga a compartir la misma diferencia A−B entre estaciones y deja los residuos sin estructura temporal ni de pareja estación-semana. El código aplica cuantiles normales. Además **usa el IC aunque el ajuste no converja**. En H6.3 a 100 km se publicaron IC y valor p con `convergio: false`; este caso quedó marcado con un veredicto mixto. Otro problema de interpretación es que cambia de RMSE diario a MAE semanal absoluto y etiqueta el cambio como sensibilidad del veredicto. Esa comparación también cambia la pregunta. [06, run.py, líneas 853–868 y 886–904](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/run.py#L853-L904) · [Resultado de H6.3 a 100 km](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/results/interpretation.json#L1740-L1790) · [Barr et al., 2013](https://doi.org/10.1016/j.jml.2012.11.001) |

**H62.5 mide otra cosa.** Su 89,8 % es la proporción de semanas cuya ET0 de referencia cayó dentro de la banda prevista. Los IC95 publicados [88,8; 90,8] y [87,5; 91,9] cuantifican la incertidumbre de esa proporción, con los márgenes mensuales `q(m)` ya fijados. `cov_ci` calcula correctamente aciertos divididos por semanas en cada réplica y comparte las limitaciones de los dos sorteos. Hay un caso de borde adicional. Si el mes carece de `q`, la comparación con límites ausentes registra un fallo de cobertura. Lo reproduje con un mes sin calibración. Tampoco se validan explícitamente predicciones semanales positivas ni límites finitos al construir `q` y evaluar la banda. No encontré evidencia de que esto afectara al resultado publicado. Si en un nuevo estudio se quiere incorporar la incertidumbre del ajuste de `q`, hay que repetir su calibración dentro de cada réplica sin perder la separación entre desarrollo y prueba. La simulación de abajo mide los IC de **diferencias entre métodos**, con verdad cero. [06.2, informe062.py, líneas 198–251](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_2_sesgo_sitio/informe062.py#L198-L251) · [06.2, README, líneas 171–181](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_2_sesgo_sitio/README.md#L171-L181)

## 2. Simulación de cobertura

Un IC95 bien calibrado debería incluir la diferencia verdadera en unas 95 de cada 100 repeticiones. Generé **1.500 conjuntos por escenario**, con **2.000 sorteos por bootstrap**, seis años de 52 semanas completas y 9 o 126 estaciones. El RMSE sintético poblacional fue de **0,625 mm/día por método** en el escenario base, del orden de los resultados del 06. Ambos métodos reciben la misma referencia diaria estacional y un componente de error común. La diferencia tiene un componente persistente propio de la estación, un componente estación-año y un residual con autocorrelación diaria. El diseño es simétrico al intercambiar A y B, por lo que la diferencia verdadera de RMSE y de MAE semanal es cero. El segundo escenario añade una oscilación anual de la ventaja de A sobre B compartida por toda la red. Su objetivo sigue siendo una diferencia media de cero al generalizar a **otros años**. [06, escala real del error](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/README.md#L121-L130)

### Cobertura de los IC95 de la diferencia (%)

| IC95 | Métrica | 9, base | 126, base | 9, año compartido | 126, año compartido |
|---|---|---:|---:|---:|---:|
| Bloques estación-año | RMSE diario | 59,9 | 65,1 | 60,2 | 41,3 |
| Bloques estación-año | MAE semanal relativo | 61,1 | 65,4 | 60,4 | 39,9 |
| Jerárquico estación → año | RMSE diario | 89,7 | 94,7 | 87,3 | 71,1 |
| Jerárquico estación → año | MAE semanal relativo | 90,4 | 94,5 | 87,1 | 70,5 |
| Bootstrap estación entera, percentil | RMSE diario | 86,5 | 93,4 | 84,2 | 68,2 |
| Bootstrap estación entera, percentil | MAE semanal relativo | 87,1 | 93,6 | 83,9 | 67,5 |
| Jackknife estación entera, t | RMSE diario | 94,7 | 94,1 | 92,0 | 68,8 |
| Jackknife estación entera, t | MAE semanal relativo | 95,5 | 94,1 | 93,2 | 68,6 |
| Mixto, intercepto, normal | MAE semanal absoluto | 23,6 | 22,9 | 22,1 | 11,9 |
| Mixto, intercepto y pendiente, normal | MAE semanal absoluto | 91,5 | 93,9 | 88,1 | 68,0 |
| Mixto, intercepto y pendiente, t | MAE semanal absoluto | 95,5 | 94,1 | 92,9 | 68,5 |
| t sobre la diferencia media semanal de cada estación | MAE semanal absoluto | 95,5 | 94,1 | 92,9 | 68,5 |

Fuente de las tablas de esta sección: simulación reproducible del apéndice. Con 1.500 repeticiones, el margen de Monte Carlo al 95 % es aproximadamente ±1,1 puntos cerca de una cobertura del 95 % y como máximo ±2,5 puntos. Las diferencias pequeñas entre métodos cercanos a 95 % no permiten ordenar su calidad. El ancho medio del IC95 de RMSE con 126 estaciones en el escenario base fue **0,024 mm/día** por bloques estación-año y **0,051 mm/día** por el jerárquico. Más réplicas de bootstrap reducirían el ruido del cálculo del percentil, mientras que la dependencia que se ignora al sortear los bloques seguiría presente.

### Equivalencia y su margen

Hice una segunda comprobación con el efecto verdadero situado **justo en el límite superior** del margen. Ahí una prueba de equivalencia bien calibrada no debería declarar equivalencia en más de aproximadamente 5 % de las repeticiones. En el escenario base:

| IC90 que alimenta la decisión | Falsa equivalencia, 9 estaciones | Falsa equivalencia, 126 estaciones |
|---|---:|---:|
| RMSE, bloques estación-año, margen +0,05 mm/día | 13,5 % | 21,3 % |
| RMSE, jerárquico, margen +0,05 mm/día | 1,5 % | 4,9 % |
| RMSE, estación entera, margen +0,05 mm/día | 2,5 % | 5,5 % |
| Semanal, bloques estación-año, margen +5 puntos | 22,1 % | 21,0 % |
| Semanal, jerárquico, margen +5 puntos | 7,1 % | 4,9 % |
| Semanal, estación entera, margen +5 puntos | 8,2 % | 4,9 % |
| Semanal, jackknife-t, margen +5 puntos | 5,1 % | 5,0 % |

Con 9 estaciones, el margen diario era estrecho para la dispersión simulada. Solo 75 de 1.500 IC90 jerárquicos quedaron dentro de ±0,05 mm/día incluso con diferencia verdadera cero. Su baja tasa de falsa equivalencia en el borde acompaña esa baja capacidad para demostrar equivalencia. Con un año compartido y 126 estaciones, hasta el procedimiento jerárquico declaró falsa equivalencia en el **19,3 %** para RMSE y **19,7 %** para el semanal.

## 3. Qué cambia al permitir que el método tenga una pendiente distinta por estación

Una estación puede tener mucho error con ambos métodos y aun así favorecer siempre a A, mientras que otra favorece a B. El intercepto solo permite la primera diferencia: cuánto error hay en general. La pendiente aleatoria permite también que cambie cuánto gana A frente a B. En sintaxis de `statsmodels`, la ampliación es `mixedlm("ae ~ a", long, groups=long["st"], re_formula="~a")`. Un ajuste longitudinal más completo debe preservar las parejas A/B de estación-semana y contemplar la persistencia de los residuos y los años compartidos. Una forma directa de preservar la pareja es modelar primero `AE_A − AE_B` por estación-semana e incluir un efecto de estación para esa diferencia. [Barr et al., 2013](https://doi.org/10.1016/j.jml.2012.11.001)

Comparé ambos ajustes **sobre el mismo MAE semanal absoluto**. En el panel equilibrado simulado usé la solución REML de los dos modelos. Con 9 estaciones, añadir la pendiente elevó la cobertura del **23,6 al 91,5 %** usando la misma aproximación normal y al **95,5 %** al usar t con 8 grados de libertad. El ancho medio pasó de **0,203** a **1,303 mm/semana** con cuantiles normales. Con 126 estaciones pasó de **0,055** a **0,365 mm/semana**, y la cobertura del **22,9 al 93,9 %**. El cambio de cobertura se debe sobre todo a permitir que la ventaja varíe por estación. La t marca una diferencia adicional con 9 estaciones. Hubo 2 ajustes de pendiente en el límite de varianza en el escenario base de 9 estaciones y 5 con año compartido. Las cifras incluyen esos ajustes restringidos. La igualdad con la t de medias pareadas en esta simulación se explica por el panel equilibrado y por ser infrecuente alcanzar ese límite.

## 4. Qué implican los resultados publicados

- **03.2, Baleares.** El propio estudio 08 ya calculó la sensibilidad para H1 y H2. En H1, el IC95 de bloques es [−0,069; −0,029] y el jackknife da [−0,101; +0,002] mm/día. En H2 pasa de [−0,084; −0,018] a [−0,115; +0,013]. Ambos efectos observados favorecen HGB, pero con esos jackknives la superioridad sobre AHC y sobre la estación vecina queda abierta. La comparación con IDW ya era incierta, y la de HGB frente a Ridge sigue excluyendo cero con el jackknife. El artefacto citado no contiene una reevaluación por estación de H3 y H4. [08, tabla E2](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/08_robustez_comunicacion/results/e2_ic_por_estacion.csv) · [03.2, decisiones](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/03_2_loso_openmeteo_ml/results/decision.json)
- **06, Andalucía y Extremadura.** La ventaja de la media frente a HGB-S0 se mantiene con el jerárquico. Frente a IDW el intervalo jerárquico cruza cero. También cruzan cero los de HGB frente a IDW a 75 y 100 km y los de terreno, incluidas las estaciones de más de 400 m. En H6.5 el IC90 jerárquico de AgERA5 [−0,0384; +0,0183] queda dentro de ±0,05 mm/día, por lo que la conclusión de equivalencia resiste esa sensibilidad. El cruce declarado de 100 km es la primera distancia ensayada que cumple un umbral en la **estimación puntual**. El IC adjunto corresponde a la diferencia de error en esa distancia y no cuantifica la incertidumbre de la ubicación del cruce. [06, README, líneas 132–156](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/README.md#L132-L156) · [06, definición del cruce](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/run.py#L575-L583) · [06, IC90 de H6.5](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_andalucia_extremadura/results/interpretation.json#L1896-L1923)
- **06.1/06.2.** H61.1 conserva su mejora con el jerárquico. En H61.2 queda la equivalencia, mientras la superioridad semanal es incierta. H61.3 pierde la evidencia de mejora con el jerárquico. En 06.2, H62.1, H62.3 y H62.4 conservan el signo favorable, y H62.2 sigue siendo equivalente con el margen de ±5 puntos pese a un error observado ligeramente mayor. La protección de exigir ambas pruebas para llamar un resultado «sólido» ayuda, aunque las decisiones que aún dependen solo de `cumple` heredan el IC principal de bloques. [06.1, resultados y regla, líneas 158–168](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_1_limpieza_hgb/README.md#L158-L168) · [06.1, informe.py, líneas 211–223](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_1_limpieza_hgb/informe.py#L211-L223) · [06.2, resultados y regla, líneas 171–183](https://github.com/lependens/Capitulo-2/blob/1ac2d7229400bc0abd4aec696deed25086ae7fbb/studies/06_2_sesgo_sitio/README.md#L171-L183)

## 5. Método principal para el próximo estudio

| Diseño | Principal | Comprobación |
|---|---|---|
| **9 estaciones, como Baleares** | Jackknife pareado, dejando fuera una estación completa y usando t con 8 grados de libertad para la diferencia global de RMSE diario o MAE semanal relativo. Si se elige de antemano como objetivo el MAE absoluto de una estación típica con el mismo peso para cada sitio, usar t sobre las 9 diferencias medias por estación. | Mostrar los 9 contrastes y la estimación al sacar cada estación. Revisar la influencia de cada isla cuando corresponda. Si una sola estación cambia la decisión o el IC cruza el margen, comunicar que la red disponible deja la conclusión abierta. La prueba de signos puede responder cuántos sitios favorecen a A, una pregunta diferente de cuánto cambia el error medio. |
| **126 estaciones, como el 06.1** | Bootstrap pareado de estaciones enteras, con todos sus años juntos, recalculando el contraste y su denominador en cada réplica. Esto apunta a estaciones nuevas bajo el calendario de evaluación y mantiene el criterio de ponderación del estudio. | Informar también el jackknife-t. Usar el jerárquico estación → año como sensibilidad cuando tenga sentido tratar los años como variación local e independiente entre sitios. Si el objetivo es comparar el rendimiento en años nuevos con efectos climáticos compartidos, usar una validación con años completos externos y un diseño cruzado estación × año o geografía × año, y reconocer que solo hay seis años para estimar la variación temporal. |

Fijaría antes de mirar el TEST **una métrica principal** para la decisión de riego. El MAE de la suma semanal es la opción natural si la decisión se toma por semanas. Fijaría también el margen práctico en esa misma escala. Para equivalencia, usaría el IC90 de la misma unidad de inferencia que para superioridad. Si la pregunta concreta es si un método es aceptable siempre que su error no aumente más del margen, la formulación directa para un estudio futuro es **no inferioridad unilateral**. Los IC de este encargo condicionan las predicciones a los modelos ajustados. Si la pregunta abarca repetir todo el entrenamiento o la selección, hace falta una validación externa o repetir ese proceso dentro de un diseño apropiado. Los entrenamientos LOSO se solapan y pueden inducir dependencia entre resultados de estaciones. [Cameron y Miller, 2015](https://doi.org/10.3368/jhr.50.2.317) · [Bengio y Grandvalet, 2004](https://jmlr.org/papers/v5/grandvalet04a.html)

## Apéndice reproducible

- El panel tiene (6 × 52 × 7) días por estación. Los errores diarios son `eA = común + contraste/2` y `eB = común − contraste/2`. El común tiene media 0,20 mm/día, un sesgo por estación de desviación 0,20 y un AR(1) de desviación 0,45 y correlación 0,60. El contraste tiene desviaciones de 0,30 por estación, 0,20 por estación-año y 0,55 para un AR(1) con correlación 0,70. El escenario compartido añade una desviación de 0,15 mm/día al contraste anual de toda la red. La referencia positiva oscila con la estación del año y la escala de cada sitio. No hay semanas perdidas, años bisiestos, reentrenamiento ni ajuste del generador a los residuos reales. Los porcentajes son estimaciones para estos escenarios.
- El bootstrap usa los mismos cálculos de percentiles y agregación que los auditados, con un generador distinto del de NumPy. Las comprobaciones con las funciones originales verificaron el RMSE y los IC con tamaños de bloque distintos, el MAE semanal, el jackknife, el interior estricto del margen TOST y los casos de semanas duplicadas o con datos ausentes.
- Para el borde TOST diario se multiplican los errores de A por `1 + 0.05/RMSE_poblacional`. En el semanal se aumenta la pérdida absoluta de A en `0.05 × PM_semanal`. Esto desplaza cada diferencia semanal relativa en cinco puntos exactos y deja la referencia igual.
- El ajuste REML equilibrado aprovecha que las medias A y B de cada estación ofrecen dos direcciones, nivel medio y diferencia. La varianza residual se estima conjuntamente con la del nivel. Al añadir la pendiente se permite una matriz de varianzas y covarianzas entre ambas direcciones. El código restringe esa matriz a valores admisibles. Así se compara la misma respuesta sin depender de un optimizador en cada repetición. Para el ajuste mixto real, instancias con problemas de convergencia deben figurar como tales en el veredicto.
- Copia el bloque siguiente en `sim.mjs` y ejecútalo con Node.js 24.22.3. Comandos: `node sim.mjs 9 0 1500 2000`, `node sim.mjs 126 0 1500 2000`, `node sim.mjs 9 0.15 1500 2000` y `node sim.mjs 126 0.15 1500 2000`. La salida da los recuentos `ok` (IC95), `ok90` (IC90), `equiv0` (equivalencia con efecto cero) y `false_equiv` (equivalencia en el borde), cuando corresponden. «width» es el ancho medio en la unidad de cada métrica.

<details>
<summary>Código de la simulación</summary>

```javascript
import assert from 'node:assert/strict';

const [n = 9, shared = 0, R = 1500, B = 2000] = process.argv.slice(2).map(Number);
const Y = 6, W = 52, D = 7, m = Y * W, k = n * Y;
const t95 = n === 9 ? 2.306004135 : 1.979124;
const t90 = n === 9 ? 1.859548038 : 1.657135;
const z95 = 1.959963985;

function generator(seed) {
  let state = seed >>> 0, spare;
  function u() {
    state = (state + 0x6D2B79F5) >>> 0;
    let t = Math.imul(state ^ state >>> 15, 1 | state);
    t ^= t + Math.imul(t ^ t >>> 7, 61 | t);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  }
  function normal() {
    if (spare !== undefined) { const g = spare; spare = undefined; return g; }
    const r = Math.sqrt(-2 * Math.log(1 - u())), angle = 2 * Math.PI * u();
    spare = r * Math.sin(angle);
    return r * Math.cos(angle);
  }
  return { u, normal };
}

// Number of times each station-year appears in each draw.
function weights(kind) {
  const { u } = generator(20261126);
  const w = new Uint16Array(B * k);
  for (let b = 0; b < B; b++) {
    const off = b * k;
    if (kind === 'blocks') {
      for (let j = 0; j < k; j++) w[off + Math.floor(k * u())]++;
    } else {
      const selected = Array.from({length: n}, () => Math.floor(n * u()));
      for (const s of selected) {
        for (let y = 0; y < Y; y++) w[off + s * Y + (kind === 'hier' ? Math.floor(Y * u()) : y)]++;
      }
    }
    assert.equal(w.subarray(off, off + k).reduce((a, v) => a + v, 0), k);
  }
  return w;
}

const seeds = { data: 8142026 + n, resample: 20261126 };
const { normal } = generator(seeds.data);
const heat = Array.from({length: W}, (_, w) => 3.6 - 1.9 * Math.cos(2 * Math.PI * w / W));
const arC = 0.45 * Math.sqrt(1 - 0.6 ** 2), arX = 0.55 * Math.sqrt(1 - 0.7 ** 2);
const rmsePop = Math.sqrt(0.20 ** 2 + 0.20 ** 2 + 0.45 ** 2 + (0.30 ** 2 + 0.20 ** 2 + shared ** 2 + 0.55 ** 2) / 4);
const scaleA = 1 + .05 / rmsePop;

function data() {
  const a = new Float64Array(k), b = new Float64Array(k);
  const diff = new Float64Array(k), pm = new Float64Array(k);
  const ma = new Float64Array(n), mb = new Float64Array(n);
  let ssWithin = 0;
  const commonYear = Array.from({length: Y}, () => shared * normal());
  for (let s = 0; s < n; s++) {
    const site = 0.20 + 0.20 * normal(), advantage = 0.30 * normal();
    const climate = 1 + 0.12 * (2 * Number(normal() > 0) - 1);
    let c = 0.45 * normal(), x = 0.55 * normal(), ss = 0;
    for (let y = 0; y < Y; y++) {
      const j = s * Y + y, contrast = advantage + 0.20 * normal() + commonYear[y];
      for (let w = 0; w < W; w++) {
        let ea = 0, eb = 0;
        for (let d = 0; d < D; d++) {
          c = 0.6 * c + arC * normal();
          x = 0.7 * x + arX * normal();
          const aa = site + c + (contrast + x) / 2, bb = site + c - (contrast + x) / 2;
          ea += aa;
          eb += bb;
          a[j] += aa * aa;
          b[j] += bb * bb;
        }
        ea = Math.abs(ea);
        eb = Math.abs(eb);
        diff[j] += ea - eb;
        pm[j] += D * heat[w] * climate;
        ma[s] += ea;
        mb[s] += eb;
        ss += ea * ea + eb * eb;
      }
    }
    ssWithin += ss - (ma[s] ** 2 + mb[s] ** 2) / m;
    ma[s] /= m;
    mb[s] /= m;
  }
  return { a, b, diff, pm, ma, mb, ssWithin };
}

function quantile(sorted, p) {
  const j = (sorted.length - 1) * p, i = Math.floor(j);
  return sorted[i] + (j - i) * (sorted[Math.ceil(j)] - sorted[i]);
}

function boot(w, {a, b, diff, pm}) {
  const rd = new Float64Array(B), rw = new Float64Array(B), bound = new Float64Array(B);
  for (let j = 0; j < B; j++) {
    const off = j * k;
    let sa = 0, sb = 0, sd = 0, sp = 0;
    for (let i = 0; i < k; i++) {
      const v = w[off + i];
      sa += v * a[i]; sb += v * b[i]; sd += v * diff[i]; sp += v * pm[i];
    }
    const xa = Math.sqrt(sa / (k * W * D)), xb = Math.sqrt(sb / (k * W * D));
    rd[j] = xa - xb;
    bound[j] = scaleA * xa - xb;
    rw[j] = 100 * sd / sp;
  }
  rd.sort(); rw.sort(); bound.sort();
  for (const [label, v, h, margin] of [['RMSE', rd, bound, .05], ['semanal', rw, null, 5]]) {
    const l90 = quantile(v, .05), h90 = quantile(v, .95);
    const lim90 = h ? [quantile(h, .05), quantile(h, .95)] : [l90 + margin, h90 + margin];
    yieldResult(label, v, [l90, h90], lim90, margin);
  }
}

let method;
const results = {};
function record(label, lo, hi, ci90, lim90, margin) {
  const row = results[label] ??= { ok: 0, width: 0, n: 0, ok90: 0, equiv0: 0, false_equiv: 0 };
  row.ok += Number(lo <= 0 && hi >= 0);
  row.width += hi - lo;
  row.n++;
  if (ci90) row.ok90 += Number(ci90[0] <= 0 && ci90[1] >= 0);
  if (lim90) {
    row.equiv0 += Number(ci90[0] > -margin && ci90[1] < margin);
    row.false_equiv += Number(lim90[0] > -margin && lim90[1] < margin);
  }
}
function yieldResult(label, v, ci90, lim90, margin) {
  record(`${method} ${label}`, quantile(v, .025), quantile(v, .975), ci90, lim90, margin);
}
const sum = x => x.reduce((acc, v) => acc + v, 0);
const avg = x => sum(x) / x.length;
function jk(label, a, b, theta, base) {
  const totA = sum(a), totB = sum(b);
  const leave = a.map((v, i) => theta(totA - v, totB - b[i], n - 1));
  const mid = avg(leave);
  const se = Math.sqrt((n - 1) / n * sum(leave.map(v => (v - mid) ** 2)));
  const d = theta(totA, totB, n);
  if (base) {
    const ci90 = [d - t90 * se, d + t90 * se];
    record(label, d - t95 * se, d + t95 * se, ci90, ci90.map(x => x + base), base);
  } else record(label, d - t95 * se, d + t95 * se);
}

// Balanced REML using orthonormal sum/difference coordinates.
function mixed({ma, mb, ssWithin}) {
  const s = ma.map((a, i) => (a + mb[i]) / Math.SQRT2);
  const d = ma.map((a, i) => (a - mb[i]) / Math.SQRT2);
  const ds = avg(s), dd = avg(d);
  let vs = 0, vd = 0, cov = 0;
  for (let i = 0; i < n; i++) {
    vs += (s[i] - ds) ** 2;
    vd += (d[i] - dd) ** 2;
    cov += (s[i] - ds) * (d[i] - dd);
  }
  vs *= m / (n - 1); vd *= m / (n - 1); cov *= m / (n - 1);
  const df = 2 * n * (m - 1), est = Math.SQRT2 * dd;
  const residualOnly = (ssWithin + (n - 1) * vd) / (df + n - 1);
  const vI = vs >= residualOnly ? residualOnly : (ssWithin + (n - 1) * (vd + vs)) / (df + 2 * (n - 1));
  const span = Math.hypot(vs - vd, 2 * cov);
  const hi = (vs + vd + span) / 2, lo = (vs + vd - span) / 2;
  let sigma = ssWithin / df, projD = vd;
  if (lo < sigma) {
    sigma = (ssWithin + (n - 1) * lo) / (df + n - 1);
    if (hi < sigma) sigma = (ssWithin + (n - 1) * (lo + hi)) / (df + 2 * (n - 1));
    const shareHi = span ? 0.5 * (1 + (vd - vs) / span) : 0.5;
    projD = shareHi * Math.max(hi, sigma) + (1 - shareHi) * Math.max(lo, sigma);
  }
  for (const [label, v, q] of [['Mixto intercepto z', vI, z95], ['Mixto pendiente z', projD, z95],
    ['Mixto pendiente t', projD, t95], ['t media pareada estacion', vd, t95]]) {
    const h = q * Math.sqrt(2 * v / (n * m));
    record(label, est - h, est + h);
  }
  return Number(lo < ssWithin / df);
}

const designs = ['blocks', 'hier', 'station'].map(kind => [kind, weights(kind)]);
assert.equal(quantile(Float64Array.of(-2, 0, 2), .25), -1);
let singular = 0;
for (let r = 0; r < R; r++) {
  const input = data();
  for (const [label, w] of designs) { method = label; boot(w, input); }
  const by = x => Float64Array.from({length: n}, (_, s) => sum(x.subarray(s * Y, (s + 1) * Y)));
  jk('Jackknife RMSE', by(input.a), by(input.b), (a, b, n) => (Math.sqrt(a) - Math.sqrt(b)) / Math.sqrt(n * m * D));
  jk('Jackknife semanal', by(input.diff), by(input.pm), (d, p) => 100 * d / p, 5);
  singular += mixed(input);
}
for (const x of Object.values(results)) x.width /= x.n;
console.log(JSON.stringify({n, shared, R, B, seeds, singular, results}, null, 2));
```

</details>
