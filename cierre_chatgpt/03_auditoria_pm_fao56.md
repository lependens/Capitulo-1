# Encargo 3: auditoría del cálculo de la PM FAO-56

**Dónde:** ChatGPT con acceso a GitHub (Codex o el conector de GitHub), o pegando los ficheros.

**Resultado:** `resultados/03_auditoria_pm.md`. Solo informe: **no cambies código** en este encargo (eso es el 4).

---

Audita el cálculo de la evapotranspiración de referencia Penman-Monteith FAO-56 diaria de dos repositorios públicos. Todo el proyecto usa esta PM como «verdad», así que un error aquí lo afecta todo.

**Código:**
- `lependens/Capitulo-1`: `scientific_pipeline/src/siar_science/penman_monteith.py`, `solar.py`, `atmosphere.py` (y lo que importen).
- `lependens/Capitulo-2` (**solo lectura**): `studies/06_andalucia_extremadura/referencia.py` y lo que importe de `src/openmeteo_et0/`.

**Qué comprobar, paso a paso, frente a FAO-56 (Allen et al., 1998), capítulos 3 y 4:**
1. Presión atmosférica por altitud, constante psicrométrica, pendiente de la curva de presión de vapor.
2. Presión de vapor de saturación (con Tmax y Tmin, no con la media) y presión real: qué fórmula se usa según los datos de humedad disponibles (HRmax/HRmin, HRmedia, punto de rocío).
3. Radiación extraterrestre (Ra): declinación, ángulo horario, día del año, latitud en radianes.
4. Radiación de onda corta neta (albedo 0,23), radiación de cielo despejado (Rso, con la altitud) y onda larga neta (cociente Rs/Rso limitado a 1,0).
5. Flujo de calor del suelo diario (G = 0).
6. Viento: conversión a 2 m si la altura no es 2 m (ecuación 47).
7. Unidades (MJ m⁻² d⁻¹, kPa, °C, m s⁻¹) y redondeos.
8. Tratamiento de nulos, valores fuera de rango y días incompletos.

**Prueba numérica:** reproduce con el código (o a mano, con las mismas funciones) los ejemplos resueltos de FAO-56 de ET0 diaria (en el capítulo 4; por ejemplo, el ejemplo de Bruselas del 6 de julio) y los ejemplos intermedios de Ra, Rso, Rnl y presión de vapor. Da la tabla: valor de FAO-56, valor del código y diferencia.

**Además:** ¿calculan lo mismo las dos implementaciones (Capitulo-1 y Capitulo-2) con los mismos datos de entrada? Si hay diferencias, cuantifícalas.

**Informe:** lista de hallazgos clasificados como error (cambia el resultado), discrepancia menor (< 0,01 mm/día) o estilo, cada uno con fichero, línea, ecuación de FAO-56 afectada y efecto estimado en mm/día. Si no encuentras errores, dilo claramente y explica qué comprobaste.
