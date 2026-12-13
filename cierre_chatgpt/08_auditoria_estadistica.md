# Encargo 8: auditoría de la estadística de Capitulo-2

**Dónde:** Codex, con lectura de `lependens/Capitulo-2` (**solo lectura**). Resultado en `resultados/08_estadistica.md`.

---

Audita los métodos estadísticos que usa `lependens/Capitulo-2` para decidir sus hipótesis. Lee el código, pero no hagas commits ni PR allí.

Funciones a revisar (búscalas en `studies/06_andalucia_extremadura/run.py` y en los estudios 06.1, 06.2 y 03.2): bootstrap de bloques estación-año, `weekly_mae_delta_ci`, el bootstrap jerárquico `hier_boot`, el jackknife de estaciones, el TOST de equivalencia y el modelo mixto.

1. ¿Están bien implementadas según su definición? Señala fichero y línea de cualquier error.
2. **Simulación de cobertura:** con datos sintéticos que imiten la estructura real (unas 126 estaciones, 6 años, sesgo persistente por estación y autocorrelación diaria), comprueba qué cobertura real tiene cada IC95 cuando la diferencia verdadera entre métodos es 0. ¿Cuál es demasiado optimista? Prueba con 9 estaciones (como Baleares) y con 126.
3. ¿El modelo mixto con solo intercepto aleatorio por estación es adecuado para comparar métodos? Compáralo con uno que tenga también pendiente aleatoria del método.
4. Recomendación: qué método debería ser el principal en estudios futuros, con 9 y con 126 estaciones.

Explica los resultados en palabras sencillas: el destinatario no es estadístico.
