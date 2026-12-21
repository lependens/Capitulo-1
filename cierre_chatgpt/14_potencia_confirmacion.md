# Encargo 14: ¿qué puede demostrar la próxima confirmación? (simulación)

**Dónde:** Codex, con lectura de `lependens/Capitulo-2`. Resultado en `resultados/14_potencia.md`.

---

El estudio 03.5.1 de `lependens/Capitulo-2` repetirá la confirmación con dos ventanas nuevas: noviembre de 2026 a abril de 2027 (V1) y mayo a octubre de 2027 (V2). Los criterios están congelados en `config/thresholds_v3_5_1.json` y **no se cambian**. Quiero saber de antemano qué se puede esperar, para no malinterpretar un «no se cumple».

**No uses datos posteriores al 31 de octubre de 2026.** Usa las predicciones de 2020–2025 (`studies/03_2_loso_openmeteo_ml/results/predictions_test.csv.gz`) y de 2026 (`studies/03_5_confirmacion_2026/results/predictions_2026.csv.gz`).

1. **Ensayo histórico:** aplica las reglas de C1, C2, H1, H2 y S1 a cada ventana noviembre–abril y mayo–octubre completa que haya en 2020–2025. ¿En cuántas se cumplen?
2. **Simulación:** con la variabilidad entre estaciones, años y meses de esos datos, ¿qué probabilidad hay de que se cumpla cada una en V1 y en V2 si la ventaja real es la observada, la mitad o cero? Al menos 2.000 repeticiones por caso, con el error de Monte Carlo.
3. Repite con *jackknife* de estación como criterio, como información.
4. **¿Cuántas estaciones harían falta** para tener un 80 % de probabilidad de detectar 0,05 mm/día con la estación como unidad?
5. Regla S1 (deriva del sesgo): ¿con qué frecuencia declararía deriva por simple variación entre años?

Explica cada resultado con palabras sencillas para alguien que no es estadístico. Primera línea: probabilidad de que C1 y C2 se cumplan en V1. Declara todos los supuestos.

No hagas commits ni PR en Capitulo-2 (**solo lectura**). Escribe en español, con fecha y modelo al principio. Separa lo comprobado de lo supuesto. Cada cifra, con su fichero y línea o el código que la da. Cita SiAR (MAPA) y Open-Meteo. Entrega el informe por PR en Capitulo-1, sin tocar nada más.
