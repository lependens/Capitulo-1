# Encargo 15: inventario de la Comunitat Valenciana, sin calcular la ET0

**Dónde:** Codex, con lectura de `lependens/Capitulo-1` y `lependens/Capitulo-2`. Resultado en `resultados/15_inventario_valencia.md` y `resultados/15_inventario_valencia.csv`.

---

La Comunitat Valenciana podría ser la siguiente región del proyecto. Los datos SiAR ya están en `datos_siar_v3/` de Capitulo-1 (ficheros `V*`, `A*` y `CS*`; no confundas `A*` con `AB*` ni `AL*`). Quiero saber si son suficientes **sin gastar la prueba ciega**.

**Por eso está prohibido:** calcular la PM FAO-56 o cualquier ET0, leer, resumir o dibujar la columna `EtPMon`, y comparar con Open-Meteo o con cualquier modelo. Los criterios del estudio se congelarán antes de todo eso.

1. Por estación: coordenadas y altitud (con su fuente), primer y último día, y porcentaje de días con las entradas de la PM completas en 2004–2019, 2020–2025 y 2026.
2. Valores imposibles o sospechosos con reglas simples: mínima mayor que máxima, humedad fuera de 0–100, radiación por encima de la extraterrestre, valores repetidos muchos días y fechas duplicadas. Solo cuéntalos; no corrijas nada.
3. Aplica la regla de elegibilidad del 07 (`config/thresholds_v7.json` de Capitulo-2 y su README) en lo que no exija la PM. ¿Cuántas estaciones quedan? Avisa de las que estén bajo cubierta.
4. Distancia de cada estación a la más cercana y reparto por altitud (0–200, 200–500, 500–800 y más de 800 m).
5. Qué ficheros están vacíos o cortados y habría que volver a descargar.
6. Peso de la consulta a Open-Meteo: estaciones × años × variables, siguiendo cómo lo cuenta el repositorio.

No analices la deriva ni la calidad de los sensores: queda fuera de este encargo. Primera línea: ¿hay red suficiente para un estudio como el 07, sí o no, y con cuántas estaciones?

No hagas commits ni PR en Capitulo-2 (**solo lectura**). Escribe en español, con fecha y modelo al principio. Separa lo comprobado de lo supuesto. Cada cifra, con su fichero y línea o el código que la da. Cita SiAR (MAPA) y Open-Meteo. Entrega el informe por PR en Capitulo-1, sin tocar nada más.
