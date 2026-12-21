# Encargo 13: réplica independiente del artículo de Baleares

**Dónde:** Codex, con lectura de `lependens/Capitulo-2`. Resultado en `resultados/13_replica_baleares.md` y el código en `resultados/13_replica_baleares/`.

---

La comunicación `articulo/articulo/comunicacion_riegos.md` de `lependens/Capitulo-2` va a un congreso. Quiero sus cifras principales comprobadas con **código tuyo**: no importes funciones del repositorio.

**Parte A, desde las predicciones guardadas** (`studies/03_2_loso_openmeteo_ml/results/predictions_test.csv.gz`, `studies/03_5_confirmacion_2026/results/predictions_2026.csv.gz`, `data/reference/`):

1. RMSE diario, sesgo y MAE semanal en % de HGB-S0, la IDW, la media de los dos y Open-Meteo sin corregir, en 2020–2025 y en 2026. Reconstruye la IDW desde la PM y las coordenadas.
2. H1 y H2 (2020–2025) y C1 y C2 (2026), con IC 95 % por bloques y con *jackknife* de estación (t, 8 g. l.).
3. Las mezclas de los estudios 08.3 y 08.4: IDW con coeficiente mensual y con Open-Meteo sin corregir.

**Parte B, desde cero (es la que nadie ha hecho):**

4. Reentrena HGB-S0 dejando fuera cada una de las 9 estaciones, solo con 2004–2019, siguiendo `config/thresholds_v3.json` y el README del 03.2. Predice 2020–2025 y enero–octubre de 2026. Repite con 20 semillas y da la dispersión.
5. ¿Se mantienen C1 y C2 en todas las semillas? ¿Cuánto cambia el RMSE entre semillas frente al tamaño de C1 y C2?

**No uses datos posteriores al 31 de octubre de 2026:** están reservados para otra confirmación.

Informe: tabla «publicado / replicado / diferencia», toda discrepancia mayor de 0,002 mm/día o 0,1 puntos explicada, y una primera línea: ¿se sostienen las cifras?

No hagas commits ni PR en Capitulo-2 (**solo lectura**). Escribe en español, con fecha y modelo al principio. Separa lo comprobado de lo supuesto. Cada cifra, con su fichero y línea o el código que la da. Cita SiAR (MAPA) y Open-Meteo. Entrega el informe por PR en Capitulo-1, sin tocar nada más.
