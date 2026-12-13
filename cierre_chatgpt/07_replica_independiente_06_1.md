# Encargo 7: réplica independiente del estudio 06.1

**Dónde:** Codex, con lectura de `lependens/Capitulo-2` (**solo lectura**). Resultado en `resultados/07_replica_06_1.md`.

---

Quiero comprobar, con **código tuyo e independiente**, las cifras principales del estudio 06.1 de `lependens/Capitulo-2` (`studies/06_1_limpieza_hgb/README.md`). No reutilices sus funciones de métricas ni de bootstrap: escríbelas tú desde la definición. No hagas commits ni PR en Capitulo-2.

1. Lee el README del 06.1 y el del 06, y localiza los datos publicados (releases `datos-06`, `results/celdas_061.zip`, predicciones LOSO). Comprueba los SHA256 de los manifiestos.
2. Reproduce, para TEST 2020–2025 y las 126 estaciones (sin J01), el **MAE de la suma semanal en %** (semanas completas lunes–domingo) de M\*, OM × AHC, IDW, la media 0,5·M\* + 0,5·IDW y la media del 06. Cifras publicadas: 8,8 %, 9,8 %, 9,1 %, 8,6 % y 8,9 %.
3. Reproduce las diferencias de H61.1–H61.3 con un IC95 por bootstrap de bloques estación-año (2.000 réplicas) programado por ti.
4. Comprueba que en ninguna predicción de TEST la estación evaluada estuvo en el entrenamiento (fuga de información) y que la selección de M\* solo usó 2004–2019.

Informe: tabla «publicado / replicado / diferencia», cualquier discrepancia mayor de 0,1 puntos explicada, y una conclusión de una línea: ¿se sostienen las cifras?
