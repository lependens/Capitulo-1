# Encargo 12: auditoría de la previsión en curso (estudio 04, fase B)

**Dónde:** Codex, con lectura de `lependens/Capitulo-2`. Resultado en `resultados/12_auditoria_04b.md`.

---

La fase B del estudio 04 de `lependens/Capitulo-2` está en prueba desde el 9 de diciembre de 2026 y da su veredicto el 30 de noviembre de 2027. Un error de fechas o de unidades descubierto entonces costaría un año. Búscalo ahora.

**No calcules errores de la previsión sobre fechas posteriores al 8 de diciembre de 2026.** Para probar, usa fechas anteriores o datos sintéticos.

1. Lee `config/thresholds_v4.json`, `thresholds_v4_1.json` y `thresholds_v4_2.json`, `studies/04_prevision_et0/README.md`, `CAPTURAS.md`, `faseB/entrenar.py`, `faseB/seguimiento.py`, el código de `src/openmeteo_et0/` que usan y sus tests.
2. **Alineación:** qué día civil es cada horizonte (L0 a L7) al entrenar y al servir. Elige 10 capturas de `data/raw/forecast` y sigue la cadena a mano, de la emisión al día previsto.
3. **Entrenamiento frente a servicio:** ¿las variables tienen el mismo nombre, unidad, agregación diaria, zona horaria y altitud en *previous runs* y en las capturas diarias?
4. **Fuga:** ¿puede entrar en la previsión algo que no se conocía al emitirla (PM del día, coeficientes ajustados con el periodo de prueba, la estación evaluada)?
5. **Modelos guardados:** comprueba los SHA256 de `faseB/modelos/manifest.json`, carga cada modelo y verifica que el orden de las columnas coincide con el del servicio.
6. **Veredicto futuro:** ¿están escritas todas las reglas que harán falta en noviembre de 2027 (emisiones perdidas, estación sin datos durante semanas, cambio de ciclo del modelo meteorológico)? Lista los huecos sin proponer cambios de criterio.

Informe: errores por gravedad con el caso que los reproduce. Primera línea: ¿hay algo que invalide lo ya capturado?

No hagas commits ni PR en Capitulo-2 (**solo lectura**). Escribe en español, con fecha y modelo al principio. Separa lo comprobado de lo supuesto. Cada cifra, con su fichero y línea o el código que la da. Cita SiAR (MAPA) y Open-Meteo. Entrega el informe por PR en Capitulo-1, sin tocar nada más.
