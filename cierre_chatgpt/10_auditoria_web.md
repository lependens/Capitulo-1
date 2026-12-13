# Encargo 10: auditoría del código de la web

**Dónde:** Codex, con lectura de `lependens/Capitulo-2` (**solo lectura**). Resultado en `resultados/10_web.md`.

---

Revisa el código de la web https://lependens.github.io/Capitulo-2/ (`prototipo_web/` de `lependens/Capitulo-2`). No hagas commits ni PR.

1. **Errores** en el cálculo (`balance.js`, `semanal.py`, `marcador.py`): unidades, fechas lunes–domingo, pluja efectiva, eficiencia, bruto frente a neto, redondeos.
2. **Marcador honesto:** ¿alguna parte del marcador usa modelos o coeficientes que vieron la estación evaluada (por ejemplo, el AHC de la previsión con las 9 estaciones)? Lista concreta.
3. **Privacidad:** qué datos salen del navegador, a dónde (Open-Meteo, Brevo, otros) y si coincide con lo que dice `privacidad.html`.
4. **Accesibilidad** básica (WCAG 2.2 AA): contraste, etiquetas, teclado, móvil.
5. **Robustez:** qué pasa si falta un día de datos, si Open-Meteo no responde o si el JSON llega a medias.

Informe con hallazgos clasificados (error / mejora / estilo), fichero y línea, y una propuesta concreta para cada uno.
