# Encargo 4: tests de la PM y documentación de Capitulo-1

**Dónde:** ChatGPT con acceso de escritura a `lependens/Capitulo-1` (Codex). **Hazlo después del encargo 3.**

**Resultado:** un PR en Capitulo-1 y un resumen en `resultados/04_tests_docs.md`.

---

Trabaja en el repositorio `lependens/Capitulo-1`. Lee primero `CLAUDE.md` y sigue sus reglas: **rama propia, PR, nunca directo a `main`, sin push forzado**, sin capturas, despliegues ni importaciones a V3, y sin secretos. No toques `lependens/Capitulo-2`.

1. **Tests de la PM FAO-56** en `scientific_pipeline/tests/`: casos con los ejemplos resueltos de FAO-56 (ET0 diaria del capítulo 4 y los pasos intermedios: presión de vapor, Ra, Rso, Rnl), con tolerancias justificadas. Si el encargo 3 (`cierre_chatgpt/resultados/03_auditoria_pm.md`) encontró errores, **no los corrijas aquí**: añade el test marcado como fallo esperado y descríbelo en el PR; la corrección se decide aparte, porque cambiaría la referencia de todo el proyecto.
2. **README de `siar-sync/`**: qué hace, cómo se lanza a mano, qué descarga y dónde lo deja, cómo se comprueba que ha terminado y qué hacer si falla. Sin credenciales ni direcciones de la red local.
3. **Inventario corto** en `cierre_chatgpt/resultados/04_tests_docs.md`: qué carpetas de Capitulo-1 siguen en uso para Capitulo-2 (datos `datos_siar_v3`, `siar_science`, SIAR Sync) y cuáles son históricas.

Pasa los tests según `.github/workflows/` antes de abrir el PR. En el PR, explica qué has añadido y qué no has tocado.
