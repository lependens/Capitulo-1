# Encargo 1: revisión externa independiente del artículo

**Dónde:** chat nuevo de ChatGPT, sin memoria del proyecto. Mejor con el modelo de razonamiento más potente que tengas.

**Qué adjuntar:** el manuscrito y, si cabe, el informe técnico como material suplementario:
- https://github.com/lependens/Capitulo-2/blob/main/articulo/articulo/comunicacion_riegos.md (y sus figuras en `articulo/articulo/figuras/`)
- Suplementario (opcional): https://github.com/lependens/Capitulo-2/tree/main/articulo/informe_tecnico

**Resultado:** `resultados/01_revision_articulo.md`

---

Actúa como **revisor anónimo exigente** de una revista de agronomía y gestión del agua (por ejemplo, *Agricultural Water Management*, *Irrigation Science* o *Spanish Journal of Agricultural Research*) y también del comité científico de un congreso nacional de riegos. Te paso el manuscrito (y, aparte, un informe técnico como material suplementario). No conoces a los autores ni el proyecto. **No leas otros ficheros del repositorio** (ni revisiones anteriores ni documentos de decisiones): revisa solo lo que te paso.

Quiero un informe de revisión como los reales, en español:

1. **Resumen** del trabajo en 3–4 líneas, tal como lo has entendido.
2. **Recomendación por separado** para el congreso y para una revista: aceptar / revisión menor / revisión mayor / rechazar, con el motivo principal.
3. **Debilidades graves:** validez de la referencia (PM calculada, no lisímetro), número de estaciones, generalización fuera de la zona, fugas de información entre entrenamiento y test, comparaciones injustas, métricas, estadística (IC, unidad de inferencia, multiplicidad), licencias de los datos y reproducibilidad.
4. **Debilidades menores:** redacción, figuras, tablas y bibliografía.
5. **Novedad:** qué aporta frente a la literatura (corrección de reanálisis o previsión con ML, interpolación de ET0, productos tipo AgERA5 o ERA5-Land). Si crees que ya está hecho, dilo y **cita qué, con DOI**.
6. **Comprobación de cifras:** elige al menos 10 cifras del texto y comprueba que son coherentes entre resumen, tablas, figuras y conclusiones. Señala cualquier contradicción.
7. **Preguntas** que harías a los autores.
8. **Lo que pedirías para aceptarlo:** análisis, datos o cambios concretos, separando congreso y revista.

Sé directo y concreto: cita la sección o la línea. No suavices las críticas. Distingue lo que es un error de lo que es una preferencia tuya.
