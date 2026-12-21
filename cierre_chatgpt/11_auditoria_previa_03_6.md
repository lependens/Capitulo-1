# Encargo 11: auditoría del código del 03.6 antes de ejecutarlo

**Dónde:** Codex, con lectura de `lependens/Capitulo-2`. Resultado en `resultados/11_auditoria_03_6.md`. **Límite: 1 de enero de 2027**, porque el estudio se ejecuta el 2.

---

El estudio 03.6 de `lependens/Capitulo-2` decide si la ET0 de la semana pasada se puede dar el lunes con los datos que SIAR ya ha publicado. Sus criterios están congelados y el código está escrito, pero nadie ha mirado aún las latencias. Busca errores **ahora**, cuando todavía se pueden corregir sin conocer el resultado.

**Prohibido abrir, contar o resumir `data/raw/siar_latencia/`** (ni `capturas/` ni los ficheros de estado). Trabaja solo con datos sintéticos. Si lo abres por error, dilo en el informe.

1. Lee `config/thresholds_v3_6.json` (es la especificación), `studies/03_6_semana_operativa/README.md`, `studies/03_5_confirmacion_2026/O1_DISENO.md`, `studies/03_6_semana_operativa/run.py`, `tools/siar_latency_probe.py` (la parte `analyze`) y sus tests.
2. Compara el JSON con el código, regla a regla: tabla «qué dice / qué hace / ¿coincide?».
3. Prueba con O1 sintético, generado por ti, casos con respuesta conocida: todo publicado a tiempo (debe dar la media ideal); nada publicado (debe dar HGB-S0); una estación siempre tarde; una estación que deja de dar datos durante días; un corte de la sonda de casi 3 días; una revisión que cambia la ET0; y el cambio de hora.
4. Revisa en especial: hora local frente a UTC; el retraso contado hasta el lunes; el umbral del 90 %; el denominador cuando faltan consultas; si un registro que llega vacío cuenta como publicado; y si la estación evaluada se cuela en su propia IDW.

Informe: lista de errores por gravedad, con fichero, línea y caso que lo reproduce, y el cambio propuesto como texto. Primera línea: ¿se puede ejecutar tal cual el 2 de enero, sí o no?

No hagas commits ni PR en Capitulo-2 (**solo lectura**). Escribe en español, con fecha y modelo al principio. Separa lo comprobado de lo supuesto. Cada cifra, con su fichero y línea o el código que la da. Cita SiAR (MAPA) y Open-Meteo. Entrega el informe por PR en Capitulo-1, sin tocar nada más.
