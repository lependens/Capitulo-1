# Encargos de cierre para ChatGPT (12-12-2026 a 03-01-2027)

Encargos para aprovechar la suscripción de ChatGPT hasta el 3 de enero. Los preparó el chat director del proyecto ET0 (Claude). Su valor principal: **es otro modelo**, así que da una segunda opinión independiente de la de Claude.

## Cómo se usa

1. Abre un chat nuevo de ChatGPT por encargo y pega el prompt del fichero.
2. Guarda la respuesta como `resultados/NN_<tema>.md` (por ejemplo, `resultados/01_revision_articulo.md`), con la fecha y el modelo usado al principio.
3. En enero, el chat director de Capitulo-2 revisa todos los resultados y decide qué se aprovecha y dónde.

## Encargos

| # | Fichero | Qué | Repo | Puede cambiar código |
|---|---|---|---|---|
| 1 | [`01_revision_externa_articulo.md`](01_revision_externa_articulo.md) | Revisión independiente de la comunicación (borrador 0.7) | Capitulo-2 (solo lectura) | No |
| 2 | [`02_bibliografia_revista.md`](02_bibliografia_revista.md) | Búsqueda bibliográfica y novedad, para el artículo de revista | — | No |
| 3 | [`03_auditoria_pm_fao56.md`](03_auditoria_pm_fao56.md) | Auditoría del cálculo de la PM FAO-56 con los ejemplos resueltos | Capitulo-1 y Capitulo-2 (lectura) | No (solo informe) |
| 4 | [`04_tests_y_docs_capitulo1.md`](04_tests_y_docs_capitulo1.md) | Tests de la PM y documentación de SIAR Sync | Capitulo-1 | **Sí, en una rama y con PR** |
| 5 | [`05_mercado_y_licencias.md`](05_mercado_y_licencias.md) | Servicios de ET0 y riego en España, precios y licencias | — | No |
| 6 | [`06_catalan_web.md`](06_catalan_web.md) | Revisión del catalán de la web | Capitulo-2 (solo lectura) | No |

Orden recomendado: 3 → 1 → 2 → 4 → 5 → 6. El 4 depende del 3.

### Segunda tanda (13-12-2026)

| # | Fichero | Qué | Repo | Puede cambiar código |
|---|---|---|---|---|
| 7 | [`07_replica_independiente_06_1.md`](07_replica_independiente_06_1.md) | Réplica con código propio de las cifras del 06.1 | Capitulo-2 (solo lectura) | No |
| 8 | [`08_auditoria_estadistica.md`](08_auditoria_estadistica.md) | Auditoría de bootstrap, TOST y modelo mixto, con simulación de cobertura | Capitulo-2 (solo lectura) | No |
| 9 | [`09_viento_calma_y_elegibilidad.md`](09_viento_calma_y_elegibilidad.md) | Cuantificar E1 (viento en calma) y E3–E4 en Andalucía y Extremadura | Capitulo-1 (datos), Capitulo-2 (lectura) | No |
| 10 | [`10_auditoria_web.md`](10_auditoria_web.md) | Errores, marcador, privacidad y accesibilidad de la web | Capitulo-2 (solo lectura) | No |

Orden recomendado: 9 → 7 → 8 → 10.

### Tercera tanda (21-12-2026)

Las dos primeras tandas están hechas. Esta aprovecha los días que quedan hasta el 3 de enero.

| # | Fichero | Qué | Repo | Puede cambiar código |
|---|---|---|---|---|
| 11 | [`11_auditoria_previa_03_6.md`](11_auditoria_previa_03_6.md) | Auditoría del código del 03.6 **antes del 1 de enero** | Capitulo-2 (solo lectura) | No |
| 12 | [`12_auditoria_prevision_04.md`](12_auditoria_prevision_04.md) | Auditoría de la previsión en curso (04, fase B) | Capitulo-2 (solo lectura) | No |
| 13 | [`13_replica_articulo_baleares.md`](13_replica_articulo_baleares.md) | Réplica del artículo de Baleares, con reentrenamiento y 20 semillas | Capitulo-2 (solo lectura) | No |
| 14 | [`14_potencia_confirmacion.md`](14_potencia_confirmacion.md) | Simulación: qué puede demostrar la confirmación de 2027 | Capitulo-2 (solo lectura) | No |
| 15 | [`15_inventario_valencia.md`](15_inventario_valencia.md) | Inventario de la Comunitat Valenciana, sin calcular la ET0 | Capitulo-1 y Capitulo-2 (lectura) | No |
| 16 | [`16_revision_previa_revista.md`](16_revision_previa_revista.md) | Objeciones al artículo de revista antes de escribirlo | Capitulo-2 (solo lectura) | No |

Orden recomendado: 11 → 13 → 12 → 14 → 16 → 15. Los informes se entregan por PR en Capitulo-1.

## Reglas (para todos)

- **Capitulo-2: solo lectura.** Hay varios chats de Claude trabajando allí y criterios congelados que no se pueden tocar. Nada de commits ni PR en Capitulo-2.
- **Capitulo-1:** cambios solo en una rama propia y con PR; nunca directo a `main` ni con push forzado. Respeta `CLAUDE.md`.
- **No pegues** ningún material del tutor (plan de tesis, artículos sin publicar) ni ninguna clave o secreto.
- Toda cifra o referencia, con su fuente: DOI, enlace o fichero y línea. Si algo no se puede verificar, que lo diga.
- Cita SiAR (MAPA) y Open-Meteo cuando se usen sus datos.
