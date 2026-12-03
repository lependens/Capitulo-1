# Relevo de Capítulo 1

Lee primero [el relevo del 03/12/2026](docs/RELEVO_CLAUDE_2026-12-03.md) y [la auditoría de integración](docs/AUDITORIA_INTEGRACION_2026-12-03.md). Son el índice del corte; las actas fechadas conservan historia, no estado en directo.

## Organización

- `datos_siar_baleares/`: observaciones históricas que alimentan evidencias científicas; preservar bytes y procedencia.
- `datos_siar_v3/`: publicaciones evolutivas. No reemplazan el dataset científico congelado.
- `data_quality/siar/`: Quality, decisiones e índices con hashes. No corregir un hash para hacer pasar un archivo alterado.
- `scientific_pipeline/`: fórmulas, calibraciones, ML, ANN y experimentos V1/V2. Referencia PM_FAO56_V1 calculada; no medición instrumental independiente.
- `forecast_collector/` y `aemet_forecast_collector/`: adquisición prospectiva RAW independiente. Operaciones en sus subdirectorios `ops/`; administración SIAR en `web_admin/`.
- `siar-sync/`: base histórica; `instantaneas/` contiene preservaciones parciales, no una distribución completa de V3.
- `tools/`: auditoría y descarga web experimental, independiente de V3.
- `web_app/`: API y exploradores científicos; no confundir con el panel Forecast.

## Trabajo y comprobaciones

Trabaja en una rama propia y sincroniza antes de publicar: el publicador automático mueve `main`. No uses push forzado sobre `main` ni reemplaces CSV nacionales desde una copia antigua. Conserva los cambios ajenos.

Consulta `.github/workflows/` para las pruebas. Instala cada paquete con sus extras de prueba y usa Python >=3.11. El pipeline necesita el extra `ml`; la web usa `web_app/requirements-test.txt`. Las operaciones systemd/POSIX requieren Linux. La interfaz científica se comprueba con `npm ci`, `npm run lint`, `npm test` y `npm run build` en `web_app/frontend/`.

`python tools/repository_audit.py /ruta/fuera/del/repo/informe.json` inventaría archivos versionados y comprueba sintaxis, JSON, forma de CSV y destinos locales Markdown; no certifica ciencia, anclas, URL externas ni servicios.

No ejecutes capturas, despliegues, importaciones a V3, backups remotos o cambios de programación como efecto de una prueba. Requieren el encargo correspondiente del propietario. No guardes secretos ni RAW nuevos en Git. Preserva nulos, ceros, negativos, metadatos de calidad e identidades científicas. V2 sigue NOT_PUBLISHED según la última evidencia documental, pendiente de decisión científica.
