# Recolección histórica de Extremadura desde la web SIAR

> **Nota histórica:** este documento refleja el estado previo a la incorporación de Extremadura a V3 y al nuevo panel. Para el funcionamiento posterior, véase [Recolector web por comunidades y revisión previa a V3](recolector-web-comunidades-validacion-20261201.md). Los datos de Extremadura y sus pendientes se incorporaron después de esta fotografía; no interpretes las frases en presente de este documento como el estado actual.

Fecha de comprobación: 1 de diciembre de 2026, hora del servidor. Documento operativo y de procedencia; no es una validación científica ni una importación a SIAR Sync V3.

## Objetivo y alcance

Se ha ejecutado un recolector experimental independiente de SIAR Sync para obtener observaciones diarias de Extremadura desde la interfaz web oficial de SIAR, sin usar la API de SIAR. El periodo solicitado abarca del 01/01/2000 al 26/11/2026 y el catálogo empleado comprende 56 estaciones, activas e inactivas. Los resultados son datos candidatos: no sustituyen los datos científicos congelados ni se han incorporado al CSV o al ledger de SIAR Sync V3.

El programa utiliza Playwright y Chromium sin ventana en el servidor. Consulta hasta 366 días por estación, recorre la paginación de la tabla y guarda el resultado antes de producir el CSV derivado. Si falla un intervalo anual puede dividirlo en intervalos de hasta 31 días; hay una pausa de 15 segundos entre consultas. Las consultas anuales y la lectura agrupada de la tabla reducen el número de consultas y el coste respecto a la estrategia mensual anterior. No se debe interpretar el número de filas de la tabla como el número de observaciones útiles.

## Ubicación de componentes y resultados

Rutas observadas en el servidor `iaserver`; no son rutas del repositorio ni garantía de copias externas:

| Recurso | Ruta |
| --- | --- |
| Datos candidatos y registro SQLite | `/home/josep/siar-web-extremadura-anual-20261130/` |
| SQLite de progreso y resultados | `/home/josep/siar-web-extremadura-anual-20261130/progreso.sqlite` |
| Registro de ejecución | `/home/josep/siar-web-extremadura-anual-20261130/ejecucion-anual.log` |
| CSV candidatos por estación | `/home/josep/siar-web-extremadura-anual-20261130/<ESTACION>_datos_web_v3.csv` |
| Código experimental con corrección BA206 | `/home/josep/siar-web-opt-ba206-20261201/` |
| Código anterior y pruebas | `/home/josep/siar-web-opt-2400-20261130/` |
| Recolección anterior preservada | `/home/josep/siar-web-extremadura-20261127/` |
| Copias de seguridad locales | `/home/josep/siar-web-extremadura-backups/` |
| Panel local de lectura | `/home/josep/siar-web-dashboard/`, puerto 8095 |
| Inventario histórico de fechas | `/home/josep/siar-sync-v3/legacy/data/siar-derived/metadata/estaciones_listado.xlsx` |

En el directorio de código experimental, `extremadura_anual.py` planifica y ejecuta la cola; `siar_web_descarga.py` consulta y pagina la tabla; `extremadura_noche.py` normaliza y exporta los CSV; `limites_estaciones.py` aplica límites a partir del inventario local. El panel lee la base de progreso y no gestiona el recolector. Los scripts, sus dependencias y los datos residen en el servidor: este documento no implica que estén versionados o desplegados desde este repositorio.

## Resultado observado

Al cierre registrado el 01/12/2026 13:50 UTC, la cola no tenía tareas `PENDING` ni `FAILED`: 1.565 tareas estaban `DONE`. Se observaron 56 CSV con 337.385 filas y 2.825 bloques en SQLite. El control `PRAGMA quick_check` devolvió `ok`.

Quedaban cinco tareas padre marcadas `SPLIT`; se comprobó que todos sus subbloques tenían estado `DONE` (BA09: 12, CC04: 6, CC10: 12, CC11: 12 y CC107: 12). Se conservaron también tareas fuera de fecha de baja, recortadas o sustituidas como historial. `DONE` significa que terminó el procesamiento del bloque, no que todos sus días tengan observaciones meteorológicas válidas.

Las 56 salidas compartían el esquema previsto de 23 columnas en las comprobaciones realizadas durante la ejecución; una comprobación anterior examinó 55 archivos y 28.671 filas en ese momento, sin detectar errores de cabecera, identificación de estación o fecha duplicada. Para la incorporación deberá repetirse la validación completa sobre una instantánea final y verificarse su integridad.

BA206 devolvía una columna adicional de temperatura del suelo a 10 cm; el normalizador previo rechazaba esa cabecera. La versión experimental reconoce esa columna, la conserva en el JSON del bloque y actualmente la coloca en `TempSuelo1` del CSV candidato. Tras el reintento, BA206 tenía 53 bloques procesados, 9.824 filas útiles en el CSV y tres fechas anotadas como ausentes o vacías en los bloques; 4.980 filas tenían valor en `TempSuelo1`. Se verificó una consulta anual de 2024 y un ejemplo con fecha, temperatura del suelo, ET₀ y precipitación efectiva.

## Criterio para la futura integración en V3

La integración **no está implementada ni autorizada por este documento**. Aplicar una migración controlada y reproducible, con copia de seguridad e informe:

1. Congelar una instantánea de SQLite, CSV y código; registrar hashes, origen, fecha de consulta, estaciones y periodos. Mantener el original sin cambios y sin subir datos masivos ni credenciales al repositorio.
2. Revisar identidad de estaciones, columnas canónicas, formato, unidades, fechas duplicadas y solapamientos. Comparar por estación y fecha con las observaciones existentes. Insertar solo según un procedimiento validado; si hay diferencias, conservar ambas evidencias y marcar el conflicto para revisión, sin sobrescribir silenciosamente.
3. Una fila con fecha pero todas las variables meteorológicas vacías no se debe contar como observación útil. El recolector conserva la respuesta de tabla en `blocks.data` y agrupa en `blocks.missing` tanto fechas ausentes como filas sin valores; esa lista por sí sola no distingue ambos casos. Conservar y examinar la evidencia para separar ausencia de fila, fila vacía, fallo y datos parciales.
4. Mantener los días vacíos, fechas ausentes, errores, ambigüedades y discrepancias como **pendientes de revisión por V3**, con su procedencia y evidencia. No rellenar con ceros ni crear observaciones ficticias. La asignación efectiva de estados deberá usar los mecanismos y validaciones de V3; no se ha importado esa cola al ledger.
5. En el runtime local examinado, `CONFIRMED_NO_DATA` se asigna a un resultado `ZERO_ROWS` bajo sus propias reglas; el worker exige una respuesta vacía explícita con evidencia. Una fila vacía de la web o un fallo de paginación **no equivalen automáticamente** a esa confirmación. V3 deberá realizar o validar la comprobación correspondiente y decidir el estado; `PENDING_RETRY` se utilizará solo mediante el flujo admitido y con evidencia apropiada.
6. Por decisión del propietario, en la exportación futura **no incorporar el valor de la columna adicional de temperatura de suelo de BA206**. Conservarlo en el origen experimental y dejar constancia de la exclusión. Si el destino requiere las 23 columnas canónicas, conservar el campo `TempSuelo1` en la cabecera y dejarlo vacío en la salida preparada; no eliminar la columna canónica ni sobrescribir un valor existente de V3. Comparar los restantes valores antes de cualquier fusión.

Los CSV candidatos no incluyen filas donde todas las variables meteorológicas están vacías. Los bloques y su lista `missing` permiten conservar la información necesaria para preparar una relación de pendientes, pero aún no se ha generado ni validado un puente al ledger V3.

## Estaciones inactivas y límites

Se emplearon fechas `Fecha_Baja` del inventario histórico del proyecto para 15 estaciones del catálogo marcadas inactivas. Antes de aplicarlas se comprobó que los CSV existentes no mostraban observaciones posteriores. Se omitieron 192 tareas posteriores y se recortaron 15 tareas al límite. Los estados de la cola conservan esa decisión; no se borraron observaciones ya recogidas.

Estas fechas son datos del inventario local, **no una verificación actual en SIAR**. Su fuente tenía SHA-256 `4e3fe6f8d0fbbdac2579fd4fc3441ac925765b854827ede1d44856a92b319baa` en la revisión. CC13 figura como inactiva en el catálogo, pero no tenía fecha de baja en el inventario; se mantuvo sin límite y se habían observado datos de 2026. Cualquier cambio de fecha, posible reactivación o dato contradictorio debe revisarse antes de excluir consultas.

## Correcciones, evidencia y limitaciones

- La web devolvió horas `24:00`. El conversor corregido las conserva como `2400`, representación observada en CSV existentes de V3; `24:01` y otras horas inválidas se rechazan.
- Un cierre del navegador provocó interrupciones y divisiones innecesarias. Se reencolaron 92 intervalos anuales afectados por el cierre o por el formato de hora, manteniendo sus subbloques como sustituidos. El proceso corregido deja de dividir cuando detecta el cierre del navegador.
- El progreso y los datos se guardan en SQLite; `blocks.data` contiene cabeceras y filas extraídas, con hash del contenido serializado, y `blocks.missing` registra fechas pendientes. Esto **no equivale a conservar la respuesta HTTP original completa**.
- La ejecución usa un proceso en segundo plano con bloqueo para evitar dos instancias sobre la misma cola. En la comprobación no se había configurado arranque automático tras reinicio ni supervisión persistente.
- El panel muestra progreso de tareas, no porcentaje de días con observaciones válidas. Las consultas divididas pueden cambiar el denominador.
- La copia SQLite anterior a la replanificación de BA206 está en `/home/josep/siar-web-extremadura-backups/antes-ba206-20261201T132956Z/progreso.sqlite`, con SHA-256 `915f3637dbc6a29cffe40d5431f0cc9a85e45028c7a02f30f94d0d56192e6c13`. Una copia anterior a los límites está en `/home/josep/siar-web-extremadura-backups/antes-limites-20261130T191002Z/`. Son copias locales; su existencia no demuestra preservación remota.
- Las pruebas locales existentes más la cobertura añadida para la columna extra pasaron (10 ejecuciones de prueba, incluidas pruebas heredadas). El mapeo de variables, la calidad de todos los registros y la fusión con V3 siguen pendientes de validación.
