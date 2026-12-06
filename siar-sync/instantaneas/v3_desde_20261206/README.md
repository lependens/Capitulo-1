# SIAR Sync V3: fecha inicial por trabajo, HTTP 400 y selección por comunidad (6/12/2026)

Instantánea parcial de los cambios instalados en el servidor el 6 de diciembre de 2026. **No es una distribución instalable de V3**. `patch_desde.py` es el script que aplicó los cambios: cada fragmento debe coincidir exactamente una vez, o el script se detiene. Las pruebas nuevas están en `tests_v3/test_start_floor_v3.py`.

## Problema detectado

Siete estaciones de Extremadura (BA202, BA203, BA204, BA205, BA206, BA208 y BA209) tenían 4.828 fechas de 2000 a 2025 sin consultar, aunque sus trabajos habían terminado. Según el catálogo SIAR, se instalaron entre 1996 y 1998. V3 empezaba a consultar desde esa fecha de instalación, y la API respondía **HTTP 400** a fechas tan antiguas (el dato más antiguo que ha devuelto es del 24/05/1999). Ante un error, el worker abandonaba la estación, así que nunca llegaba a 2000. Cada una acumulaba 8 o 9 intentos fallidos sobre su primer día.

## Cambios

1. **Fecha inicial por trabajo.** `v3_jobs` tiene una columna nueva, `start_date`, que se añade automáticamente al abrir la cola. Si vale `NULL`, el trabajo empieza en la fecha de instalación, como antes. Con una fecha, el planificador ignora los días anteriores: no los consulta ni los cuenta como pendientes para dar el trabajo por terminado. Si la estación se dio de baja antes de esa fecha, el trabajo termina sin consultar nada.
   - Línea de órdenes: `python3 -m siar_sync_v3.queue_v3 --desde 2000-01-01 --hasta 2025-12-31 CODIGOS…`
   - Web: selector «Consultar desde» con dos opciones, «la fecha indicada» (por defecto, 01/01/2000) o «la instalación de cada estación».
   - Un trabajo activo solo se considera duplicado si coinciden la estación, la fecha final y la fecha inicial.
2. **HTTP 400 ya no bloquea la estación.** Si SIAR rechaza con 400 un rango planificado, todos sus días quedan pendientes de reintento, con la espera creciente del 4/12 (hasta un máximo de 1 día), y el worker pasa al rango siguiente. Antes abandonaba la estación entera.
3. **Seleccionar toda la comunidad.** En la web, la casilla «Todas» de la cabecera marca o desmarca todas las estaciones de la comunidad elegida. En la tabla de trabajos se ve el periodo de cada uno, por ejemplo «01/01/2000 → 31/12/2025».

## Comprobaciones

- Batería V3: 146 pruebas correctas (141 anteriores y 5 nuevas): días anteriores a la fecha inicial, fecha inicial posterior a la baja, rango con 400 seguido de un rango válido, trabajo con fecha inicial que ignora pendientes anteriores, y fecha inicial posterior a la final.
- Copia previa del código y del registro (integridad `ok`) en `/home/josep/siar-v3-desde-backup-20261206T064410Z/`.
- En producción, con la cola de Extremadura y Murcia desde el 01/01/2000, BA202 confirmó 540 días (de 2000-01-01 a 2001-06-23) en su primer minuto.

Recomendación de uso: consultar desde el 01/01/2000, que es el inicio del proyecto. Con «desde instalación», las estaciones anteriores a 1999 dejan días pendientes que SIAR rechaza, y sus trabajos se quedan reintentándolos una vez al día.
