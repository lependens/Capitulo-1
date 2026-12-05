# SIAR Sync V3: rangos vacíos confirmados y cuota por minuto (4/12/2026)

Instantánea parcial de los cambios instalados en el servidor el 4 de diciembre de 2026, en `/home/josep/siar-sync-v3/siar-sync`. **No es una distribución instalable de V3**: aquí están el proveedor SIAR completo, la prueba nueva y el parche de `runtime.py` y `worker_v3.py` frente a la versión anterior.

## Por qué

Tras incorporar los datos de la recolección web, en V3 quedaban 137.436 fechas sin dato pendientes de comprobar por la API: 104.375 de Murcia, 12.317 de Andalucía y 20.744 del resto. Casi todas pertenecen a periodos largos en los que la estación no registró datos. V3 las revisaba de una en una, a un ritmo de unas 1.450 fechas al día, lo que suponía unos 95 días de trabajo.

## Qué se midió en la API (4/12/2026)

Límites que devuelve `Info/ACCESOS`: 5 peticiones por minuto, 7.200 peticiones al día, 100 registros por minuto y 10.000 registros al día.

| Llamada | Peticiones | Registros |
| --- | --- | --- |
| `Info/ACCESOS` (lectura de cuota) | 1 | 1 |
| Datos, rango de 30 días sin datos | 1 | 0 |
| Datos, rango de 30 días con datos | 1 | 30 |

Antes del cambio, V3 leía la cuota antes de cada consulta. Por eso hacía unas 2 consultas útiles por minuto y gastaba registros aunque la respuesta viniera vacía. Además, si un rango no devolvía nada, volvía a preguntar día a día: un hueco de 383 días en AL08 costó más de 383 peticiones.

**Validación.** Se consultaron por rangos 11 tramos de 10 a 60 días que V3 ya había confirmado como vacíos día a día. Abarcaban AL08, AL11, CA01, CA02, CA04, CA05, CA06 y CA07. Ninguno devolvió datos para un día confirmado como vacío, y los rangos que incluían días con datos devolvieron exactamente esas filas. En AL11 aparecieron 3 filas sin valores meteorológicos que ya figuraban como vacías en el CSV. Consultar por rango da la misma respuesta que hacerlo día a día.

## Cambios

1. **Rango vacío confirmado.** Si la API responde HTTP 200 con una lista `datos` explícitamente vacía y sin mensaje de error para todo el rango planificado (máximo 60 días), cada día del rango queda `CONFIRMED_NO_DATA`. La prueba es el cuerpo de esa respuesta, guardado con su SHA-256 en `evidence/`, y en `runtime_query_events` se registran `range_start` y `range_end` del rango. `classify_response` solo acepta esta confirmación con `range_confirmed=True` y 0 filas. Cualquier otra respuesta de rango sigue siendo `INCOMPLETE_RANGE`.
2. **Rangos con datos parciales.** Si el rango devuelve algunas filas, los días que faltan se siguen preguntando uno a uno, sin deducir nada del rango.
3. **Cuota por minuto.** `Info/ACCESOS` se lee una vez por minuto de reloj y las peticiones y registros gastados se cuentan en local. Siempre queda una petición libre por minuto; si SIAR no cuenta su propia lectura, se descuenta otra. Antes de consultar se reserva el peor caso de registros (días del rango) y después se ajusta a las filas recibidas. Así, cuando un rango trae datos, el límite de 100 registros por minuto frena las consultas siguientes; si viene vacío, no frena nada. La reserva diaria configurada (1.000 registros) sigue igual.
4. **Reintentos con espera creciente.** Tras un fallo (error de conexión o HTTP), la siguiente consulta de esa fecha espera 60 s × 2^intentos previos, con un máximo de 1 día. Antes eran 60 s fijos: el 4/12 hubo 221 errores de conexión concentrados en solo 28 fechas.

## Resultado en producción

Primeros minutos tras reanudar (22:16–22:22 UTC): 295 días confirmados sin datos con unas 15 peticiones. Por ejemplo, CA05 desde 2012-07-31 hasta 2013-05-04 quedó resuelto en 5 rangos. Con días sueltos, el ritmo es de 3 consultas útiles por minuto, frente a unas 2 antes.

Estimación para lo pendiente: unas 5.100 peticiones por rangos (Andalucía ~1.700, Murcia ~2.400, resto ~1.000), es decir, 1 o 2 días, más las consultas día a día donde haya datos parciales.

## Comprobaciones

- Batería V3: 141 pruebas correctas (133 anteriores y 8 nuevas en `tests_v3/test_range_confirmation_v3.py`): confirmación por rango, rango con mensaje de error, rango parcial, ritmo por minuto, ajuste de registros y espera creciente.
- Copia previa del código y del registro `state.sqlite` (integridad `ok`) en `/home/josep/siar-v3-rangos-backup-20261204T221106Z/`.

## Archivos

| Archivo | Contenido |
| --- | --- |
| `siar_sync_v3/live_provider_v3.py` | Proveedor SIAR completo tal como quedó instalado |
| `tests_v3/test_range_confirmation_v3.py` | Pruebas nuevas |
| `rangos_20261204.patch` | Diferencias de `runtime.py`, `worker_v3.py` y `live_provider_v3.py` frente a la versión anterior |

Los CSV de `datos_siar_v3/` no cambian de formato. Las fechas confirmadas sin datos se registran solo en el registro de V3 y no se escriben filas vacías por ellas. Las filas con fecha y sin variables que aparecen en algunos CSV (por ejemplo, CA01, CA02 y otras estaciones el 2008-04-14) son otro caso: SIAR devolvió un registro con todos los valores nulos y V3 lo guarda como `RECOVERED`.
