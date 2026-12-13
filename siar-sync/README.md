# SIAR Sync

SIAR Sync consulta las **observaciones meteorológicas diarias** de las estaciones de SiAR (MAPA), rellena fechas pendientes y conserva un CSV por estación. Las filas tienen 23 columnas, con fecha, código de estación, temperaturas, humedad, viento, radiación, precipitación y la ET₀ que comunica SiAR (`EtPMon`), entre otros campos. La PM FAO-56 de referencia se calcula por separado en [el pipeline científico](../scientific_pipeline).

## V3 en la instalación operativa

### Lanzar una sincronización manual

1. Abre el panel de la instalación V3. Elige la comunidad autónoma y marca las estaciones en **Elegir estaciones para sincronizar**. La casilla **Todas** selecciona el conjunto de esa comunidad.
2. Usa **Consultar desde** para fijar la fecha inicial o usar la instalación de cada estación. Indica la **Fecha final** en formato `DD/MM/AAAA` y pulsa **Solicitar estaciones**. Para el histórico 2000–2025, usa `01/01/2000` y `31/12/2025`. El planificador aplica el periodo de la estación y revisa lo que queda pendiente dentro del intervalo.
3. Comprueba en **Trabajos** que aparecen las estaciones y el periodo solicitados. Si la sincronización está pausada y quieres ejecutarla, usa **Reanudar**.

Desde el directorio de una instalación V3 completa, con su entorno configurado, la misma solicitud se puede encolar por terminal. Sustituye el código y las fechas según el trabajo.

```bash
python3 -m siar_sync_v3.queue_v3 --desde 2000-01-01 --hasta 2025-12-31 IB04
```

### Comprobar la descarga y la publicación

- V3 guarda localmente las filas en `csv/<ESTACIÓN>_datos_completos.csv`, dentro del directorio de datos de la instalación. Una ausencia confirmada queda registrada en V3 y no genera una fila. Una fila devuelta por SiAR con variables nulas se conserva como observación recibida.
- Comprueba que el trabajo figura **Completado** para el periodo solicitado. Contrasta el CSV local con **Datos disponibles por estación** y revisa las ausencias confirmadas y los días pendientes de reintento. Los contadores del panel son por estación, así que, si necesitas certificar un intervalo, comprueba a qué fechas corresponden los pendientes.
- Si necesitas los CSV para Capitulo-2, revisa además **Publicación en GitHub** y el commit que contiene las estaciones en [`datos_siar_v3/`](../datos_siar_v3). La descarga local y la publicación tienen estados propios.

### Si falla

| Señal | Qué hacer |
| --- | --- |
| En espera de cuota o reserva alcanzada | Consulta la hora de **Reanudar** del trabajo y deja que continúe la cola. |
| Error HTTP, de conexión o respuesta inválida | Revisa la estación, la fecha y el mensaje en **Actividad reciente**. V3 registra las fechas para reintento y aplica esperas crecientes. Si se repite un HTTP 400, comprueba el intervalo y evita pedir fechas anteriores al alcance de la API. |
| Trabajo fallido | Revisa el motivo, corrige el problema indicado y vuelve a solicitar el periodo afectado. Conserva los CSV y el registro local. |
| Error o interrupción en la publicación | Comprueba los CSV locales y consulta el estado y los pendientes del publicador. Revisa el registro del publicador antes de volver a encolar una descarga, porque los datos pueden estar ya guardados. |

Las instantáneas de V3 conservan solo partes de la instalación. Consulta el [publicador y su interfaz](instantaneas/v3_publicador_20261203/README.md), la [gestión de rangos vacíos, cuota y reintentos](instantaneas/v3_rangos_20261204/README.md) y el [selector de fechas y comunidades](instantaneas/v3_desde_20261206/README.md). La [recolección web por comunidades](docs/recolector-web-comunidades-validacion-20261201.md) y el [histórico web de Extremadura](docs/recoleccion-web-extremadura-20261201.md) documentan otra vía de obtención y validación previa a V3.

## Base histórica v2.3.3

El servicio FastAPI de esta carpeta usa [`app.py`](app.py), [`siar_worker.py`](siar_worker.py) y [`templates/index.html`](templates/index.html). Tras validar v2.3.2 y v2.3.3, el estado documentado para este runtime fue **HOLD** el 23/10/2026, pendiente de alinear producción y de validar el modo incremental de 2026. El snapshot científico de 2025 está cerrado. La fecha objetivo predeterminada es el 31/12/2025 y el panel puede contar juntos los huecos históricos y el retraso reciente. El worker respeta la fecha de baja de la estación. Consulta el [estado documentado del proyecto](../docs/PROJECT_STATUS.md).

En una instancia de v2.3.3 que ya esté habilitada, introduce el código de una estación balear y su fecha objetivo en el panel. Pulsa **Analizar cobertura** para ver los días pendientes y **Sincronizar pendientes** para lanzar el trabajo. El worker consulta bloques de hasta siete días, guarda de forma atómica en `datos_siar_baleares/<ESTACIÓN>_datos_completos.csv` dentro del checkout montado y publica mediante checkpoints Git. Revisa el mensaje final y vuelve a analizar la cobertura. Si queda algún día pendiente o falla Git, el mensaje final lo indica y las filas escritas permanecen en el CSV local.

Para una copia aislada de v2.3.3, el [Compose](docker-compose.yml) monta la raíz del checkout en `/app/Capitulo-1` y requiere `init: true`. La configuración privada se carga desde un `.env` local. El fichero [`.env.example`](.env.example) documenta las variables. El [Dockerfile](Dockerfile) combina el almacén de confianza de `certifi` con [la cadena pública adicional de SiAR](certs/siar_extra_chain.pem). La verificación TLS permanece habilitada. Si se usa `SIAR_CA_BUNDLE`, debe apuntar al bundle correspondiente.
