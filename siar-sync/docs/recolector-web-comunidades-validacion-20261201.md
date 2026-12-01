# Recolector web por comunidades y revisión previa a SIAR Sync V3

Estado observado el 1 de diciembre de 2026. El recolector consulta la interfaz web oficial de SIAR mediante Chromium sin ventana en el servidor; no usa la API SIAR para obtener observaciones. La validación es técnica y no certifica el valor científico de cada medición.

## Uso

El panel de red local está disponible en `http://192.168.1.43:8095/`, también mediante el acceso existente en CasaOS. Permite elegir una comunidad y poner en marcha o reanudar su cola; solo debe ejecutarse una comunidad a la vez. «Parar» solicita detenerse después del bloque en curso. El proceso guarda el progreso y puede reanudarse; la parada no es inmediata. Andalucía, Baleares y Extremadura están protegidas contra un inicio accidental, porque ya existen datos.

El catálogo y su clasificación territorial proceden de SIAR Sync V3; ciertas asignaciones territoriales son provisionales y deben verificarse. En una nueva ejecución se fija el periodo desde 2000, limitado por las fechas de instalación y baja que figuren en el catálogo, hasta dos días antes de crear la cola. Si una baja es desconocida no se infiere automáticamente. Si no consta fecha de instalación se impide el inicio. La configuración de fechas se fija al crear la cola; reanudar no amplía automáticamente su fecha final.

Se intentan intervalos de hasta 366 días por estación. Si falla un intervalo mayor de 31 días, se divide en intervalos más pequeños; los fallos de intervalos cortos se reintentan hasta dos veces. El número de paquetes pendientes puede crecer al dividirse uno. La extracción conserva paginación, cabeceras, filas y hash de cada bloque en SQLite. El CSV es un derivado y las filas con fecha pero sin variables meteorológicas útiles se registran como pendientes, sin confirmar ausencia definitiva. Se admiten columnas de suelo de 10 y 30 cm conocidas. La nueva versión del worker conserva columnas adicionales en los bloques originales, las excluye del CSV derivado de 23 columnas y las señala para revisión. Este cambio entra en vigor cuando se inicia un nuevo proceso: un worker ya en marcha conserva la versión cargada al arrancar. Las columnas base desconocidas o ambiguas siguen rechazándose.

El panel indica la primera y la última observación guardadas en los CSV del recolector para cada estación. Esos extremos no garantizan continuidad; puede haber fechas vacías o pendientes entre ambos.

## Avance

El porcentaje divide los días de intervalos `DONE` entre la suma de días de intervalos terminales o pendientes `DONE`, `PENDING` y `FAILED`. Los intervalos padre `SPLIT` no se suman, para evitar contarlos además de sus hijos. El 100 % significa que se procesaron los intervalos planificados, no que todos los días tengan observaciones ni que los datos estén validados científicamente. Las fechas y el ámbito dependen del catálogo y de la configuración fijada para esa ejecución.

## Comprobación automática y lista para V3

El servicio ejecuta periódicamente la validación técnica de cada comunidad configurada. La pantalla «Ver datos pendientes» muestra la fecha de esa validación y, por estación, el estado, filas nuevas respecto al CSV de V3, filas iguales, conflictos, fechas sin valores y observaciones. La comparación numérica tolera diferencias de representación equivalentes, como 1 y 1.0.

La validación comprueba el SHA-256 de los bloques guardados, reconstruye las filas normalizadas y las compara con el CSV candidato, verifica cabeceras canónicas, fechas, duplicados, identidad de estación y diferencias con el CSV V3 presente. Cualquier discrepancia o valor de suelo se señala para revisión. Durante una escritura en curso puede aparecer una discrepancia transitoria y volverá a comprobarse en el siguiente ciclo. Los informes pueden quedar obsoletos si cambian las fuentes o V3; deben verificarse de nuevo antes de incorporar datos.

Las etiquetas son técnicas: `PREPARADO` significa que los controles implementados no encontraron impedimentos y existen filas nuevas, no una aprobación científica ni una importación; `REVISAR` señala dudas, diferencias o valores de suelo; `SIN_NOVEDADES` indica que las filas comparadas ya coinciden; `SIN_DATOS` indica ausencia de filas candidatas. Las fechas vacías no se convierten en ceros ni en `CONFIRMED_NO_DATA`. Debe conservarse su evidencia y dejar que V3 las compruebe y determine su estado. Las diferencias no deben sobrescribirse silenciosamente.

El botón es informativo: **no modifica SIAR Sync V3 ni transfiere archivos**. La incorporación requiere una decisión posterior del propietario y un procedimiento que vuelva a comprobar hashes, datos en destino, duplicados, conflictos, fechas vacías y tratamiento de columnas adicionales, con copia de seguridad y trazabilidad. En particular, la columna adicional de suelo de BA206 debe excluirse de la copia que se incorpore, manteniendo el origen y la constancia de la exclusión.

## Rutas y operación

| Recurso | Ruta en el servidor |
| --- | --- |
| Panel y controlador | `/home/josep/siar-web-dashboard-v2/server.py` |
| Interfaz | `/home/josep/siar-web-dashboard-v2/index.html` |
| Worker y normalización de suelo | `/home/josep/siar-web-dashboard-v2/worker.py` |
| Validador y pruebas | `/home/josep/siar-web-dashboard-v2/validar.py`, `test_validacion.py` |
| Motor compartido de captura | `/home/josep/siar-web-opt-ba206-20261201/` |
| Datos por comunidad | `/home/josep/siar-web-comunidades/<CODIGO>/` |
| Progreso, bloques, CSV e informe | `progreso.sqlite`, `*_datos_web_v3.csv`, `validacion.json` dentro de cada comunidad |
| Estado y registro del worker | `estado.json` y `recolector.log` dentro de cada comunidad |
| Catálogo y destino V3 | `/home/josep/siar-sync-v3-data/catalog/` y `/home/josep/siar-sync-v3-data/csv/` |
| Panel anterior conservado | `/home/josep/siar-web-dashboard/` |

El panel usa el servicio de usuario `siar-web-dashboard.service`. Estaba activo y habilitado en el momento de la comprobación; no se ha verificado arranque tras reinicio sin sesión de usuario, ya que el linger de esa cuenta estaba desactivado. El panel depende de que esté accesible el catálogo servido por V3. El contenido en estas rutas reside en el servidor; esta documentación no implica copia de seguridad externa ni que el código esté versionado en GitHub.

## Verificación realizada

La prueba funcional con Galicia arrancó, paró y reanudó el worker, conservó su cola y completó 99 bloques sin tareas pendientes o fallidas. El informe más reciente mostrado durante la revisión identificó C01, C02 y LU01 como técnicamente preparados; LU02 quedó para revisión por variables de suelo. El validador se probó con casos de fila nueva, coincidencia, conflicto con V3, CSV alterado y hash de bloque incorrecto. No se transfirieron datos gallegos a V3.
