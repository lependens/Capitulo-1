# SIAR Sync V3: instantánea del publicador y su interfaz

Instantánea de los archivos instalados en el servidor el 3 de diciembre de 2026. **No es una copia completa ni una distribución instalable de SIAR Sync V3**: el resto de sus módulos y su configuración no forman parte de esta carpeta. No sustituir una instalación completa por esta instantánea.

## Cambios registrados

- Las fechas pendientes se agrupan por estación y el CSV se lee una vez para comprobar el lote.
- Los CSV ya idénticos en el repositorio de publicación no se reescriben. Se siguen inspeccionando los archivos, incluidos los cambios que no figuren en el registro de fechas pendientes.
- El panel muestra la fase de publicación, duración y fechas pendientes. Su estado es informativo.
- Se preservan el bloqueo de almacenamiento, la comprobación de hashes y el registro transaccional de las fechas publicadas.

## Archivos

Las carpetas reproducen la ubicación relativa de los archivos en `/home/josep/siar-sync-v3/siar-sync`. Las pruebas requieren el resto de módulos de V3 y sus dependencias, que no se incluyen en esta instantánea.

Se comprobaron las pruebas de publicación, lotes grandes, fechas ausentes, errores de subida, discrepancias del commit y estados de publicación. La ejecución aislada de la batería V3 disponible entonces pasó 133 pruebas. Una publicación real posterior figuró completada en el servidor con cero fechas pendientes al revisarla. La duración observada de ese caso no garantiza la duración de otros lotes.

No se incluyen credenciales, bases de datos, observaciones ni archivos de configuración privada.
