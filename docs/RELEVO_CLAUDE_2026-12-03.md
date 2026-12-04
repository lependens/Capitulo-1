# Relevo a Claude — 3 de diciembre de 2026

Este documento permite continuar desde el código y sus evidencias. No acredita ejecución actual del servidor. La [auditoría de integración](AUDITORIA_INTEGRACION_2026-12-03.md) delimita lo comprobado.

## Acceso y límites de disponibilidad

Repositorio: <https://github.com/lependens/Capitulo-1>. En la LAN del propietario, Cockpit se ha utilizado en `https://192.168.1.43:9090/` como `josep@iaserver`. El propietario debe abrir una pestaña libre y completar autenticación o advertencias de certificado cuando haga falta. El acceso al repositorio no concede acceso al servidor, a secretos ni a artefactos externos.

| Componente | Ruta o interfaz documentada | Qué comprobar al retomar |
| --- | --- | --- |
| SIAR Sync V3 | `/home/josep/siar-sync-v3/siar-sync`; datos `/home/josep/siar-sync-v3-data/`; panel `http://192.168.1.43:8003/` | Checkout, módulos completos, servicio, cola, CSV y fecha real de publicación. La instantánea del publicador no es el runtime completo. |
| SIAR Forecast | `/srv/siar-forecast/raw/`; panel `https://192.168.1.43:8091/` | Últimas capturas útiles: una ejecución completa con CSV vacío no demuestra previsión útil. |
| AEMET Forecast | `/opt/aemet-forecast/`, `/etc/aemet-forecast/`, `/srv/aemet-forecast/raw/` | Release activa, correspondencia con Git, municipios, ciclos naturales, límites HTTP, backups y restore. No leer ni mostrar valores secretos. |
| Export AEMET | `/var/lib/aemet-forecast/export/status.json` | Fecha de generación, acceso de la identidad web y correspondencia estación/municipio/captura. |
| Recolector web por comunidades | `http://192.168.1.43:8095/`; `/home/josep/siar-web-dashboard-v2/` | Preservar y versionar worker, panel y validador completos antes de considerarlo reproducible desde Git. |
| Artefactos ET₀ V2 | `/srv/siar-project/scientific-artifacts/` | Catálogo canónico, manifiestos y hashes antes de leer; `et0-v2/derived/v1/catalog.json` es un derivado DRAFT histórico. |
| Catálogo V2 VERIFIED documentado | `/srv/siar-project/scientific-artifacts/et0-v2-verified-catalog-20261124/catalog.json` | Cotejar con [certificación](../scientific_pipeline/docs/et0_v2_certificacion_evidencia.md); VERIFIED técnico no equivale a aprobación científica. |

## Orden de continuación

1. Verificar de forma solo lectura versiones desplegadas y preservación de rutas que no están íntegramente en Git. Obtener un inventario sin secretos y un commit reproducible de V3 y del recolector por comunidades.
2. Comprobar continuidad de Forecast, capturas útiles, preservación y restauración en cuarentena. Los recibos y actas son evidencia pasada, no verificación remota en tiempo real.
3. Revisar pendientes de Andalucía y de comunidades antes de importar: identidad, precisión web/API, suelos, duplicados, conflictos y fechas vacías. No transformar ausencia de fila en ausencia confirmada.
4. Continuar la [auditoría científica independiente](../scientific_pipeline/docs/et0_v2_auditoria_cientifica_tfg_tfm.md) y el [recorrido científico](RECORRIDO_CIENTIFICO.md). Mantener separados DEVELOPMENT, TEST, retrospectiva e inferencia prospectiva; no reabrir selección de modelos utilizando TEST.

## Organización propuesta

Mantener el monorepo y las rutas actuales de datos, manifiestos y capítulos históricos. La mejora inmediata es navegación y trazabilidad: esta guía como entrada, operaciones al lado de cada componente y actas fechadas como historia. Una segunda fase puede añadir una distribución completa `siar-sync-v3/` y un paquete del recolector por comunidades, con dependencias fijadas, instalación, configuración de ejemplo, pruebas y commit de despliegue. No moverlos ni sustituir el runtime a partir de la instantánea parcial.

No trasladar datos científicos a Capítulo 2 sin manifiesto y hashes. El desarrollo de Capítulo 2 tiene un repositorio independiente y no se presume actualizado por esta integración.
