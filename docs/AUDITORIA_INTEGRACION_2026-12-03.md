# Auditoría e integración — 3 de diciembre de 2026

Base examinada: `9030df17` de `main`. El propietario autorizó revisar y fusionar lo pendiente salvo incongruencias o fallos estructurales. Se preparó una rama separada para preservar trabajos ajenos y los datos publicados automáticamente.

## Integración

Se integran las cabezas consultadas de #72, #73, #74, #84, #85, #83, #89 y #92, en ese orden de dependencia. El conflicto add/add de operaciones AEMET se resuelve conservando el reconciliador posterior de #84: verifica el marcador COMPLETE existente y no intenta reemplazarlo; conserva la configuración OAuth persistente y el aislamiento de AEMET. Se añaden pruebas del marcador idéntico y del marcador incorrecto. #85 aporta configuración municipal múltiple y preservación de staging; #83 consume el snapshot por estación. La integración de código no demuestra el primer ciclo natural ampliado ni despliega servicios.

#89 conserva la auditoría histórica de Andalucía y herramientas experimentales; no aprueba importaciones. #92 distingue la fotografía de Extremadura de la operación posterior por comunidades. Las descripciones de PR y actas anteriores pueden contener estados ya superados; permanecen como evidencia fechada.

También se revisaron las ocho ramas remotas antiguas sin PR abierta: ANN, recuperación ML, documentación y presentación AHC. La falta de ascendencia Git se debe a integraciones anteriores con commits distintos. La comparación de archivos muestra el núcleo ANN ya presente y la recuperación ML con la corrección posterior de serialización; no se reemplaza código actual por snapshots antiguos. Se conservan las ramas como historia, sin borrarlas.

## Comprobaciones y correcciones

- Inventario mecánico de la integración inicial: 1.027 archivos versionados, 192 Python, 92 JSON, 104 Markdown y 444 CSV. Sin errores de sintaxis Python, lectura JSON, forma de filas CSV ni destinos relativos Markdown detectados por el comprobador. El inventario es anterior a las nuevas guías de relevo. No verifica anclas, HTML, enlaces dinámicos ni el significado de las mediciones.
- Fallo reproducido en Windows: autocrlf alteraba en el checkout los bytes de referencias Quality/IB09. Se fijan atributos Git para preservar los bytes del repositorio y la política IB09. No se regeneran hashes ni se modifican valores de evidencias. Tras recuperar los bytes exactos, pasan las 127 pruebas científicas.
- La CI Forecast ahora incluye operaciones AEMET y las herramientas históricas/web. Las pruebas POSIX de capacidad se declaran como tales en Windows; siguen ejecutándose en Linux.
- Se incorpora `tools/repository_audit.py` para repetir el inventario sin modificar fuentes.

## Resultados de pruebas y referencias

La primera cabeza de [PR #93](https://github.com/lependens/Capitulo-1/pull/93) superó CI Linux Forecast y las tres versiones de Python científicas. Localmente: 127 pruebas científicas y tres de ledger correctas; Forecast/operaciones/herramientas, 160 correctas y ocho omitidas por requisitos POSIX; backend, 35 correctas y 23 omitidas por condiciones de su batería. Las omisiones no equivalen a escenarios validados. La interfaz superó lint, ocho pruebas y compilación, también tras actualizar sus dependencias. Se corrigieron los 15 avisos iniciales de npm audit: el árbol actualizado devuelve cero vulnerabilidades registradas en esa consulta. ECharts pasa a 6.1.0, Vitest a 4.1.12 y se actualizan Vite, ESLint y TypeScript ESLint; se conserva el diseño de la aplicación. La CI de la cabeza final debe estar verde antes del merge. El aviso de tamaño del chunk de gráficos (>500 kB) continúa como mejora de rendimiento, no fallo de compilación.

La comprobación HTTP HEAD de 195 URL extraídas devolvió 160 respuestas 200, 12 respuestas 403, cinco 404, una 410, una 405, una 406, cuatro errores de URL/conexión/certificado y 11 exclusiones LAN. Hay falsos negativos: el extractor trunca un DOI con paréntesis y captura un punto de puntuación de una URL SIAR. Kaggle Notebooks responde de forma distinta según el cliente. El PDF UIB del artículo de Martí devolvió 410; se conserva la referencia bibliográfica y su DOI, sin sustituir el texto por otra fuente no equivalente. El preflight Kaggle puede requerir permisos y la raíz histórica siarapi no es un endpoint de salud. Estos resultados no certifican contenido científico ni acreditan rotura definitiva. La [auditoría anterior](AUDITORIA_DOCUMENTAL_2026-11-26.md) mantiene su propio corte histórico.

## Hallazgos estructurales que continúan abiertos

1. SIAR Sync V3 no está íntegramente versionado en esta distribución. `siar-sync/` contiene la base histórica y `instantaneas/v3_publicador_20261203/` solo un subconjunto. No es seguro reconstruir V3 desde este árbol sin recuperar los demás módulos.
2. El panel por comunidades documenta código en el servidor que no acompaña íntegramente a su guía en Git. Es necesario preservar y empaquetar esa implementación con su validador.
3. Los catálogos, CSV evolutivos, dataset científico congelado y derivados web tienen propósitos distintos. DRAFT, VERIFIED y NOT_PUBLISHED no son estados intercambiables.
4. Persisten verificaciones operativas y científicas pendientes. No se inspeccionan servicios, credenciales, backups remotos ni todos los artefactos externos en esta auditoría del repositorio.

Se propone ordenar mediante índices y contratos de componente, manteniendo rutas y evidencias. El [relevo](RELEVO_CLAUDE_2026-12-03.md) concreta las siguientes acciones. No se ejecutan despliegues ni operaciones de adquisición.
