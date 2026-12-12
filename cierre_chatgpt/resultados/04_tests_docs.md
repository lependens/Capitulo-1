# Encargo 4 · Pruebas FAO-56 y documentación de SIAR Sync

**Fecha:** 2026-12-12

**Modelo:** OpenAI GPT-6 (Codex)

## Pruebas de la referencia

El ejemplo diario 18 de Uccle parte de la velocidad a 10 m y las horas de sol publicadas. Comprueba las presiones de vapor, el déficit, Ra, Rso, Rnl, Rn y la ET₀ de **3,88 mm/día** con una tolerancia de **±0,005 mm/día**. Los ejemplos 10–12 de Río de Janeiro comprueban la cadena de radiación con **±0,05 MJ/m²/día**. En ambos casos se usa media unidad del último decimal publicado para cada magnitud. La prueba de Uccle obtiene las horas de luz con la ecuación 34. [FAO-56, capítulo 3](https://www.fao.org/4/x0490e/x0490e07.htm) · [capítulo 4](https://www.fao.org/4/x0490e/x0490e08.htm)

| Hallazgo de la auditoría | Fallo esperado en `unittest` |
| --- | --- |
| E1 · Viento en calma | Con viento observado de 0 m/s, la variante sintética de Uccle daría 3,61 mm/día al aplicar el mínimo recomendado de 0,5 m/s. |
| E2 · Altura del viento | El pipeline detiene el cálculo a 10 m. El ejemplo 18 daría 3,88 mm/día tras convertir a 2 m con la ecuación 47. |
| E5 · Fuentes de humedad | Dos variantes sintéticas dan 4,20 mm/día con solo HR máxima (ec. 18) y 3,79 mm/día con solo HR media (ec. 19). V1 exige los dos extremos. |

E3 y E4 corresponden a la elegibilidad y al QA del estudio 06 de Capitulo-2. La variante de E5 con punto de rocío carece de campo de entrada en V1. Para E6, el esquema diario carece de un indicador de cobertura horaria con el que construir un caso que distinga un acumulado parcial de un día completo. La simulación y el alcance están documentados en el [informe del encargo 3, PR #99](https://github.com/lependens/Capitulo-1/pull/99).

## Inventario para Capitulo-2

| Ruta de Capitulo-1 | Uso comprobado | Evidencia |
| --- | --- | --- |
| `datos_siar_v3/` | Publicaciones evolutivas de observaciones SiAR (MAPA). Son entrada de las reconstrucciones de referencia de los estudios 03.5 y 06. Para reproducir un estudio, usa el commit y los hashes de su ejecución. | [Constructor de referencia 03.5](https://github.com/lependens/Capitulo-2/blob/6259e724b8b6c94d1800f5411e3ded5a1106dbf9/tools/build_reference_from_raw.py) · [referencia del estudio 06](https://github.com/lependens/Capitulo-2/blob/6259e724b8b6c94d1800f5411e3ded5a1106dbf9/studies/06_andalucia_extremadura/referencia.py) |
| `scientific_pipeline/src/siar_science/` | Dependencia directa del cálculo de la referencia. Capitulo-2 carga `calculate` y `write_combined_csv` desde el checkout de Capitulo-1. | [Importación desde el checkout](https://github.com/lependens/Capitulo-2/blob/6259e724b8b6c94d1800f5411e3ded5a1106dbf9/tools/build_reference_from_raw.py#L69-L75) |
| `siar-sync/`, `siar-sync/instantaneas/` | V3 sigue siendo el origen operativo de las publicaciones que usa Capitulo-2. El código v2.3.3 de esta carpeta y las instantáneas parciales de V3 conservan su historial técnico. | [Guía de SIAR Sync](../../siar-sync/README.md) |
| `datos_siar_baleares/`, `data_quality/siar/post/`, `scientific_pipeline/results/` | Fuentes históricas que siguen sirviendo para reproducir resultados congelados. El estudio 05 exporta lluvia de los CSV de Baleares y el constructor del estudio 03.5 lee el Quality POST. Capitulo-2 conserva sus exportaciones con manifiestos. | [Exportador de lluvia](https://github.com/lependens/Capitulo-2/blob/6259e724b8b6c94d1800f5411e3ded5a1106dbf9/tools/export_siar_lluvia.py) · [README de Capitulo-2](https://github.com/lependens/Capitulo-2/blob/6259e724b8b6c94d1800f5411e3ded5a1106dbf9/README.md) |
| `legacy/` | Archivo histórico de adquisición, fórmulas, modelos, paneles y derivados. | [Inventario legacy](../../legacy/README.md) |

El [README de SIAR Sync](../../siar-sync/README.md) documenta la solicitud manual, los destinos de los CSV, la comprobación de descarga y publicación y los pasos ante un fallo.

## Validación antes de la PR

En Windows con Python 3.12.14 y el paquete instalado con el extra `ml`, se ejecutaron 130 pruebas científicas (126 correctas y 4 fallos esperados), las 3 pruebas del registro de huecos y `siar-science --help`. La instalación local usó las dependencias disponibles sin acceso al índice. El workflow de la PR ejecuta la matriz Linux de Python 3.11, 3.12 y 3.13. [Workflow científico](../../.github/workflows/scientific-pipeline-tests.yml)
