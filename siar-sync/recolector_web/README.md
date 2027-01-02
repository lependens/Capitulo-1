# Recolector de la web pública de SiAR

Navegador automático (Playwright + Chromium sin ventana) que consulta la página pública de datos diarios de SiAR, sin la API. Corre en `iaserver`: el panel en `~/siar-web-dashboard-v2` (puerto 8095) y el motor en `~/siar-web-opt-ba206-20261201`.

Fuente de los datos: Sistema de Información Agroclimática para el Regadío. Ministerio de Agricultura, Pesca y Alimentación.

| Carpeta | Contenido |
| --- | --- |
| `panel/` | `server.py` e `index.html` (panel), `worker.py` (cola), `validar.py`, `huecos_v3.py`, `estaciones_permitidas.json` y los programas de lotes |
| `motor/` | Consulta, paginación, normalización y CSV; programas del lote de Extremadura |
| `comparacion/` | Muestra sorteada y comparador web–API de Aragón (estudio 11 de Capitulo-2) |
| `tests/` | Pruebas sin red de las reglas nuevas |

Todo se copió del servidor el 28-12-2026 y se comprobó por SHA-256 antes de cambiar nada. No están en el repo los datos, las bases SQLite ni `extremadura_estaciones.json` (el catálogo que usan `extremadura_anual.py`, `extremadura_noche.py` y los programas de Extremadura).

## Programas de lotes

Pasan una comunidad terminada a SIAR Sync V3. **Escriben en V3 y en GitHub: solo con el visto bueno de Josep.** Las credenciales no están en el código; las de publicar se leen del entorno del servidor y se borran al acabar.

| Paso | General | Copias de lotes ya hechos |
| --- | --- | --- |
| Preparar (instantánea, huellas, conflictos y fechas vacías) | `preparar_lote_v3.py <código>` | `preparar_{galicia,murcia,valencia}_v3.py` |
| Auditar | `auditar_lote_independiente.py <lote>` | — |
| Separar estaciones nuevas y ya existentes en V3 | `lotes/separar_lote.py <lote>` | — |
| Importar las nuevas | `importar_lote_nuevo_v3.py <lote>`; no escribe nada sin `--aplicar` | `importar_lote_v3.py` (Castilla-La Mancha) |
| Importar las que V3 ya tiene (conserva sus filas y añade solo las fechas que faltan; exige V3 en pausa) | `lotes/importar_fusion.py <lote>`; no escribe nada sin `--aplicar`. La publica V3 al reanudarse | Andalucía, 3-12-2026 (solo en el servidor) |
| Publicar las nuevas | `publicar_lote_nuevo_v3.py <lote>`; **publica directamente**, sin modo de prueba. Lanzarlo con `/usr/bin/python3` (necesita pandas) desde `~/siar-sync-v3/siar-sync` (de ahí lee la configuración), justo después de importar: si falla, V3 publica los CSV al minuto siguiente, pero sin la ficha de procedencia | `publicar_lote_v3.py`, `publicar_murcia_auditada_v3.py`, `publicar_valencia_pendiente_v3.py` |

Extremadura usó los suyos, en `motor/`: `preparar_extremadura_v3.py`, `incorporar_extremadura_v3.py` y `validar_pendientes_v3.py`.

## Pruebas

```bash
python3 -m unittest tests/test_parada.py
python3 -m unittest tests/test_web_api.py
python3 -m unittest tests/test_lotes.py
(cd motor && python3 -m unittest test_ba206 test_extremadura_noche test_siar_web_descarga)
SIAR_PANEL_DATOS=$(mktemp -d) PYTHONPATH=panel python3 -m unittest panel/tests_andalucia/*.py
```

Las del motor necesitan Python ≥ 3.11, no red. `panel/test_validacion.py` solo funciona en el servidor, porque lee un bloque real de Galicia.

## Reglas de funcionamiento (desde el 28-12-2026)

- **Una consulta a la vez y 60 s de pausa** tras cada una. Antes la pausa era de 15 s y solo tras un error.
- **Parada a los 5 fallos seguidos**, de cualquier tipo. La cola queda como estaba: nada se parte ni se marca como fallido.
- **Parada inmediata si SiAR responde 401, 403 o 429.** No se intenta seguir por otra vía.
- Tras una parada, `parada_fallos.json` (en la carpeta de la comunidad) guarda el motivo. **No se puede reanudar hasta que alguien lo mire y lo retire.**
- Un fallo suelto se anota solo cuando otra consulta acierta. Un año que falla dos veces se parte en meses; un mes que falla dos veces queda `FAILED`.
- La web pide cada página de la tabla por separado. El motor espera a que llegue cada tramo, usa la opción de 365 registros por página (2 o 3 peticiones por año en vez de 8) y comprueba que las filas leídas son las que anuncia la web. Antes del 28-12 no esperaba, y con la web lenta fallaban todas las consultas.
- La web cambió los nombres de las columnas el 28-12-2026. Se aceptan los nuevos y los antiguos; cualquier otro nombre u orden se rechaza. Comprobado con MU01 en 2024 (366 días) frente a la web antigua: temperaturas, humedades, radiación, lluvia, ET0 y suelo iguales; dos días de viento cambian 0,01 m/s por redondeo.
- **La web nueva deja en blanco las horas de las 00:00** (24 casos en MU01 en 2024). Se guardan vacías, no se rellenan.
- Colas nuevas: desde 2004-01-01 y solo con las estaciones de `estaciones_permitidas.json` (las 130 activas y dos de baja reciente: HU11, en 2025, y LE08, en 2026).
- Un cerrojo impide dos recolectores a la vez en las comunidades del panel.
