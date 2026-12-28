# Recolector de la web pública de SiAR

Navegador automático (Playwright + Chromium sin ventana) que consulta la página pública de datos diarios de SiAR, sin la API. Corre en `iaserver`: el panel en `~/siar-web-dashboard-v2` (puerto 8095) y el motor en `~/siar-web-opt-ba206-20261201`.

Fuente de los datos: Sistema de Información Agroclimática para el Regadío. Ministerio de Agricultura, Pesca y Alimentación.

| Carpeta | Contenido |
| --- | --- |
| `panel/` | `server.py` (panel), `worker.py` (cola), `validar.py`, `huecos_v3.py` y `estaciones_permitidas.json` |
| `motor/` | Consulta, paginación, normalización y CSV |
| `tests/` | Pruebas sin red: `python3 -m unittest tests/test_parada.py` |

El primer commit de esta carpeta es la copia exacta (SHA-256) de lo que había en uso el 28-12-2026. **Faltan por guardar** `index.html`, los scripts de preparar, auditar, importar y publicar lotes, y las pruebas antiguas.

## Reglas de funcionamiento (desde el 28-12-2026)

- **Una consulta a la vez y 60 s de pausa** tras cada una. Antes la pausa era de 15 s y solo tras un error.
- **Parada a los 5 fallos seguidos**, de cualquier tipo. La cola queda como estaba: nada se parte ni se marca como fallido.
- **Parada inmediata si SiAR responde 401, 403 o 429.** No se intenta seguir por otra vía.
- Tras una parada, `parada_fallos.json` (en la carpeta de la comunidad) guarda el motivo. **No se puede reanudar hasta que alguien lo mire y lo retire.**
- Un fallo suelto se anota solo cuando otra consulta acierta. Un año que falla dos veces se parte en meses; un mes que falla dos veces queda `FAILED`.
- La web pide cada página de la tabla por separado. El motor espera a que llegue cada tramo, usa la opción de 365 registros por página (2 o 3 peticiones por año en vez de 8) y comprueba que las filas leídas son las que anuncia la web. Antes del 28-12 no esperaba, y con la web lenta fallaban todas las consultas.
- Colas nuevas: desde 2004-01-01 y solo con las estaciones de `estaciones_permitidas.json`.
- Un cerrojo impide dos recolectores a la vez en las comunidades del panel.
