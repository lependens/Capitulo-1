# Encargo 2: búsqueda bibliográfica y novedad (para la revista)

**Dónde:** ChatGPT con búsqueda profunda (*deep research*).

**Resultado:** `resultados/02_bibliografia.md` y, aparte, `resultados/02_bibliografia.bib` (BibTeX).

---

Necesito una revisión bibliográfica rigurosa para un artículo científico sobre este trabajo:

> Estimar la evapotranspiración de referencia diaria y semanal (ET0, Penman-Monteith FAO-56) en ubicaciones **sin estación meteorológica**, corrigiendo datos de rejilla (reanálisis y previsión de Open-Meteo, ERA5, AgERA5) con aprendizaje automático (gradient boosting) entrenado con la red agroclimática SiAR de España. Se compara con la interpolación espacial (IDW) de la red, con la media de ambos, con un coeficiente mensual de corrección y con una corrección física del viento. Validación dejando fuera estaciones enteras (leave-one-station-out), prerregistro de criterios y error a escala semanal de riego. Zonas: Baleares (9 estaciones) y Andalucía-Extremadura (127).

Busca y resume, **solo con trabajos verificables (DOI obligatorio; si no lo encuentras, márcalo como «sin verificar»)**:

1. Corrección del sesgo de ET0 de reanálisis o previsión (ERA-Interim, ERA5, ERA5-Land, AgERA5, GFS, ECMWF) frente a estaciones, sobre todo en España y el Mediterráneo (por ejemplo, Paredes et al. 2018, Martí et al.). Métodos y errores obtenidos.
2. ML para ET0 con pocas variables o sin estación: validación espacial (estación no vista) frente a validación temporal. Cuántos trabajos validan de verdad en estaciones no vistas.
3. Interpolación espacial de ET0 (IDW, kriging, regresión-kriging) y densidad de red: a qué distancia deja de funcionar.
4. Previsión de ET0 a 1–7 días: errores semanales publicados (por ejemplo, Medina y Tian, 2020).
5. Calidad del viento en redes agroclimáticas y su efecto en la ET0 (emplazamiento, abrigo, altura del anemómetro).
6. Productos operativos de ET0 en España (SiAR, servicios autonómicos, Copernicus, EUMETSAT LSA SAF) y qué resolución y error declaran.
7. Prerregistro y validación honesta en ciencias agrarias o hidrología (si los hay).

Para cada bloque: los 3–6 trabajos más relevantes, con una tabla (autores, año, revista, DOI, zona, método, validación, error en mm/día o %) y dos líneas sobre qué aporta nuestro trabajo frente a ellos.

**Al final:** (a) qué partes de nuestro trabajo **no son nuevas** y hay que citar como tales; (b) cuál es la aportación nueva y defendible en 3 frases; (c) 5 revistas adecuadas, con su factor de impacto y cuartil actuales (indica la fuente y el año).
