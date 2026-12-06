"""Inventario de datos SIAR V3 de Andalucía y Extremadura (2000-2025)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
START, END = pd.Timestamp("2000-01-01"), pd.Timestamp("2025-12-31")

PROV = {"AL": "Almería", "CA": "Cádiz", "CO": "Córdoba", "GR": "Granada", "H": "Huelva",
        "J": "Jaén", "MA": "Málaga", "SE": "Sevilla", "BA": "Badajoz", "CC": "Cáceres"}
REG = {p: ("Extremadura" if p in ("BA", "CC") else "Andalucía") for p in PROV}
PM_INPUTS = ["TempMax", "TempMin", "HumedadMedia", "VelViento", "Radiacion"]
VARS = ["TempMedia", "TempMax", "TempMin", "HumedadMedia", "HumedadMax", "HumedadMin",
        "VelViento", "Radiacion", "Precipitacion", "EtPMon"]


def dms(v):
    m = re.fullmatch(r"(\d{2,3})(\d{2})(\d{2})(\d{3})([NSEW])", v)
    deg, mi, s, ms, h = m.groups()
    x = int(deg) + int(mi) / 60 + (int(s) + int(ms) / 1000) / 3600
    return -x if h in "SW" else x


def local_date(ts):
    # El catálogo da la medianoche local en UTC (22:00 o 23:00 del día anterior).
    return (pd.Timestamp(ts) + pd.Timedelta(hours=3)).normalize() if ts else pd.NaT


cat = pd.read_csv(Path(__file__).with_name("catalogo_raw.csv"), sep=";", dtype=str, keep_default_na=False)
cat["prefijo"] = cat.Codigo.str.extract(r"^([A-Z]+)")[0]
cat["provincia"] = cat.prefijo.map(PROV)
cat["region"] = cat.prefijo.map(REG)
cat["instalacion"] = cat.Fecha_Instalacion.map(local_date)
cat["baja"] = cat.Fecha_Baja.map(local_date)
cat["lat"] = cat.Latitud.map(dms)
cat["lon"] = cat.Longitud.map(dms)
cat["altitud"] = pd.to_numeric(cat.Altitud)

rows, yearly, var_tot = [], [], []
qc_total = {"ET0<0": 0, "ET0>12": 0, "Tmax<Tmin": 0, "Rad<0 o >35": 0, "Hum>100": 0}
for st in cat.itertuples():
    path = REPO / "datos_siar_v3" / f"{st.Codigo}_datos_completos.csv"
    df = pd.read_csv(path, dtype={"Estacion": str})
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df[(df.Fecha >= START) & (df.Fecha <= END)]
    a = max(START, st.instalacion)
    b = min(END, st.baja) if pd.notna(st.baja) else END
    expected = max(0, (b - a).days + 1)
    present = df[VARS].notna().any(axis=1)
    et0 = df["EtPMon"].notna()
    pm = df[PM_INPUTS].notna().all(axis=1)
    d = df[present]
    qc = {
        "ET0<0": int((d.EtPMon < 0).sum()), "ET0>12": int((d.EtPMon > 12).sum()),
        "Tmax<Tmin": int((d.TempMax < d.TempMin).sum()),
        "Rad<0 o >35": int(((d.Radiacion < 0) | (d.Radiacion > 35)).sum()),
        "Hum>100": int(((d.HumedadMax > 100.5) | (d.HumedadMedia > 100.5)).sum()),
    }
    for k, v in qc.items():
        qc_total[k] += v
    rows.append(dict(
        codigo=st.Codigo, nombre=st.Estacion, provincia=st.provincia, region=st.region,
        lat=round(st.lat, 4), lon=round(st.lon, 4), altitud=st.altitud,
        instalacion=st.instalacion.date(), baja=st.baja.date() if pd.notna(st.baja) else None,
        dias_periodo=expected, filas=len(df), dias_con_datos=int(present.sum()),
        filas_vacias=int((~present).sum()), dias_et0=int(et0.sum()), dias_pm_completo=int(pm.sum()),
        primera=d.Fecha.min().date() if len(d) else None, ultima=d.Fecha.max().date() if len(d) else None,
        cobertura_et0=round(100 * et0.sum() / expected, 1) if expected else None,
        **{f"qc_{k}": v for k, v in qc.items()},
    ))
    y = df.assign(anio=df.Fecha.dt.year, et0=et0).groupby("anio").et0.sum()
    for anio in range(2000, 2026):
        ya = max(a, pd.Timestamp(f"{anio}-01-01"))
        yb = min(b, pd.Timestamp(f"{anio}-12-31"))
        exp_y = max(0, (yb - ya).days + 1)
        yearly.append(dict(codigo=st.Codigo, region=st.region, provincia=st.provincia, anio=anio,
                           esperados=exp_y, et0=int(y.get(anio, 0))))
    var_tot.append(df.loc[present, VARS].notna().sum().rename(st.Codigo))

est = pd.DataFrame(rows)
yr = pd.DataFrame(yearly)
var = pd.DataFrame(var_tot)
var["region"] = est.set_index("codigo").region
est.to_csv(OUT / "inventario_estaciones.csv", index=False)

summary = {}
for reg, g in est.groupby("region"):
    vg = var[var.region == reg].drop(columns="region").sum()
    summary[reg] = dict(
        estaciones=len(g), activas_2025=int((g.baja.isna() | (pd.to_datetime(g.baja) > "2025-12-31")).sum()),
        con_datos=int((g.dias_con_datos > 0).sum()),
        dias_periodo=int(g.dias_periodo.sum()), dias_con_datos=int(g.dias_con_datos.sum()),
        dias_et0=int(g.dias_et0.sum()), dias_pm=int(g.dias_pm_completo.sum()),
        filas_vacias=int(g.filas_vacias.sum()),
        anios_estacion=round(g.dias_et0.sum() / 365.25, 1),
        cobertura=round(100 * g.dias_et0.sum() / g.dias_periodo.sum(), 1),
        altitud=[int(g.altitud.min()), int(g.altitud.median()), int(g.altitud.max())],
        estaciones_10_anios=int((g.dias_et0 >= 3652).sum()),
        variables={k: round(100 * vg[k] / g.dias_con_datos.sum(), 1) for k in VARS},
    )
prov = est.groupby(["region", "provincia"]).agg(
    estaciones=("codigo", "count"), dias_et0=("dias_et0", "sum"), dias_periodo=("dias_periodo", "sum"))
prov["cobertura"] = (100 * prov.dias_et0 / prov.dias_periodo).round(1)
prov["anios_estacion"] = (prov.dias_et0 / 365.25).round(1)
peryear = yr.groupby(["region", "anio"]).agg(estaciones_activas=("esperados", lambda s: int((s > 0).sum())),
                                             et0=("et0", "sum"), esperados=("esperados", "sum")).reset_index()
json.dump(dict(resumen=summary, qc=qc_total,
               provincias=prov.reset_index().to_dict("records"),
               por_anio=peryear.to_dict("records")),
          open(OUT / "resumen.json", "w"), ensure_ascii=False, indent=1, default=str)
yr.to_csv(OUT / "cobertura_anual.csv", index=False)
print(json.dumps(summary, ensure_ascii=False, indent=1))
print(qc_total)
print(prov)
print(est.sort_values("cobertura_et0").head(12)[["codigo", "dias_periodo", "dias_et0", "cobertura_et0", "instalacion", "baja", "primera", "ultima"]].to_string())
