"""Figuras estáticas del inventario (PNG para el informe en GitHub)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

OUT = Path(sys.argv[1])
est = pd.read_csv(OUT / "inventario_estaciones.csv")
yr = pd.read_csv(OUT / "cobertura_anual.csv")
res = json.load(open(OUT / "resumen.json"))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"Andalucía": "#257de0", "Extremadura": "#f47230"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

# 1. Mapa de estaciones: tamaño = años con ET0, color = región, hueco = sin ET0
fig, ax = plt.subplots(figsize=(7.5, 6.2))
for reg, g in est.groupby("region"):
    ok = g[g.dias_et0 > 365]
    ax.scatter(ok.lon, ok.lat, s=8 + ok.dias_et0 / 365.25 * 5, color=COL[reg], alpha=.75,
               edgecolor="white", linewidth=1, label=f"{reg} ({len(g)} estaciones)")
    bad = g[g.dias_et0 <= 365]
    ax.scatter(bad.lon, bad.lat, s=40, facecolor="none", edgecolor=COL[reg], linewidth=1.5)
ax.scatter([], [], s=40, facecolor="none", edgecolor=INK2, label="Menos de 1 año con ET0")
ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud"); ax.set_aspect(1.25)
ax.set_title("Estaciones SIAR 2000–2025 (tamaño = años con ET0)", loc="left")
ax.grid(color=GRID, linewidth=.6); ax.legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "mapa_estaciones.png", dpi=150); plt.close(fig)

# 2. Estaciones activas y cobertura por año
py = pd.DataFrame(res["por_anio"])
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for reg, g in py.groupby("region"):
    axs[0].plot(g.anio, g.estaciones_activas, color=COL[reg], linewidth=2, label=reg)
    axs[1].plot(g.anio, 100 * g.et0 / g.esperados, color=COL[reg], linewidth=2, label=reg)
axs[0].set_title("Estaciones activas por año", loc="left")
axs[1].set_title("Días con ET0 sobre días de servicio (%)", loc="left")
axs[1].set_ylim(80, 101)
for ax in axs:
    ax.grid(axis="y", color=GRID, linewidth=.6)
axs[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "evolucion_anual.png", dpi=150); plt.close(fig)

# 3. Mapa de calor estación × año (cobertura de ET0)
yr["cob"] = (100 * yr.et0 / yr.esperados).where(yr.esperados > 0)
order = est.sort_values(["region", "provincia", "codigo"]).codigo.tolist()
mat = yr.pivot(index="codigo", columns="anio", values="cob").loc[order]
cmap = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
cmap.set_bad("#f2f2f2")
fig, ax = plt.subplots(figsize=(9, 24))
im = ax.imshow(mat.values, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="none")
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=6)
ax.set_xticks(range(0, 26, 5)); ax.set_xticklabels(range(2000, 2026, 5))
ax.set_title("Cobertura anual de ET0 por estación (%). Gris: fuera de servicio", loc="left")
cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.02); cb.set_label("% de días con ET0")
fig.tight_layout(); fig.savefig(OUT / "cobertura_estacion_anio.png", dpi=130); plt.close(fig)
print("figuras ok")
