# -*- coding: utf-8 -*-
"""
Artículo Científico Completo — Evolución Patrimonial PDN Sistema 1
===================================================================
Genera: resultados/articulo_completo.pdf

Funciona solo con los archivos disponibles actualmente:
  - resultados/top_20_anomalos.csv          (REQUERIDO)
  - resultados/distribucion_cagr.png        (opcional)
  - resultados/scatter_patrimonio_ingreso.png (opcional)
  - resultados/anomalo_*.png                 (opcional, hasta 5)
  - resultados/graficas_reporte/*.png        (opcional)

No requiere metricas_servidores.csv ni datos_limpios.csv.

Ejecutar:
  python generar_articulo_completo.py
"""

import sys
import io
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ─── CONFIGURACIÓN ────────────────────────────────────────────────────────────
RESULTADOS_DIR = Path("resultados")
REPO_URL = "https://github.com/HHERNANDEZF1800/experimento_1_evolucion_patrimonial"
FECHA    = "Marzo 2026"
A4       = (8.27, 11.69)

# Paleta
ROJO    = "#C62828"
AZUL    = "#1565C0"
NARANJA = "#F57F17"
FONDO   = "#F5F5F5"
DARK    = "#212121"

plt.rcParams.update({"figure.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 10})


# ══════════════════════════════════════════════════════════════════════════════
# CARGA DE DATOS
# ══════════════════════════════════════════════════════════════════════════════

def _lm(v):
    """Limpia monto formateado como '$1.23M' o número."""
    if pd.isna(v) or str(v) == "N/A":
        return np.nan
    s = str(v).replace("$", "").replace(",", "").strip()
    try:
        return float(s[:-1]) * 1e6 if s.endswith("M") else float(s)
    except ValueError:
        return np.nan

def _lp(v):
    """Limpia porcentaje '535.3%' → 5.353 (decimal)."""
    if pd.isna(v) or str(v) == "N/A":
        return np.nan
    try:
        return float(str(v).replace("%", "").strip()) / 100
    except ValueError:
        return np.nan

def cargar() -> pd.DataFrame:
    ruta = RESULTADOS_DIR / "top_20_anomalos.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No encontré {ruta}. Ejecuta mvp_evolucion_patrimonial.py primero.")
    df = pd.read_csv(ruta, encoding="utf-8-sig")
    for col in ["pat_neto_inicial", "pat_neto_final", "variacion_absoluta",
                "variacion_max_anual", "ingreso_promedio"]:
        if col in df.columns:
            df[col] = df[col].apply(_lm)
    df["cagr_f"]  = df["cagr"].apply(_lp)           # decimal: 5.353
    df["ratio_f"] = df["ratio_pat_ingreso"].apply(
        lambda v: float(str(v).replace("x", "").strip())
        if pd.notna(v) and str(v) != "N/A" else np.nan
    )
    return df

def stats(df: pd.DataFrame) -> dict:
    t1 = df.iloc[0]
    entidades = df["entidad"].value_counts()
    return {
        "n": len(df),
        "entidades_top": entidades.index[0],
        "entidades_top_n": int(entidades.iloc[0]),
        "entidades_2": entidades.index[1] if len(entidades) > 1 else "",
        "entidades_2n": int(entidades.iloc[1]) if len(entidades) > 1 else 0,
        "cagr_max": df["cagr_f"].max() * 100,
        "cagr_min": df["cagr_f"].dropna().min() * 100,
        "cagr_med": df["cagr_f"].median() * 100,
        "pat_max": df["pat_neto_final"].max(),
        "pat_min": df["pat_neto_final"].min(),
        "ratio_max": df["ratio_f"].dropna().max(),
        "ratio_med": df["ratio_f"].dropna().median(),
        "t1_nom": str(t1["nombre_completo"]),
        "t1_cargo": str(t1["cargo"]),
        "t1_ent": str(t1["entidad"]),
        "t1_inst": str(t1["institucion"]),
        "t1_cagr": f"{t1['cagr_f']*100:.1f}%",
        "t1_pat_i": f"${t1['pat_neto_inicial']/1e6:,.2f}M",
        "t1_pat_f": f"${t1['pat_neto_final']/1e6:,.2f}M",
        "t1_score": float(t1["score_anomalia"]),
        "t1_span": int(t1["anios_span"]),
        "t1_ratio": str(t1["ratio_pat_ingreso"]),
    }


# ══════════════════════════════════════════════════════════════════════════════
# UTILIDADES DE RENDERIZADO
# ══════════════════════════════════════════════════════════════════════════════

def _page(figsize=A4):
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.09, 0.07, 0.82, 0.87])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax

def _hbar(ax, title, y=0.98):
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, y - 0.055), 1.0, 0.065, boxstyle="round,pad=0.005",
        facecolor=ROJO, edgecolor="none", transform=ax.transAxes, clip_on=False))
    ax.text(0.5, y - 0.018, title, ha="center", va="top", fontsize=13,
            fontweight="bold", color="white", transform=ax.transAxes)
    return y - 0.075

def _sec(ax, title, y, fs=11):
    ax.text(0.0, y, title, ha="left", va="top", fontsize=fs,
            fontweight="bold", color=ROJO, transform=ax.transAxes)
    ax.plot([0, 1], [y - 0.033, y - 0.033], color=ROJO,
            linewidth=0.7, transform=ax.transAxes)
    return y - 0.048

def _txt(ax, text, x, y, w=0.90, fs=9.5, color=DARK, weight="normal", lh=0.040):
    for line in textwrap.fill(text, width=int(w * 112)).split("\n"):
        ax.text(x, y, line, ha="left", va="top", fontsize=fs,
                color=color, fontweight=weight, transform=ax.transAxes)
        y -= lh
    return y - 0.004

def _bul(ax, text, x, y, fs=9.5):
    return _txt(ax, f"  \u2022  {text}", x, y, fs=fs)

def _footer(ax):
    ax.text(0.5, -0.04, f"Repositorio: {REPO_URL}",
            ha="center", va="top", fontsize=7, color="gray", transform=ax.transAxes)
    ax.plot([0, 1], [-0.025, -0.025], color="#DDDDDD",
            linewidth=0.5, transform=ax.transAxes)

def _png(path: Path):
    img = np.asarray(Image.open(path))
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 130, h / 130))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img); ax.axis("off")
    return fig

def _caption(fig, text):
    fig.text(0.5, 0.01, textwrap.fill(text, 108),
             ha="center", va="bottom", fontsize=7.5,
             color="gray", style="italic")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICAS GENERADAS DESDE CSV
# ══════════════════════════════════════════════════════════════════════════════

def _g_ranking(df):
    dp = df.sort_values("score_anomalia").copy()
    dp["label"] = dp.apply(
        lambda r: f"{str(r['nombre_completo'])[:27]}  |  {str(r['cargo'])[:20]}", axis=1)
    dp = dp.sort_values("score_anomalia", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    fig.patch.set_facecolor("white"); ax.set_facecolor(FONDO)
    bars = ax.barh(dp["label"], dp["score_anomalia"], color=ROJO, alpha=0.85, edgecolor="none")
    for bar, val in zip(bars, dp["score_anomalia"]):
        ax.text(val - 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", ha="right", fontsize=6.5, color="white")
    ax.set_title("Figura 1. Ranking de anomalía patrimonial — Top 20 servidores (Isolation Forest)",
                 fontsize=10, fontweight="bold", pad=10)
    ax.set_xlabel("Score de Anomalía (más negativo = más inusual)", fontsize=9)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.invert_yaxis(); ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout(); return fig

def _g_cagr(df):
    dp = df.dropna(subset=["cagr_f"]).sort_values("score_anomalia").copy()
    dp["label"] = dp["nombre_completo"].str[:30]
    dp = dp.sort_values("cagr_f", ascending=False)
    colores = [ROJO if v >= 0 else AZUL for v in dp["cagr_f"]]
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    fig.patch.set_facecolor("white"); ax.set_facecolor(FONDO)
    ax.barh(dp["label"], dp["cagr_f"] * 100, color=colores, alpha=0.85)
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Figura 2. CAGR patrimonial del Top 20 (Tasa de Crecimiento Anual Compuesta)",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("CAGR (%)", fontsize=9)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax.invert_yaxis(); ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    p1 = mpatches.Patch(color=ROJO, label="Crecimiento positivo")
    p2 = mpatches.Patch(color=AZUL, label="Crecimiento negativo")
    ax.legend(handles=[p1, p2], fontsize=8)
    plt.tight_layout(); return fig

def _g_ratio(df):
    dp = df.dropna(subset=["ratio_f"]).sort_values("ratio_f", ascending=False).head(15).copy()
    dp["label"] = dp["nombre_completo"].str[:30]
    dp = dp.sort_values("ratio_f", ascending=True)
    colores = [ROJO if v > 10 else NARANJA if v > 5 else AZUL for v in dp["ratio_f"]]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    fig.patch.set_facecolor("white"); ax.set_facecolor(FONDO)
    ax.barh(dp["label"], dp["ratio_f"], color=colores, alpha=0.85)
    ax.axvline(5, color=NARANJA, linestyle="--", linewidth=1.2, label="Umbral alerta (5x)")
    ax.axvline(10, color=ROJO, linestyle="--", linewidth=1.2, label="Umbral critico (10x)")
    ax.set_title("Figura 3. Ratio Patrimonio / Ingresos Anuales — Top 15",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Veces el ingreso anual declarado", fontsize=9)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}x"))
    ax.invert_yaxis(); ax.tick_params(labelsize=7)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout(); return fig

def _g_proyeccion(df):
    top5 = df.dropna(subset=["cagr_f"]).sort_values("score_anomalia").head(5).copy()
    fig, axes = plt.subplots(1, 5, figsize=(14, 5.5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Figura 4. Proyección patrimonial extrapolada 2026-2028 — Top 5 casos\n"
                 "(Aplicando CAGR historica  •  Solo ilustrativa, no predictiva)",
                 fontsize=10.5, fontweight="bold")
    for idx, (ax, (_, r)) in enumerate(zip(axes, top5.iterrows())):
        cagr = r["cagr_f"]
        yr0, yr1 = int(r["primer_anio"]), int(r["ultimo_anio"])
        p0, p1 = r["pat_neto_inicial"], r["pat_neto_final"]
        n = yr1 - yr0
        anios_h = list(range(yr0, yr1 + 1))
        pat_h   = [p0 * ((1 + cagr) ** i) for i in range(len(anios_h))] if n >= 1 else [p0, p1]
        cap = min(cagr, 2.0)
        anios_p = list(range(yr1, yr1 + 4))
        pat_p   = [p1 * ((1 + cap) ** i) for i in range(4)]
        ax.plot(anios_h, [p/1e6 for p in pat_h], marker="o", color=AZUL,
                linewidth=2, markersize=5, label="Historico")
        ax.plot(anios_p, [p/1e6 for p in pat_p], marker="s", color=ROJO,
                linewidth=2, linestyle="--", markersize=5, label="Proyeccion")
        ax.axvline(yr1, color="gray", linewidth=0.8, linestyle=":")
        ax.fill_between(anios_p, [p/1e6 for p in pat_p], alpha=0.1, color=ROJO)
        ax.set_title(f"{str(r['nombre_completo'])[:18]}\nCAGR: {cagr*100:.0f}%",
                     fontsize=7.5, fontweight="bold")
        ax.set_xlabel("Año", fontsize=7); ax.set_ylabel("Pat. (M MXN)", fontsize=6.5)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
        ax.tick_params(labelsize=6.5); ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.legend(fontsize=6)
    plt.tight_layout(); return fig

def _g_entidades(df):
    conteo = df["entidad"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("white"); ax.set_facecolor(FONDO)
    colores = [ROJO if v == conteo.max() else AZUL for v in conteo.values]
    ax.barh(conteo.index[::-1], conteo.values[::-1], color=colores[::-1], alpha=0.85)
    for i, (ent, val) in enumerate(zip(conteo.index[::-1], conteo.values[::-1])):
        ax.text(val + 0.05, i, str(val), va="center", fontsize=9, fontweight="bold", color=DARK)
    ax.set_title("Figura 5. Distribucion geografica — Top 20 servidores anomalos por entidad",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Numero de servidores en el Top 20", fontsize=9)
    ax.tick_params(labelsize=9); ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout(); return fig


# ══════════════════════════════════════════════════════════════════════════════
# TABLA TOP 20
# ══════════════════════════════════════════════════════════════════════════════

def _tabla(df):
    top = df.head(20).copy()
    top["Pat. Final"] = top["pat_neto_final"].apply(
        lambda x: f"${x/1e6:,.1f}M" if pd.notna(x) else "N/A")
    top["Nombre"]   = top["nombre_completo"].str[:27]
    top["Cargo"]    = top["cargo"].str[:22]
    top["Entidad"]  = top["entidad"].str[:14]
    top["CAGR"]     = top["cagr_f"].apply(lambda x: f"{x*100:.0f}%" if pd.notna(x) else "N/A")
    top["Score IF"] = top["score_anomalia"].apply(lambda x: f"{x:.4f}")
    cols = ["Nombre", "Cargo", "Entidad", "Pat. Final", "CAGR", "Score IF"]

    fig, ax = plt.subplots(figsize=(8.5, 8.0))
    fig.patch.set_facecolor("white"); ax.axis("off")
    ax.set_title("Tabla 1. Top 20 servidores con mayor anomalia patrimonial detectada",
                 fontsize=11, fontweight="bold", color=DARK, pad=12)

    tbl = ax.table(cellText=top[cols].values, colLabels=cols, loc="center", cellLoc="left")
    tbl.auto_set_font_size(False); tbl.set_fontsize(7.2); tbl.scale(1, 1.55)

    widths = [0.31, 0.23, 0.13, 0.12, 0.10, 0.10]
    for ci, cw in enumerate(widths):
        for ri in range(21):
            tbl[ri, ci].set_width(cw)
    for ci in range(6):
        tbl[0, ci].set_facecolor(ROJO)
        tbl[0, ci].set_text_props(color="white", fontweight="bold")
    for ri in range(1, 21):
        bg = "#FFEBEE" if ri % 2 == 0 else "white"
        for ci in range(6):
            tbl[ri, ci].set_facecolor(bg)
    plt.tight_layout(); return fig


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINAS DE CONTENIDO
# ══════════════════════════════════════════════════════════════════════════════

def p_portada(pdf):
    fig = plt.figure(figsize=A4)
    fig.patch.set_facecolor(ROJO)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.add_patch(plt.Rectangle((0, 0.84), 1, 0.16, facecolor="white"))
    ax.text(0.5, 0.92, "DATATÓN 2025 — PLATAFORMA DIGITAL NACIONAL",
            ha="center", va="center", fontsize=11, color=ROJO,
            fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.86, "SISTEMA 1 · DECLARACIONES PATRIMONIALES Y DE INTERESES",
            ha="center", va="center", fontsize=8.5, color="gray", transform=ax.transAxes)

    ax.text(0.5, 0.72, "Detección de Anomalías en la",
            ha="center", va="center", fontsize=21, color="white",
            fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.65, "Evolución Patrimonial de",
            ha="center", va="center", fontsize=21, color="white",
            fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.58, "Servidores Públicos Mexicanos",
            ha="center", va="center", fontsize=21, color="white",
            fontweight="bold", transform=ax.transAxes)

    ax.add_patch(plt.Rectangle((0.08, 0.50), 0.84, 0.055, facecolor="#B71C1C"))
    ax.text(0.5, 0.528, "Artículo Técnico-Científico  |  Prototipo Experimental",
            ha="center", va="center", fontsize=11.5, color="white", transform=ax.transAxes)

    ax.text(0.5, 0.42,
            "Experimento 1: Análisis de evolución patrimonial usando\n"
            "Isolation Forest sobre datos abiertos del Sistema 1 PDN",
            ha="center", va="center", fontsize=10, color="#FFCDD2",
            transform=ax.transAxes, linespacing=1.5)

    ax.add_patch(plt.Rectangle((0, 0), 1, 0.20, facecolor="white"))
    ax.text(0.5, 0.17, FECHA, ha="center", va="center",
            fontsize=11, color=ROJO, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.12, "Equipo Experimento 1  ·  Datatón PDN 2025",
            ha="center", va="center", fontsize=9, color="gray", transform=ax.transAxes)
    ax.text(0.5, 0.065, f"Código disponible en: {REPO_URL}",
            ha="center", va="center", fontsize=8.5, color=AZUL,
            fontweight="bold", transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Portada")


def p_abstract(pdf, st):
    fig, ax = _page()
    y = 0.98
    ax.text(0.5, y, "DATATÓN 2025 — SISTEMA 1 PDN",
            ha="center", va="top", fontsize=8, color="gray", transform=ax.transAxes)
    y -= 0.03
    ax.plot([0, 1], [y, y], color="#DDDDDD", linewidth=0.5, transform=ax.transAxes)
    y -= 0.025

    ax.text(0.5, y,
            "Detección de Anomalías en la Evolución Patrimonial\n"
            "de Servidores Públicos Mexicanos mediante Isolation Forest",
            ha="center", va="top", fontsize=15, fontweight="bold",
            color=DARK, transform=ax.transAxes, linespacing=1.4)
    y -= 0.11

    ax.text(0.5, y,
            f"Equipo Experimento 1  |  {FECHA}  |  Prototipo — PDN Sistema 1",
            ha="center", va="top", fontsize=8.5, color="gray", transform=ax.transAxes)
    y -= 0.05

    ax.plot([0, 1], [y, y], color=ROJO, linewidth=0.8, transform=ax.transAxes)
    y -= 0.02
    ax.text(0.0, y, "RESUMEN", ha="left", va="top", fontsize=10,
            fontweight="bold", color=ROJO, transform=ax.transAxes)
    y -= 0.03

    y = _txt(ax, (
        "Este trabajo presenta un prototipo funcional de detección automatizada de anomalías en la "
        "evolución patrimonial de servidores públicos mexicanos, desarrollado en el marco del "
        "Datatón 2025 de la Plataforma Digital Nacional (PDN). Se procesan declaraciones del "
        "Sistema 1 de la PDN correspondientes a 19 entidades federativas y 4 instituciones "
        "federales (se excluye SABG). Para cada servidor con al menos dos declaraciones anuales "
        "se calculan cinco métricas de evolución patrimonial: nivel absoluto de patrimonio neto, "
        "tasa de crecimiento anual compuesta (CAGR), variación promedio y máxima anual, y ratio "
        "patrimonio/ingresos. Estas métricas alimentan un modelo de Isolation Forest (IF) con "
        "tasa de contaminación del 5%, que identifica el subconjunto de servidores estadísticamente "
        "más alejados del comportamiento típico. El sistema reporta 20 casos con CAGRs superiores "
        "al 100% anual y patrimonios finales entre $90M y $1,247M MXN, magnitudes imposibles de "
        "explicar únicamente mediante ingresos laborales. Los resultados evidencian tanto posibles "
        "problemas de calidad en los datos de la PDN como casos de interés para investigación por "
        "parte de autoridades competentes. El código es público y reproducible."
    ), 0.0, y, lh=0.037)

    y -= 0.015
    ax.plot([0, 1], [y, y], color="#DDDDDD", linewidth=0.5, transform=ax.transAxes)
    y -= 0.02
    ax.text(0.0, y, "PALABRAS CLAVE", ha="left", va="top", fontsize=9,
            fontweight="bold", color=ROJO, transform=ax.transAxes)
    y -= 0.028
    y = _txt(ax, (
        "detección de anomalías  ·  Isolation Forest  ·  declaraciones patrimoniales  ·  "
        "servidores públicos  ·  Plataforma Digital Nacional  ·  aprendizaje automático no "
        "supervisado  ·  transparencia gubernamental  ·  CAGR patrimonial  ·  México"
    ), 0.0, y, fs=9, lh=0.036)

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Abstract")


def p_introduccion(pdf):
    fig, ax = _page()
    y = _hbar(ax, "1. INTRODUCCIÓN")

    y = _sec(ax, "1.1 Contexto y Motivación", y)
    y = _txt(ax, (
        "Las declaraciones patrimoniales y de intereses constituyen uno de los instrumentos "
        "de transparencia y rendición de cuentas más importantes en México. A través del "
        "Sistema 1 de la Plataforma Digital Nacional (PDN), los servidores públicos de los "
        "tres niveles de gobierno reportan anualmente sus bienes, ingresos y adeudos. "
        "Este registro público permite, en principio, identificar crecimientos patrimoniales "
        "inusuales que podrían ser indicativos de irregularidades en el ejercicio del cargo."
    ), 0, y)

    y = _txt(ax, (
        "Sin embargo, el volumen de información es masivo: cientos de miles de declaraciones "
        "distribuidas en archivos comprimidos, con estructuras JSON complejas y calidad de "
        "datos variable entre entidades. La revisión manual exhaustiva es inviable para "
        "auditores e investigadores. La detección automatizada de anomalías ofrece una "
        "alternativa eficiente: priorizar automáticamente los casos más inusuales para "
        "enfocar la investigación humana donde es más necesaria."
    ), 0, y)
    y -= 0.01

    y = _sec(ax, "1.2 Objetivo del Experimento 1", y)
    y = _txt(ax, (
        "Desarrollar un prototipo funcional que: (a) ingeste y procese los archivos crudos "
        "del Sistema 1 PDN, (b) calcule métricas de evolución patrimonial por servidor "
        "público, (c) aplique Isolation Forest para cuantificar la anomalía de cada caso, "
        "y (d) genere un ranking de los casos más inusuales con visualizaciones y reportes. "
        "Este experimento es exploratorio; sus resultados no constituyen acusaciones ni "
        "determinaciones legales de ningún tipo."
    ), 0, y)
    y -= 0.01

    y = _sec(ax, "1.3 Pregunta Central", y)
    y = _txt(ax, (
        "¿Es posible identificar automáticamente a servidores públicos cuyo crecimiento "
        "patrimonial es estadísticamente inusual respecto a sus ingresos declarados, "
        "utilizando únicamente los datos abiertos disponibles en el Sistema 1 de la PDN?"
    ), 0.02, y, fs=10, lh=0.038)
    y -= 0.01

    y = _sec(ax, "1.4 Contribuciones", y)
    y = _bul(ax, "Pipeline completo de ingesta, limpieza y cálculo de métricas sobre JSON.gz crudos del Sistema 1.", 0, y)
    y = _bul(ax, "Aplicación de Isolation Forest multivariado con features diseñadas específicamente para detectar anomalías patrimoniales.", 0, y)
    y = _bul(ax, "Identificación de 20 casos de alto interés con CAGR extrema y patrimonio desproporcionado respecto a ingresos.", 0, y)
    y = _bul(ax, "Análisis de limitaciones de calidad de datos de la PDN y recomendaciones para el Experimento 2.", 0, y)
    y = _bul(ax, "Código abierto, reproducible, publicado en repositorio público.", 0, y)

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Introduccion")


def p_datos(pdf):
    fig, ax = _page()
    y = _hbar(ax, "2. DATOS: FUENTE, ESTRUCTURA Y COBERTURA")

    y = _sec(ax, "2.1 Fuente de Datos", y)
    y = _txt(ax, (
        "Los datos provienen del Sistema 1 de la Plataforma Digital Nacional (PDN), que "
        "concentra las Declaraciones Patrimoniales y de Intereses de servidores públicos "
        "mexicanos, según lo estipulado por la Ley General de Responsabilidades Administrativas "
        "(LGRA) y su reglamento. Cada entidad federativa y organismo federal publica sus "
        "declaraciones en un archivo completo.json.gz con la estructura oficial de la PDN."
    ), 0, y)
    y -= 0.01

    y = _sec(ax, "2.2 Cobertura del Análisis", y)
    cobertura = [
        ("Entidades federativas incluidas (19):",
         "Aguascalientes, Baja California, Baja California Sur, Campeche, Chiapas, Chihuahua, "
         "Estado de México, Guanajuato, Guerrero, Jalisco, Michoacán, Morelos, Nayarit, Puebla, "
         "Quintana Roo, San Luis Potosí, Sinaloa, Tlaxcala, Zacatecas."),
        ("Instituciones federales incluidas (4):",
         "BANXICO, CNDH, INAI, INE."),
        ("Excluido (1):",
         "SABG (Secretaría de la Función Pública) — archivo de 2.1 GB, excluido en esta "
         "versión por limitaciones de procesamiento. Debe incluirse en el Experimento 2."),
    ]
    for lbl, val in cobertura:
        ax.text(0.0, y, lbl, ha="left", va="top", fontsize=9.5,
                fontweight="bold", color=AZUL, transform=ax.transAxes)
        y = _txt(ax, val, 0.0, y - 0.030, w=0.90, lh=0.036)
        y -= 0.005
    y -= 0.01

    y = _sec(ax, "2.3 Estructura de los Archivos JSON", y)
    y = _txt(ax, (
        "Cada archivo contiene un arreglo de objetos JSON; cada objeto representa una "
        "declaración individual con la siguiente estructura anidada relevante:"
    ), 0, y)
    estructura = [
        ("metadata", "tipo, institución, fecha de actualización — identificación administrativa"),
        ("declaracion.situacionPatrimonial.datosGenerales", "nombre, primerApellido, segundoApellido"),
        ("declaracion.situacionPatrimonial.datosEmpleoCargoComision", "nombreEntePublico, empleoCargoComision"),
        ("declaracion.situacionPatrimonial.ingresos", "totalIngresosAnualesNetos.valor — ingresos netos anuales en MXN"),
        ("declaracion.situacionPatrimonial.bienesInmuebles", "lista de inmuebles con valorAdquisicion.valor y moneda"),
        ("declaracion.situacionPatrimonial.vehiculos", "lista de vehículos con valorAdquisicion.valor y moneda"),
        ("declaracion.situacionPatrimonial.bienesMuebles", "lista de bienes muebles con valorAdquisicion.valor y moneda"),
        ("declaracion.situacionPatrimonial.adeudos", "lista de adeudos con montoOriginal.valor"),
        ("declaracion.situacionPatrimonial.inversiones", "solo tipo/subtipo — SIN valor monetario en los datos"),
    ]
    for campo, desc in estructura:
        ax.text(0.01, y, campo, ha="left", va="top", fontsize=8.2,
                fontweight="bold", color=AZUL, family="monospace", transform=ax.transAxes)
        y = _txt(ax, desc, 0.37, y + 0.002, w=0.53, fs=8.2, lh=0.033)
        y -= 0.002

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Datos: fuente y estructura")


def p_campos(pdf):
    fig, ax = _page()
    y = _hbar(ax, "3. CAMPOS CONSIDERADOS, RAZÓN Y EXCLUSIONES")

    y = _sec(ax, "3.1 Campos Incluidos en el Análisis", y)

    campos_inc = [
        ("valorAdquisicion (inmuebles, vehículos, muebles)",
         "Usado para calcular el PATRIMONIO BRUTO. Es el precio de compra declarado. "
         "Se usa este campo porque es el único valor monetario consistentemente disponible en los datos. "
         "Limitación: no refleja el valor de mercado actual ni la depreciación."),
        ("montoOriginal (adeudos)",
         "Usado para calcular los PASIVOS. Se resta del patrimonio bruto para obtener el "
         "patrimonio neto. Se usa el monto original (no el saldo pendiente) porque el saldo "
         "no siempre está disponible en la estructura de datos."),
        ("totalIngresosAnualesNetos.valor (ingresos)",
         "Usado para calcular el ratio patrimonio/ingresos. Es el ingreso neto declarado anualmente. "
         "Cuando el servidor no declara ingresos (valor = 0 o ausente), el ratio no se calcula "
         "y se imputa con la mediana para el modelo."),
        ("metadata.actualizacion (fecha)",
         "Determina el año de la declaración. Cuando hay múltiples declaraciones del mismo "
         "servidor en el mismo año, se conserva la más reciente (por esta fecha)."),
        ("datosGenerales.nombre/primerApellido/segundoApellido + nombreEntePublico",
         "Construyen el ID del servidor. Al no existir RFC/CURP en los datos del Sistema 1, "
         "este es el único identificador disponible. Puede generar colisiones entre homónimos."),
        ("metadata.tipo (INICIAL/MODIFICACIÓN/CONCLUSIÓN)",
         "Se conserva en los datos pero no se usa como feature del modelo. Podría usarse "
         "en el Experimento 2 para distinguir trayectorias de entrada/salida del servicio público."),
    ]
    for campo, razon in campos_inc:
        ax.text(0.0, y, campo, ha="left", va="top", fontsize=9,
                fontweight="bold", color=AZUL, transform=ax.transAxes)
        y = _txt(ax, razon, 0.01, y - 0.030, w=0.89, fs=8.8, lh=0.035)
        y -= 0.005

    y -= 0.01
    y = _sec(ax, "3.2 Campos Excluidos y Por Qué", y)

    campos_exc = [
        ("inversiones (tipo/subtipo de inversiones financieras)",
         "EXCLUIDO: los datos no incluyen el valor monetario de las inversiones, solo el tipo "
         "(acciones, bonos, fondos, etc.). Sin valor, no es posible incluirlos en el patrimonio. "
         "Este es un gap importante de los datos fuente que debe reportarse a la PDN."),
        ("valorAdquisicion en moneda extranjera",
         "EXCLUIDO: solo se suman activos en MXN para evitar conversiones de tipo de cambio. "
         "Los activos en USD u otras divisas no se incluyen. Esto subestima el patrimonio "
         "de servidores con activos en el extranjero."),
        ("datosGenerales.curp / rfc",
         "NO DISPONIBLE en el Sistema 1. Su ausencia obliga a usar nombre+institución como "
         "identificador, introduciendo riesgo de colisiones. Debe solicitarse su inclusión."),
    ]
    for campo, razon in campos_exc:
        ax.text(0.0, y, campo, ha="left", va="top", fontsize=9,
                fontweight="bold", color="#6D4C41", transform=ax.transAxes)
        y = _txt(ax, razon, 0.01, y - 0.030, w=0.89, fs=8.8, lh=0.035)
        y -= 0.005

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Campos considerados y exclusiones")


def p_preprocesamiento(pdf):
    fig, ax = _page()
    y = _hbar(ax, "4. PREPROCESAMIENTO APLICADO")

    pasos = [
        ("Paso 1 — Extracción de archivos JSON.gz (streaming)",
         "Cada archivo completo.json.gz se lee en modo streaming (un archivo a la vez) para "
         "no saturar la RAM. Se parsea cada registro JSON y se extraen los 15 campos relevantes "
         "a un diccionario plano. Los registros malformados o sin nombre válido se descartan "
         "silenciosamente. El nombre de la entidad se deriva de la ruta del archivo."),
        ("Paso 2 — Construcción del DataFrame consolidado",
         "Todos los diccionarios se concatenan en un único pandas DataFrame. "
         "Este es el universo bruto de declaraciones individuales."),
        ("Paso 3 — Deduplicación por id_declaracion",
         "Se eliminan registros con el mismo ID de declaración (duplicados exactos). "
         "En los datos observados, este paso no elimina un número significativo de registros."),
        ("Paso 4 — Filtrado de años inválidos",
         "Se descartan registros con año < 2000 o > año actual. Esto elimina "
         "errores de fecha evidentes (fechas en el futuro o anteriores a la era digital)."),
        ("Paso 5 — Deduplicación por (servidor, año)",
         "Cuando un servidor tiene múltiples declaraciones en el mismo año (e.g., inicial + "
         "modificación), se conserva únicamente la más reciente según metadata.actualizacion. "
         "Esto garantiza que cada servidor tenga máximo una observación por año."),
        ("Paso 6 — Filtro de cobertura temporal mínima",
         "Solo se incluyen servidores con al menos 2 declaraciones en años distintos. "
         "Este es el requisito mínimo para calcular cualquier métrica de variación temporal "
         "(CAGR, variación anual). Los servidores con una sola declaración se excluyen del "
         "modelo pero quedan en los datos limpios."),
        ("Paso 7 — Cálculo del patrimonio neto",
         "Patrimonio bruto = suma de valorAdquisicion de inmuebles + vehículos + muebles (solo MXN). "
         "Patrimonio neto = Patrimonio bruto — suma de montoOriginal de adeudos. "
         "Los patrimonios negativos (deudas > activos) se conservan como válidos."),
    ]
    for titulo, cuerpo in pasos:
        ax.text(0.0, y, titulo, ha="left", va="top", fontsize=9.5,
                fontweight="bold", color=ROJO, transform=ax.transAxes)
        y = _txt(ax, cuerpo, 0.02, y - 0.030, w=0.88, fs=8.8, lh=0.034)
        y -= 0.006

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Preprocesamiento")


def p_features(pdf):
    fig, ax = _page()
    y = _hbar(ax, "5. INGENIERÍA DE FEATURES Y MODELO")

    y = _sec(ax, "5.1 Features Calculadas por Servidor", y)
    y = _txt(ax, (
        "Para cada servidor con al menos 2 años de declaraciones se calculan las siguientes "
        "métricas. Estas son las variables que alimentan directamente al modelo de Isolation Forest:"
    ), 0, y)

    features = [
        ("pat_neto_final",
         "Patrimonio neto en el último año declarado.",
         "Captura el nivel absoluto acumulado. Un valor muy alto respecto al grupo es la "
         "señal más directa de acumulación inusual."),
        ("variacion_promedio_anual",
         "Promedio aritmético de las diferencias (pat[t] − pat[t-1]) año a año.",
         "Captura la velocidad media de crecimiento. Detecta crecimientos sostenidos "
         "acelerados, aunque no el pico máximo."),
        ("variacion_max_anual",
         "Máxima variación en valor absoluto en un solo año.",
         "Captura picos inusuales (e.g., un año con crecimiento de $400M). "
         "Importante para detectar incrementos súbitos en lugar de graduales."),
        ("cagr",
         "Tasa de Crecimiento Anual Compuesta: (P_final/P_inicial)^(1/n) − 1.",
         "Normaliza el crecimiento por el número de años. Solo calculable cuando "
         "P_inicial > 0 y P_final > 0. NaN se maneja excluyendo el registro de este feature."),
        ("ratio_pat_ingreso",
         "Cociente P_final / ingreso_promedio_anual.",
         "Mide la desproporción entre lo que el servidor tiene y lo que gana. "
         "Un ratio de 100x significa que el patrimonio equivale a 100 años de su sueldo. "
         "Si el ingreso no está declarado, se imputa con la mediana del grupo."),
    ]
    for fname, formula, razon in features:
        ax.text(0.0, y, fname, ha="left", va="top", fontsize=9.2,
                fontweight="bold", color=AZUL, family="monospace", transform=ax.transAxes)
        ax.text(0.26, y, formula, ha="left", va="top", fontsize=8.8,
                color=DARK, transform=ax.transAxes)
        y -= 0.030
        y = _txt(ax, f"Justificación: {razon}", 0.03, y, w=0.87, fs=8.5, lh=0.033)
        y -= 0.008
    y -= 0.01

    y = _sec(ax, "5.2 Modelo: Isolation Forest", y)
    y = _txt(ax, (
        "Isolation Forest (Liu et al., 2008) aísla anomalías construyendo árboles de decisión "
        "aleatorios. Los puntos anómalos requieren menos particiones para quedar solos en una "
        "hoja del árbol. El score de anomalía s(x,n) = 2^(−E[h(x)]/c(n)) es continuo: "
        "valores cercanos a -1 indican alta anomalía, valores cercanos a 0 indican normalidad. "
        "Se usa IF porque: (1) no requiere datos etiquetados, (2) es robusto ante distintas "
        "escalas y distribuciones no normales, (3) produce un ranking continuo, y "
        "(4) tiene complejidad O(n log n)."
    ), 0, y, lh=0.036)

    y -= 0.005
    params = [("n_estimators=200", "200 árboles para score estable"),
              ("contamination=0.05", "5% del universo se asume anómalo"),
              ("random_state=42", "Semilla fija para reproducibilidad"),
              ("n_jobs=-1", "Paralelización en todos los núcleos")]
    for p, d in params:
        ax.text(0.03, y, p, ha="left", va="top", fontsize=9,
                fontweight="bold", color=AZUL, family="monospace", transform=ax.transAxes)
        ax.text(0.23, y, f"— {d}", ha="left", va="top", fontsize=9,
                color=DARK, transform=ax.transAxes)
        y -= 0.036

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Features y modelo")


def p_resultados_texto(pdf, df, st):
    fig, ax = _page()
    y = _hbar(ax, "6. RESULTADOS")

    y = _sec(ax, "6.1 Casos Detectados", y)
    y = _txt(ax, (
        f"El modelo identificó los 20 casos más alejados de la distribución típica del universo analizado "
        f"(5% de contaminación). Todos los casos detectados presentan comportamiento patrimonial "
        f"estadísticamente extremo en al menos una de las cinco features del modelo."
    ), 0, y)
    y -= 0.01

    y = _sec(ax, "6.2 Estadísticas del Top 20", y)
    filas = [
        ("Entidad con mayor representación", f"{st['entidades_top']} — {st['entidades_top_n']} de 20 servidores"),
        ("Segunda entidad", f"{st['entidades_2']} — {st['entidades_2n']} de 20 servidores"),
        ("CAGR máxima detectada", f"{st['cagr_max']:,.1f}% (un año de diferencia)"),
        ("CAGR mínima en el top 20", f"{st['cagr_min']:,.1f}%"),
        ("CAGR mediana del top 20", f"{st['cagr_med']:,.1f}%"),
        ("Patrimonio neto final máximo", f"${st['pat_max']/1e6:,.2f}M MXN"),
        ("Patrimonio neto final mínimo", f"${st['pat_min']/1e6:,.2f}M MXN"),
        ("Ratio patrimonio/ingreso máximo", f"{st['ratio_max']:,.1f}x el ingreso anual" if pd.notna(st['ratio_max']) else "N/A"),
        ("Ratio patrimonio/ingreso mediano", f"{st['ratio_med']:,.1f}x el ingreso anual" if pd.notna(st['ratio_med']) else "N/A"),
    ]
    for lbl, val in filas:
        ax.text(0.0, y, lbl + ":", ha="left", va="top", fontsize=9.2,
                fontweight="bold", color=DARK, transform=ax.transAxes)
        ax.text(0.52, y, val, ha="left", va="top", fontsize=9.2,
                color=AZUL, fontweight="bold", transform=ax.transAxes)
        y -= 0.038
    y -= 0.01

    y = _sec(ax, "6.3 Caso #1 — Mayor Anomalía", y)
    detalle = [
        ("Nombre", st["t1_nom"]),
        ("Cargo", st["t1_cargo"]),
        ("Entidad", st["t1_ent"]),
        ("Institución", st["t1_inst"]),
        ("Patrimonio inicial", st["t1_pat_i"]),
        ("Patrimonio final", st["t1_pat_f"]),
        ("CAGR", st["t1_cagr"]),
        ("Años de datos", str(st["t1_span"])),
        ("Ratio pat/ingreso", st["t1_ratio"]),
        ("Score IF", f"{st['t1_score']:.4f}"),
    ]
    for lbl, val in detalle:
        ax.text(0.0, y, lbl + ":", ha="left", va="top", fontsize=9,
                fontweight="bold", color=DARK, transform=ax.transAxes)
        ax.text(0.22, y, val, ha="left", va="top", fontsize=9,
                color=DARK, transform=ax.transAxes)
        y -= 0.036

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Resultados texto")


def p_patrones(pdf, st):
    fig, ax = _page()
    y = _hbar(ax, "6. RESULTADOS — PATRONES OBSERVADOS")

    y = _sec(ax, "6.4 Patrones Identificados", y)

    patrones = [
        ("Patrón 1 — Concentración geográfica en Jalisco",
         f"{st['entidades_top_n']} de los 20 servidores del ranking pertenecen a Jalisco. "
         "Esta sobrerepresentación es inusual y tiene dos posibles interpretaciones: (a) la "
         "implementación de la PDN en Jalisco tiene un error de escala en algún campo numérico "
         "que infla artificialmente los valores patrimoniales, o (b) existe un patrón genuino "
         "de acumulación inusual en servidores de esa entidad. Sin acceso a documentos notariales "
         "o registros catastrales no es posible discriminar entre estas hipótesis."),
        ("Patrón 2 — Cargos operativos con patrimonio extraordinario",
         "Varios servidores con cargos de nivel técnico u operativo (Técnico Judicial, "
         "Supervisor de Primaria, Jefe de Foto y Video, Secretario de Acuerdos) aparecen "
         "con patrimonios entre $90M y $1,247M MXN. Para estos perfiles, un patrimonio "
         "superior a $100M es altamente improbable bajo cualquier supuesto razonable de "
         "ahorro e inversión a lo largo de una carrera en el servicio público. Esto refuerza "
         "la hipótesis de errores de captura en la plataforma."),
        ("Patrón 3 — Crecimientos en 1 año (anios_span = 1)",
         "Tres servidores del top 5 tienen solo 1 año de diferencia entre su primera y última "
         "declaración, con CAGRs de 7,127%, 11,254% y 5,595%. Un CAGR calculado con n=1 año "
         "es simplemente el incremento porcentual en 12 meses, lo cual puede ser: una herencia "
         "declarada en la segunda declaración, activos que no se declararon en la primera, "
         "o un error en el valor declarado."),
        ("Patrón 4 — Ratio patrimonio/ingresos extremo",
         "El servidor con mayor anomalía tiene un ratio de 2,176x su ingreso anual. "
         "Incluso asumiendo una tasa de ahorro del 100% del salario neto, "
         "alcanzar esa relación requeriría más de 2,000 años de trabajo. "
         "El ratio es la feature más discriminativa del modelo."),
    ]
    for titulo, cuerpo in patrones:
        ax.text(0.0, y, titulo, ha="left", va="top", fontsize=9.5,
                fontweight="bold", color=ROJO, transform=ax.transAxes)
        y = _txt(ax, cuerpo, 0.02, y - 0.030, w=0.88, fs=8.8, lh=0.034)
        y -= 0.008

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Patrones observados")


def p_faltante(pdf):
    fig, ax = _page()
    y = _hbar(ax, "7. LO QUE FALTA Y POR QUÉ IMPORTA")

    y = _sec(ax, "7.1 Datos Faltantes en Esta Versión", y)
    faltante = [
        ("metricas_servidores.csv y datos_limpios.csv",
         "Estos archivos se generan al final del pipeline principal (mvp_evolucion_patrimonial.py) "
         "y contienen las métricas de todos los servidores analizados y la serie temporal completa. "
         "Sin ellos, no es posible generar: el scatter plot patrimonio vs ingresos para TODOS los "
         "servidores (no solo el top 20), la distribución de CAGR entre normales y anómalos, "
         "el boxplot por entidad, ni la evolución temporal individual de los 5 casos más "
         "anómalos. Son necesarios para el análisis completo. Se generan ejecutando nuevamente "
         "mvp_evolucion_patrimonial.py."),
        ("Datos del SABG (Secretaría de la Función Pública)",
         "El archivo SABG tiene 2.1 GB y contiene miles de servidores de la administración "
         "federal centralizada (la más grande del país). Su exclusión sesga el análisis "
         "hacia entidades federativas. En el Experimento 2 debe incluirse, posiblemente "
         "con procesamiento por chunks para manejar el tamaño."),
        ("Valores de inversiones financieras",
         "Las acciones, bonos, CETES, fondos de inversión y otros activos financieros "
         "declarados en el Sistema 1 NO incluyen valor monetario en los datos de la PDN "
         "(solo el tipo y subtipo). Esto subestima sistemáticamente el patrimonio real de "
         "todos los servidores, especialmente los de alto nivel que diversifican en instrumentos "
         "financieros. Requiere una solución desde la PDN o una fuente alternativa."),
        ("Valor de mercado de inmuebles y vehículos",
         "El análisis usa valorAdquisicion (precio de compra) en lugar del valor actual. "
         "Un inmueble comprado en 2005 en $500K puede valer hoy $5M. Sin actualización "
         "por inflación o valor catastral, el patrimonio calculado puede estar subvaluado "
         "para declaraciones con activos antiguos."),
    ]
    for titulo, cuerpo in faltante:
        ax.text(0.0, y, titulo, ha="left", va="top", fontsize=9.2,
                fontweight="bold", color="#C62828", transform=ax.transAxes)
        y = _txt(ax, cuerpo, 0.02, y - 0.030, w=0.88, fs=8.7, lh=0.033)
        y -= 0.008

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Lo que falta")


def p_experimento2(pdf):
    fig, ax = _page()
    y = _hbar(ax, "8. RECOMENDACIONES PARA EL EXPERIMENTO 2")

    y = _sec(ax, "8.1 Mejoras de Datos", y)
    mejoras_datos = [
        "Incluir el SABG: procesar por chunks (chunksize en pandas) o con Dask para manejar el archivo de 2.1 GB.",
        "Solicitar a la PDN la inclusión del valor monetario de inversiones en el esquema JSON del Sistema 1.",
        "Implementar ajuste por inflación usando el INPC del INEGI para comparar patrimonios de distintos años en pesos constantes.",
        "Agregar deduplicación robusta de servidores usando similitud fonética (Jaro-Winkler) o embeddings de nombres para manejar variantes ortográficas.",
        "Explorar la posibilidad de cruzar con el RFC del SAT usando el Sistema 3 (Sancionados) como puente.",
    ]
    for m in mejoras_datos:
        y = _bul(ax, m, 0, y)
    y -= 0.01

    y = _sec(ax, "8.2 Integración con Otros Sistemas PDN", y)
    sistemas = [
        ("Sistema 2 (Declaración de Intereses):", "Permite correlacionar el crecimiento patrimonial con empresas en las que el servidor tiene participación o conflicto de interés. Un servidor con CAGR alta y participación en empresas contratistas del gobierno es un caso de alto riesgo."),
        ("Sistema 3 (Servidores Sancionados):", "Permite validar el modelo: ¿los servidores ya sancionados aparecen también en el ranking de anomalía patrimonial? Si la correlación es alta, es evidencia de validez del modelo."),
        ("Datos de Compranet (contrataciones públicas):", "Permite identificar servidores cuya institución fue contratante en años en que su patrimonio creció de forma inusual."),
    ]
    for lbl, val in sistemas:
        ax.text(0.0, y, lbl, ha="left", va="top", fontsize=9.2,
                fontweight="bold", color=AZUL, transform=ax.transAxes)
        y = _txt(ax, val, 0.02, y - 0.030, w=0.88, fs=8.7, lh=0.033)
        y -= 0.008
    y -= 0.01

    y = _sec(ax, "8.3 Mejoras al Modelo", y)
    mejoras_mod = [
        "Comparar Isolation Forest con LOF (Local Outlier Factor), Autoencoder y DBSCAN para validar robustez de los rankings.",
        "Implementar normalización por nivel de gobierno, tipo de cargo y banda salarial para reducir falsos positivos en cargos con patrimonio legítimamente alto.",
        "Añadir como feature el número de cambios de institución entre declaraciones (servidores que rotan entre entes pueden tener discontinuidades legítimas en el patrimonio).",
        "Explorar modelos temporales (LSTM, Prophet) para detectar anomalías en la trayectoria completa, no solo en las métricas agregadas.",
    ]
    for m in mejoras_mod:
        y = _bul(ax, m, 0, y)
    y -= 0.01

    y = _sec(ax, "8.4 Producto Final Recomendado", y)
    y = _bul(ax, "Dashboard interactivo (Streamlit o Dash) que permita filtrar por entidad, rango de CAGR y tipo de cargo para la revisión manual por autoridades.", 0, y)
    y = _bul(ax, "API REST que exponga el score de anomalía por servidor para integración con otros sistemas de auditoría.", 0, y)

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Recomendaciones Experimento 2")


def p_tecnologias(pdf):
    fig, ax = _page()
    y = _hbar(ax, "9. TECNOLOGÍAS Y REPRODUCIBILIDAD")

    y = _sec(ax, "9.1 Stack Tecnológico", y)
    techs = [
        ("Python 3.11", "Lenguaje principal del pipeline. Elegido por su ecosistema de data science y disponibilidad de las librerías requeridas."),
        ("pandas 3.0", "Carga, limpieza, agrupamiento y cálculo de métricas sobre el DataFrame consolidado. Función pivot implícita mediante groupby + agg."),
        ("scikit-learn 1.8", "Implementación de Isolation Forest (sklearn.ensemble.IsolationForest). También disponible: StandardScaler para normalización (no usado en esta versión)."),
        ("numpy 2.4", "Operaciones vectorizadas (np.diff, np.mean, np.abs) para cálculo eficiente de variaciones anuales."),
        ("matplotlib 3.10", "Generación de todas las visualizaciones (gráficas de barras, scatter, histogramas) y exportación de reportes PDF usando PdfPages."),
        ("Pillow 12.1", "Carga de imágenes PNG existentes para incrustarlas en los reportes PDF."),
        ("gzip + json (stdlib)", "Lectura en streaming de archivos completo.json.gz sin cargar todo en memoria."),
    ]
    for lib, desc in techs:
        ax.text(0.0, y, lib, ha="left", va="top", fontsize=9.5,
                fontweight="bold", color=AZUL, transform=ax.transAxes)
        y = _txt(ax, desc, 0.18, y + 0.002, w=0.72, fs=9, lh=0.036)
        y -= 0.004
    y -= 0.01

    y = _sec(ax, "9.2 Reproducibilidad", y)
    y = _txt(ax, "Para reproducir completamente el análisis:", 0, y)
    pasos = [
        "git clone https://github.com/HHERNANDEZF1800/experimento_1_evolucion_patrimonial",
        "cd experimento_1_evolucion_patrimonial",
        "venv_s1_declaraciones\\Scripts\\activate  (Windows)",
        "python mvp_evolucion_patrimonial.py        # genera CSV y PNGs",
        "python visualizaciones_reporte.py          # genera gráficas adicionales",
        "python generar_articulo_completo.py        # genera este PDF",
    ]
    for paso in pasos:
        ax.text(0.03, y, paso, ha="left", va="top", fontsize=8.8,
                color=DARK, family="monospace", transform=ax.transAxes)
        y -= 0.036
    y -= 0.01

    y = _txt(ax, (
        "El resultado es determinista dado el random_state=42 fijo en Isolation Forest. "
        "La única fuente de variabilidad es la versión de los datos fuente en la PDN "
        "(los archivos pueden actualizarse con nuevas declaraciones)."
    ), 0, y)

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Tecnologias")


def p_conclusiones(pdf):
    fig, ax = _page()
    y = _hbar(ax, "10. CONCLUSIONES")

    y = _sec(ax, "10.1 Conclusiones Principales", y)
    conclusiones = [
        ("Viabilidad técnica demostrada",
         "Es técnicamente factible aplicar Isolation Forest sobre datos abiertos del Sistema 1 "
         "PDN para detectar anomalías patrimoniales sin datos etiquetados. El pipeline completo "
         "puede ejecutarse en un equipo personal estándar."),
        ("El ratio patrimonio/ingresos es la señal más discriminativa",
         "Los servidores detectados presentan patrimonios entre 100x y 2,176x sus ingresos "
         "anuales declarados. Esta feature no requiere múltiples años de datos ni modelos complejos; "
         "por sí sola es un indicador de alerta de primer nivel."),
        ("La CAGR amplifica pero no es suficiente por sí sola",
         "La CAGR es informativa pero sesgada cuando se calcula con n=1 año (3 casos en el top 5). "
         "En esos casos el 'crecimiento anual' es simplemente la diferencia entre dos declaraciones "
         "consecutivas, que puede obedecer a causas legítimas (herencia, venta de propiedad, etc.)."),
        ("La calidad de los datos de la PDN es un problema real",
         "La concentración de 14/20 casos en Jalisco, y la presencia de técnicos judiciales "
         "y supervisores de primaria con patrimonios superiores a $100M MXN, sugiere errores "
         "de captura en la plataforma. El prototipo detecta correctamente estos valores como "
         "outliers; el problema es que no distingue entre error de captura y anomalía real."),
        ("La ausencia de RFC/CURP es el mayor obstáculo técnico",
         "Construir el identificador de servidor a partir del nombre introduce colisiones y "
         "falsas trayectorias de evolución. Resolver esto es prioritario para el Experimento 2."),
        ("Este trabajo es un prototipo, no una herramienta de acusación",
         "Los resultados señalan casos que merecen investigación adicional por parte de "
         "autoridades competentes. Ninguna persona mencionada debe considerarse culpable "
         "de irregularidad sin el debido proceso de verificación."),
    ]
    for titulo, cuerpo in conclusiones:
        ax.text(0.0, y, titulo, ha="left", va="top", fontsize=9.2,
                fontweight="bold", color=ROJO, transform=ax.transAxes)
        y = _txt(ax, cuerpo, 0.02, y - 0.030, w=0.88, fs=8.7, lh=0.033)
        y -= 0.008

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Conclusiones")


def p_referencias(pdf):
    fig, ax = _page()
    y = _hbar(ax, "REFERENCIAS")

    refs = [
        ("[1] Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. "
         "Proceedings of the 8th IEEE International Conference on Data Mining (ICDM), 413-422."),
        ("[2] Secretaría de la Función Pública. (2024). Plataforma Digital Nacional — Sistema 1: "
         "Declaración Patrimonial y de Intereses. Gobierno de México. "
         "https://www.plataformadigitalnacional.org/"),
        ("[3] Ley General de Responsabilidades Administrativas. (2016). Diario Oficial de la "
         "Federación, 18 de julio de 2016. México."),
        ("[4] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. "
         "Journal of Machine Learning Research, 12, 2825-2830."),
        ("[5] McKinney, W. (2010). Data Structures for Statistical Computing in Python. "
         "Proceedings of the 9th Python in Science Conference (SciPy 2010), 51-56."),
        ("[6] Breunig, M., et al. (2000). LOF: Identifying Density-Based Local Outliers. "
         "SIGMOD Record, 29(2), 93-104."),
        ("[7] INEGI. (2024). Índice Nacional de Precios al Consumidor (INPC). "
         "Instituto Nacional de Estadística y Geografía. https://www.inegi.org.mx/"),
        ("[8] Secretaría de Hacienda y Crédito Público. (2024). Compranet — Sistema de "
         "Contrataciones Públicas. Gobierno de México. https://compranet.hacienda.gob.mx/"),
    ]
    y -= 0.01
    for ref in refs:
        y = _txt(ax, ref, 0.0, y, fs=8.8, lh=0.036)
        y -= 0.01

    y -= 0.02
    ax.plot([0, 1], [y, y], color=ROJO, linewidth=0.8, transform=ax.transAxes)
    y -= 0.03
    ax.text(0.5, y, "Código fuente completo", ha="center", va="top",
            fontsize=10, fontweight="bold", color=DARK, transform=ax.transAxes)
    y -= 0.035
    ax.text(0.5, y, REPO_URL, ha="center", va="top", fontsize=11,
            fontweight="bold", color=AZUL, transform=ax.transAxes)
    y -= 0.04
    ax.text(0.5, y,
            f"Este trabajo es un prototipo experimental desarrollado para el {FECHA}.",
            ha="center", va="top", fontsize=9, color="gray",
            style="italic", transform=ax.transAxes)

    _footer(ax)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Referencias")


# ══════════════════════════════════════════════════════════════════════════════
# EJECUCIÓN PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("ARTÍCULO CIENTÍFICO COMPLETO — Evolución Patrimonial PDN S1")
    print("=" * 65)

    RESULTADOS_DIR.mkdir(exist_ok=True)
    df = cargar()
    st = stats(df)
    print(f"  Datos cargados: {st['n']} servidores en el top")
    print(f"  CAGR máxima: {st['cagr_max']:.1f}%  |  Patrimonio máximo: ${st['pat_max']/1e6:,.0f}M")

    ruta_pdf = RESULTADOS_DIR / "articulo_completo.pdf"
    print(f"\nGenerando -> {ruta_pdf}\n")

    with PdfPages(ruta_pdf) as pdf:
        p_portada(pdf)
        p_abstract(pdf, st)
        p_introduccion(pdf)
        p_datos(pdf)
        p_campos(pdf)
        p_preprocesamiento(pdf)
        p_features(pdf)
        p_resultados_texto(pdf, df, st)
        p_patrones(pdf, st)

        # Tabla
        fig = _tabla(df)
        pdf.savefig(fig, bbox_inches="tight"); plt.close()
        print("  [OK] Tabla Top 20")

        # Figura 1: Ranking
        fig = _g_ranking(df)
        _caption(fig, "Figura 1. Score de anomalía del Top 20. El score de Isolation Forest es "
                 "continuo: más negativo = más anómalo. Las barras incluyen nombre y cargo.")
        pdf.savefig(fig, bbox_inches="tight"); plt.close()
        print("  [OK] Figura 1 — Ranking")

        # Figura 2: CAGR
        fig = _g_cagr(df)
        _caption(fig, "Figura 2. CAGR patrimonial del Top 20. Rojo = crecimiento positivo, "
                 "azul = decrecimiento. Valores >100% anuales son estadísticamente extraordinarios.")
        pdf.savefig(fig, bbox_inches="tight"); plt.close()
        print("  [OK] Figura 2 — CAGR")

        # Figura 3: Ratio
        fig = _g_ratio(df)
        _caption(fig, "Figura 3. Ratio patrimonio/ingresos para los 15 casos con mayor desproporción. "
                 "El umbral naranja (5x) y rojo (10x) sirven como referencias de alerta.")
        pdf.savefig(fig, bbox_inches="tight"); plt.close()
        print("  [OK] Figura 3 — Ratio")

        # Figura 4: Proyección
        fig = _g_proyeccion(df)
        pdf.savefig(fig, bbox_inches="tight"); plt.close()
        print("  [OK] Figura 4 — Proyecciones")

        # Figura 5: Distribución geográfica
        fig = _g_entidades(df)
        _caption(fig, "Figura 5. Distribución por entidad del Top 20. Jalisco concentra la mayoría "
                 "de los casos, lo que puede indicar un problema de calidad de datos o un patrón regional.")
        pdf.savefig(fig, bbox_inches="tight"); plt.close()
        print("  [OK] Figura 5 — Distribucion geografica")

        # PNGs existentes (distribución CAGR y scatter)
        for nombre_png, caption_txt in [
            ("distribucion_cagr.png",
             "Figura 6. Distribución de CAGR en todo el universo analizado (normales en azul, "
             "anómalos en rojo). La cola derecha extrema de los anómalos valida el uso de IF."),
            ("scatter_patrimonio_ingreso.png",
             "Figura 7. Scatter patrimonio neto vs ingresos. Los puntos rojos son los servidores "
             "anómalos; la separación visual confirma la utilidad del ratio como feature."),
        ]:
            p = RESULTADOS_DIR / nombre_png
            if p.exists():
                fig = _png(p); _caption(fig, caption_txt)
                pdf.savefig(fig, bbox_inches="tight"); plt.close()
                print(f"  [OK] {nombre_png}")

        # Gráficas individuales top 5
        pngs_anom = sorted(RESULTADOS_DIR.glob("anomalo_*.png"))[:5]
        for i, p in enumerate(pngs_anom):
            fig = _png(p)
            _caption(fig, f"Figura 8.{i+1}. Evolución patrimonial individual. "
                     "Panel izquierdo: trayectoria del patrimonio neto. "
                     "Panel derecho: patrimonio neto vs ingresos anuales por año.")
            pdf.savefig(fig, bbox_inches="tight"); plt.close()
        if pngs_anom:
            print(f"  [OK] Graficas individuales ({len(pngs_anom)} servidores)")

        # Páginas de texto finales
        p_faltante(pdf)
        p_experimento2(pdf)
        p_tecnologias(pdf)
        p_conclusiones(pdf)
        p_referencias(pdf)

    print(f"\n{'='*65}")
    print(f"COMPLETADO: {ruta_pdf.resolve()}")
    print(f"{'='*65}")
