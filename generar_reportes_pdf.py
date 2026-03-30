# -*- coding: utf-8 -*-
"""
Generador de Reportes PDF — Evolución Patrimonial PDN Sistema 1
================================================================
Genera dos documentos PDF a partir de los resultados del pipeline principal:

  resultados/reporte_ejecutivo.pdf    → Reporte ejecutivo para tomadores de decisión
  resultados/articulo_cientifico.pdf  → Artículo en formato académico/científico

Prerequisito: ejecutar mvp_evolucion_patrimonial.py para generar
  resultados/top_20_anomalos.csv  y  resultados/*.png

Ejecutar:
  python generar_reportes_pdf.py
"""

import sys
import io
import textwrap
from pathlib import Path

# Asegurar que stdout use UTF-8 en Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

# ─── CONFIGURACIÓN ────────────────────────────────────────────────────────────
RESULTADOS_DIR = Path("resultados")
REPO_URL       = "https://github.com/HHERNANDEZF1800/experimento_1_evolucion_patrimonial"
FECHA          = "Marzo 2026"
CONCURSO       = "Datatón 2025 — Plataforma Digital Nacional"
AUTORES        = "Equipo Experimento 1 · PDN Sistema 1"

COLOR_ROJO   = "#C62828"
COLOR_AZUL   = "#1565C0"
COLOR_NARANJA= "#F57F17"
COLOR_FONDO  = "#F5F5F5"
COLOR_DARK   = "#212121"
COLOR_HEADER = "#B71C1C"

plt.rcParams.update({
    "figure.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 10,
})


# ══════════════════════════════════════════════════════════════════════════════
# CARGA Y PREPROCESAMIENTO DE DATOS
# ══════════════════════════════════════════════════════════════════════════════

def _limpiar_monto(v):
    if pd.isna(v) or str(v) == "N/A":
        return np.nan
    s = str(v).replace("$", "").replace(",", "").strip()
    try:
        if s.endswith("M"):
            return float(s[:-1]) * 1e6
        return float(s)
    except ValueError:
        return np.nan


def _limpiar_pct(v):
    if pd.isna(v) or str(v) == "N/A":
        return np.nan
    try:
        return float(str(v).replace("%", "").strip())
    except ValueError:
        return np.nan


def cargar_datos() -> pd.DataFrame:
    ruta = RESULTADOS_DIR / "top_20_anomalos.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No encontré {ruta}. Ejecuta mvp_evolucion_patrimonial.py primero.")
    df = pd.read_csv(ruta, encoding="utf-8-sig")
    for col in ["pat_neto_inicial", "pat_neto_final", "variacion_absoluta",
                "variacion_max_anual", "ingreso_promedio"]:
        if col in df.columns:
            df[col] = df[col].apply(_limpiar_monto)
    df["cagr_num"] = df["cagr"].apply(_limpiar_pct)
    df["ratio_num"] = df["ratio_pat_ingreso"].apply(
        lambda v: float(str(v).replace("x", "").strip())
        if pd.notna(v) and str(v) != "N/A" else np.nan
    )
    return df


def calcular_estadisticas(df: pd.DataFrame) -> dict:
    """Estadísticas descriptivas para insertar en los reportes."""
    n = len(df)
    cagr_vals = df["cagr_num"].dropna()
    pat_vals  = df["pat_neto_final"].dropna()
    top1      = df.iloc[0]
    jalisco   = (df["entidad"] == "Jalisco").sum()
    edomex    = (df["entidad"] == "Edomex").sum()

    return {
        "n_top": n,
        "cagr_max": cagr_vals.max(),
        "cagr_media": cagr_vals.mean(),
        "pat_max": pat_vals.max(),
        "top1_nombre": str(top1["nombre_completo"]),
        "top1_cargo": str(top1["cargo"]),
        "top1_entidad": str(top1["entidad"]),
        "top1_cagr": str(top1["cagr"]),
        "top1_pat_final": str(top1["pat_neto_final"]),
        "top1_pat_inicial": str(top1["pat_neto_inicial"]),
        "top1_score": float(top1["score_anomalia"]),
        "top1_span": int(top1["anios_span"]),
        "jalisco_n": int(jalisco),
        "edomex_n": int(edomex),
    }


# ══════════════════════════════════════════════════════════════════════════════
# UTILIDADES PARA PÁGINAS DE TEXTO
# ══════════════════════════════════════════════════════════════════════════════

def _text_fig(figsize=(8.5, 11)):
    """Crea figura en blanco para página de texto. Devuelve (fig, ax)."""
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.09, 0.07, 0.82, 0.87])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _header_bar(ax, title, y_top=0.98):
    """Dibuja barra de título rojo + texto."""
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, y_top - 0.055), 1.0, 0.065,
        boxstyle="round,pad=0.005",
        facecolor=COLOR_ROJO, edgecolor="none",
        transform=ax.transAxes, clip_on=False,
    ))
    ax.text(0.5, y_top - 0.018, title,
            ha="center", va="top", fontsize=13, fontweight="bold",
            color="white", transform=ax.transAxes)
    return y_top - 0.075


def _section(ax, title, y, fontsize=11):
    """Encabezado de sección con línea de color."""
    ax.text(0.0, y, title, ha="left", va="top", fontsize=fontsize,
            fontweight="bold", color=COLOR_ROJO, transform=ax.transAxes)
    ax.plot([0.0, 1.0], [y - 0.035, y - 0.035],
            color=COLOR_ROJO, linewidth=0.6, transform=ax.transAxes)
    return y - 0.05


def _text(ax, txt, x, y, width=0.90, fontsize=9.5, color=COLOR_DARK,
          weight="normal", lh=0.042):
    """Escribe párrafo con word-wrap. Devuelve y final."""
    chars = int(width * 110)
    for line in textwrap.fill(txt, width=chars).split("\n"):
        ax.text(x, y, line, ha="left", va="top", fontsize=fontsize,
                color=color, fontweight=weight, transform=ax.transAxes)
        y -= lh
    return y - 0.005


def _bullet(ax, txt, x, y, fontsize=9.5):
    return _text(ax, f"  •  {txt}", x, y, fontsize=fontsize)


def _footer(ax, page_num=None):
    """Pie de página con repositorio."""
    ax.text(0.5, -0.04, f"Repositorio: {REPO_URL}",
            ha="center", va="top", fontsize=7, color="gray",
            transform=ax.transAxes)
    ax.plot([0.0, 1.0], [-0.025, -0.025], color="lightgray",
            linewidth=0.5, transform=ax.transAxes)
    if page_num:
        ax.text(0.98, -0.04, str(page_num), ha="right", va="top",
                fontsize=7, color="gray", transform=ax.transAxes)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINAS DE GRÁFICAS (generadas desde CSV + PNGs existentes)
# ══════════════════════════════════════════════════════════════════════════════

def _fig_ranking(df: pd.DataFrame):
    df_p = df.sort_values("score_anomalia").head(20).copy()
    df_p["etiqueta"] = df_p.apply(
        lambda r: f"{str(r['nombre_completo'])[:27]}  |  {str(r['cargo'])[:22]}", axis=1)
    df_p = df_p.sort_values("score_anomalia", ascending=True)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(COLOR_FONDO)
    bars = ax.barh(df_p["etiqueta"], df_p["score_anomalia"],
                   color=COLOR_ROJO, alpha=0.87, edgecolor="none")
    for bar, val in zip(bars, df_p["score_anomalia"]):
        ax.text(val - 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="right", fontsize=6.5, color="white")
    ax.set_title("Top 20 — Score de Anomalía Patrimonial (Isolation Forest)\n"
                 "Score más negativo = comportamiento más inusual",
                 fontsize=10, fontweight="bold", pad=10)
    ax.set_xlabel("Score de Anomalía", fontsize=9)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.invert_yaxis()
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def _fig_cagr(df: pd.DataFrame):
    df_p = df.dropna(subset=["cagr_num"]).sort_values("score_anomalia").head(20).copy()
    df_p["etiqueta"] = df_p["nombre_completo"].str[:30]
    df_p = df_p.sort_values("cagr_num", ascending=False)
    colores = [COLOR_ROJO if v >= 0 else COLOR_AZUL for v in df_p["cagr_num"]]

    fig, ax = plt.subplots(figsize=(8.5, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(COLOR_FONDO)
    ax.barh(df_p["etiqueta"], df_p["cagr_num"], color=colores, alpha=0.85)
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("CAGR Patrimonial — Top 20 Servidores Anómalos\n"
                 "(Tasa de Crecimiento Anual Compuesta del Patrimonio Neto)",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("CAGR (%)", fontsize=9)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax.invert_yaxis()
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p1 = mpatches.Patch(color=COLOR_ROJO, label="Crecimiento positivo")
    p2 = mpatches.Patch(color=COLOR_AZUL, label="Crecimiento negativo")
    ax.legend(handles=[p1, p2], fontsize=8)
    plt.tight_layout()
    return fig


def _fig_proyecciones(df: pd.DataFrame):
    """Proyección extrapolada del patrimonio para los top 5 (3 años adelante)."""
    top5 = df.dropna(subset=["cagr_num"]).sort_values("score_anomalia").head(5).copy()
    fig, axes = plt.subplots(1, 5, figsize=(14, 5.5))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Proyección Patrimonial Extrapolada — Top 5 Servidores Más Anómalos\n"
        "Aplicando la CAGR histórica a 2026–2028  •  Solo ilustrativa, no predictiva",
        fontsize=10.5, fontweight="bold",
    )

    for idx, (ax, (_, row)) in enumerate(zip(axes, top5.iterrows())):
        cagr     = row["cagr_num"] / 100.0
        p_ini    = row["pat_neto_inicial"]
        p_fin    = row["pat_neto_final"]
        yr_ini   = int(row["primer_anio"])
        yr_fin   = int(row["ultimo_anio"])
        n_hist   = yr_fin - yr_ini

        # Serie histórica reconstruida via CAGR
        if n_hist < 1:
            anios_h = [yr_ini, yr_fin]
            pat_h   = [p_ini, p_fin]
        else:
            anios_h = list(range(yr_ini, yr_fin + 1))
            pat_h   = [p_ini * ((1 + cagr) ** i) for i in range(len(anios_h))]

        # Proyección 3 años (capped al 200% del patrimonio final para CAGR extremos)
        cagr_proj = min(cagr, 2.0)  # cap para visualización
        anios_p = list(range(yr_fin, yr_fin + 4))
        pat_p   = [p_fin * ((1 + cagr_proj) ** i) for i in range(4)]

        ax.plot(anios_h, [p / 1e6 for p in pat_h],
                marker="o", color=COLOR_AZUL, linewidth=2, markersize=5, label="Histórico")
        ax.plot(anios_p, [p / 1e6 for p in pat_p],
                marker="s", color=COLOR_ROJO, linewidth=2, linestyle="--",
                markersize=5, label="Proyección")
        ax.axvline(yr_fin, color="gray", linewidth=0.8, linestyle=":")
        ax.fill_between(anios_p, [p / 1e6 for p in pat_p], alpha=0.1, color=COLOR_ROJO)

        nombre_c = str(row["nombre_completo"])[:20]
        cagr_str = f"{row['cagr_num']:.0f}%"
        ax.set_title(f"{nombre_c}\nCAGR: {cagr_str}", fontsize=7.5, fontweight="bold")
        ax.set_xlabel("Año", fontsize=7)
        ax.set_ylabel("Patrimonio (M MXN)", fontsize=6.5)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
        ax.tick_params(labelsize=6.5)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.legend(fontsize=6.5)

    plt.tight_layout()
    return fig


def _fig_from_png(path: Path):
    """Carga un PNG existente como figura de matplotlib."""
    img = np.asarray(Image.open(path))
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 130, h / 130))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")
    return fig


def _tabla_top(df: pd.DataFrame, n=10):
    """Devuelve figura con tabla del top N."""
    top = df.head(n).copy()
    top["Patrimonio Final"] = top["pat_neto_final"].apply(
        lambda x: f"${x/1e6:,.1f}M" if pd.notna(x) else "N/A")
    top["Nombre"] = top["nombre_completo"].str[:28]
    top["Cargo"]  = top["cargo"].str[:22]
    top["Entidad"] = top["entidad"].str[:14]
    cols_show = ["Nombre", "Cargo", "Entidad", "Patrimonio Final", "cagr", "score_anomalia"]
    headers   = ["Nombre", "Cargo", "Entidad", "Pat. Final", "CAGR", "Score IF"]
    data      = top[cols_show].values

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    fig.patch.set_facecolor("white")
    ax.axis("off")
    ax.set_title(f"Top {n} Servidores Públicos con Mayor Anomalía Patrimonial",
                 fontsize=11, fontweight="bold", color=COLOR_DARK, pad=12)

    tbl = ax.table(cellText=data, colLabels=headers, loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    tbl.scale(1, 1.65)

    col_widths = [0.30, 0.22, 0.12, 0.12, 0.10, 0.09]
    for col_idx, cw in enumerate(col_widths):
        for row_idx in range(n + 1):
            tbl[row_idx, col_idx].set_width(cw)

    for col_idx in range(len(headers)):
        cell = tbl[0, col_idx]
        cell.set_facecolor(COLOR_ROJO)
        cell.set_text_props(color="white", fontweight="bold")
    for row_idx in range(1, n + 1):
        bg = "#FFEBEE" if row_idx % 2 == 0 else "white"
        for col_idx in range(len(headers)):
            tbl[row_idx, col_idx].set_facecolor(bg)

    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# REPORTE EJECUTIVO
# ══════════════════════════════════════════════════════════════════════════════

def generar_reporte_ejecutivo(df: pd.DataFrame, stats: dict):
    ruta_pdf = RESULTADOS_DIR / "reporte_ejecutivo.pdf"
    print(f"\nGenerando reporte ejecutivo -> {ruta_pdf}")

    with PdfPages(ruta_pdf) as pdf:
        # ── Página 1: Portada ────────────────────────────────────────────────
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor(COLOR_ROJO)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Banda superior blanca
        ax.add_patch(plt.Rectangle((0, 0.82), 1, 0.18, facecolor="white"))
        ax.text(0.5, 0.91, "DATATÓN 2025 — PLATAFORMA DIGITAL NACIONAL",
                ha="center", va="center", fontsize=11, color=COLOR_ROJO,
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.85, "SISTEMA 1 · DECLARACIONES PATRIMONIALES Y DE INTERESES",
                ha="center", va="center", fontsize=9, color="gray",
                transform=ax.transAxes)

        # Título principal (blanco sobre rojo)
        ax.text(0.5, 0.65, "Detección de Anomalías en",
                ha="center", va="center", fontsize=22, color="white",
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.58, "Evolución Patrimonial de",
                ha="center", va="center", fontsize=22, color="white",
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.51, "Servidores Públicos",
                ha="center", va="center", fontsize=22, color="white",
                fontweight="bold", transform=ax.transAxes)

        # Subtítulo
        ax.add_patch(plt.Rectangle((0.1, 0.42), 0.8, 0.06, facecolor="#B71C1C"))
        ax.text(0.5, 0.45, "REPORTE EJECUTIVO  |  PROTOTIPO",
                ha="center", va="center", fontsize=12, color="white",
                transform=ax.transAxes)

        # Estadísticas rápidas
        stats_box = [
            ("TOP 20", "servidores anómalos\nidentificados"),
            (f"{stats['cagr_max']:.0f}%", "CAGR máxima\ndetectada"),
            (f"${stats['pat_max']/1e6:,.0f}M", "Patrimonio final\nmáximo (MXN)"),
        ]
        for i, (val, lbl) in enumerate(stats_box):
            x = 0.15 + i * 0.30
            ax.add_patch(plt.Rectangle((x, 0.24), 0.20, 0.14, facecolor="white", alpha=0.15,
                                       transform=ax.transAxes))
            ax.text(x + 0.10, 0.345, val, ha="center", va="center",
                    fontsize=16, color="white", fontweight="bold",
                    transform=ax.transAxes)
            ax.text(x + 0.10, 0.275, lbl, ha="center", va="center",
                    fontsize=8, color="#FFCDD2",
                    transform=ax.transAxes)

        # Pie de portada
        ax.add_patch(plt.Rectangle((0, 0), 1, 0.17, facecolor="white"))
        ax.text(0.5, 0.13, FECHA, ha="center", va="center", fontsize=11,
                color=COLOR_ROJO, fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.09, AUTORES, ha="center", va="center", fontsize=9,
                color="gray", transform=ax.transAxes)
        ax.text(0.5, 0.05, f"Repositorio: {REPO_URL}",
                ha="center", va="center", fontsize=8, color=COLOR_AZUL,
                transform=ax.transAxes)

        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Portada")

        # ── Página 2: Resumen Ejecutivo ───────────────────────────────────────
        fig, ax = _text_fig()
        y = _header_bar(ax, "RESUMEN EJECUTIVO")

        y = _section(ax, "Contexto y Objetivo", y)
        y = _text(ax, (
            "El presente prototipo analiza las declaraciones patrimoniales y de intereses "
            "de servidores públicos mexicanos registradas en el Sistema 1 de la Plataforma "
            "Digital Nacional (PDN). El objetivo es identificar de forma automatizada a los "
            "servidores cuya evolución patrimonial resulta estadísticamente inusual respecto "
            "a sus ingresos declarados, utilizando técnicas de aprendizaje automático no supervisado."
        ), 0.0, y)
        y -= 0.01

        y = _section(ax, "Metodología", y)
        y = _bullet(ax, "Fuente de datos: archivos completo.json.gz del Sistema 1 PDN (19 entidades federativas + 4 instituciones federales).", 0.0, y)
        y = _bullet(ax, "Solo se consideran servidores con al menos 2 declaraciones en años distintos.", 0.0, y)
        y = _bullet(ax, "Se calcula para cada servidor: patrimonio neto (inmuebles + vehículos + muebles – adeudos), CAGR, variación máxima anual y ratio patrimonio/ingresos.", 0.0, y)
        y = _bullet(ax, "Isolation Forest (200 estimadores, contaminación 5%) detecta el 5% más atípico del universo analizado.", 0.0, y)
        y -= 0.01

        y = _section(ax, "Principales Hallazgos", y)
        y = _bullet(ax, f"El servidor con mayor anomalía detectada es {stats['top1_nombre']}, "
                    f"{stats['top1_cargo']} ({stats['top1_entidad']}), con un CAGR patrimonial de "
                    f"{stats['top1_cagr']} y un score Isolation Forest de {stats['top1_score']:.4f}.", 0.0, y)
        y = _bullet(ax, f"Del top 20, {stats['jalisco_n']} servidores pertenecen a Jalisco y "
                    f"{stats['edomex_n']} al Estado de México, lo que sugiere posibles problemas "
                    f"de calidad de datos o patrones regionales dignos de investigación adicional.", 0.0, y)
        y = _bullet(ax, f"La CAGR máxima detectada supera el {stats['cagr_max']:,.0f}%, valor que "
                    f"excede cualquier rendimiento financiero ordinario y debe verificarse contra "
                    f"fuentes adicionales (escrituras, registros catastrales, SAT).", 0.0, y)
        y = _bullet(ax, "Varios servidores del sector educativo (Secretaría de Educación de Jalisco) aparecen en el ranking, lo que podría indicar problemas de captura en la plataforma.", 0.0, y)
        y -= 0.01

        y = _section(ax, "Nota sobre la Calidad de los Datos", y)
        y = _text(ax, (
            "Algunos valores patrimoniales son extraordinariamente elevados (superiores a $1,000 millones MXN) "
            "para cargos de nivel operativo o técnico. Esto puede reflejar errores de captura en la PDN, "
            "declaraciones de inmuebles heredados o activos a nombre de terceros, o genuinas anomalías "
            "patrimoniales. El prototipo los detecta correctamente como outliers; la interpretación "
            "final requiere verificación manual y cruce con otras fuentes."
        ), 0.0, y)

        _footer(ax)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Resumen ejecutivo")

        # ── Página 3: Tabla Top 10 ────────────────────────────────────────────
        fig = _tabla_top(df, n=10)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Tabla Top 10")

        # ── Página 4: Ranking por score ────────────────────────────────────────
        fig = _fig_ranking(df)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Gráfica ranking")

        # ── Página 5: CAGR ────────────────────────────────────────────────────
        fig = _fig_cagr(df)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Gráfica CAGR")

        # ── Página 6: Distribución CAGR (PNG existente) ───────────────────────
        png_dist = RESULTADOS_DIR / "distribucion_cagr.png"
        if png_dist.exists():
            fig = _fig_from_png(png_dist)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close()
            print("  ✓ Distribución CAGR")

        # ── Página 7: Scatter (PNG existente) ─────────────────────────────────
        png_scatter = RESULTADOS_DIR / "scatter_patrimonio_ingreso.png"
        if png_scatter.exists():
            fig = _fig_from_png(png_scatter)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close()
            print("  ✓ Scatter patrimonio/ingresos")

        # ── Página 8: Proyecciones ────────────────────────────────────────────
        fig = _fig_proyecciones(df)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Proyecciones")

        # ── Páginas 9-13: Gráficas individuales de los top 5 ──────────────────
        anomalos_pngs = sorted(RESULTADOS_DIR.glob("anomalo_*.png"))
        for png in anomalos_pngs[:5]:
            fig = _fig_from_png(png)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close()
        if anomalos_pngs:
            print(f"  ✓ Gráficas individuales ({min(5, len(anomalos_pngs))} servidores)")

        # ── Página final: Conclusiones ────────────────────────────────────────
        fig, ax = _text_fig()
        y = _header_bar(ax, "CONCLUSIONES Y RECOMENDACIONES")

        y = _section(ax, "Conclusiones del Prototipo", y)
        y = _bullet(ax, (
            "El prototipo demuestra que es técnicamente viable aplicar Isolation Forest "
            "a las declaraciones patrimoniales de la PDN para detectar anomalías de forma automatizada, "
            "sin necesidad de datos etiquetados ni umbrales definidos manualmente."
        ), 0.0, y)
        y = _bullet(ax, (
            "El cruce patrimonio neto vs ingresos declarados es la señal más discriminativa: "
            "los servidores detectados tienen patrimonios entre 100x y 2,000x sus ingresos anuales."
        ), 0.0, y)
        y = _bullet(ax, (
            "La concentración geográfica en Jalisco (14 de 20) puede indicar un problema "
            "de calidad de datos específico de esa entidad, o un patrón genuino. "
            "Requiere validación con la PDN."
        ), 0.0, y)
        y -= 0.01

        y = _section(ax, "Recomendaciones para la Siguiente Versión", y)
        y = _bullet(ax, "Incluir los datos del SABG (Secretaría de la Función Pública) para ampliar la cobertura federal.", 0.0, y)
        y = _bullet(ax, "Cruzar con datos del Registro Público de la Propiedad para validar los valores inmobiliarios declarados.", 0.0, y)
        y = _bullet(ax, "Integrar el Sistema 2 (Conflicto de Intereses) y Sistema 3 (Sancionados) para correlacionar patrones.", 0.0, y)
        y = _bullet(ax, "Implementar normalización por nivel de gobierno y tipo de cargo para reducir falsos positivos.", 0.0, y)
        y = _bullet(ax, "Publicar los resultados en un dashboard interactivo para facilitar la revisión manual por autoridades.", 0.0, y)
        y -= 0.01

        y = _section(ax, "Tecnologías Utilizadas", y)
        techs = [
            ("Python 3.11", "Lenguaje de programación principal"),
            ("pandas 3.0", "Procesamiento y análisis de datos tabulares"),
            ("scikit-learn 1.8", "Isolation Forest para detección de anomalías"),
            ("matplotlib 3.10", "Visualizaciones y generación de PDFs"),
            ("numpy 2.4", "Operaciones numéricas y estadísticas"),
            ("Pillow 12.1", "Procesamiento de imágenes para los reportes"),
        ]
        for lib, desc in techs:
            ax.text(0.02, y, f"  ▪  {lib}", ha="left", va="top", fontsize=9.5,
                    fontweight="bold", color=COLOR_AZUL, transform=ax.transAxes)
            ax.text(0.22, y, f"— {desc}", ha="left", va="top", fontsize=9.5,
                    color=COLOR_DARK, transform=ax.transAxes)
            y -= 0.042

        y -= 0.01
        y = _section(ax, "Repositorio del Código", y)
        ax.text(0.0, y, REPO_URL, ha="left", va="top", fontsize=10,
                color=COLOR_AZUL, fontweight="bold", transform=ax.transAxes)
        y -= 0.05
        y = _text(ax, (
            "El código fuente completo, incluyendo el pipeline de procesamiento, "
            "las visualizaciones y los generadores de reportes, está disponible "
            "públicamente en el repositorio indicado. Este trabajo es un prototipo "
            "desarrollado en el contexto del Datatón 2025 de la PDN."
        ), 0.0, y)

        _footer(ax)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Conclusiones")

    print(f"  → PDF guardado: {ruta_pdf.resolve()}")


# ══════════════════════════════════════════════════════════════════════════════
# ARTÍCULO CIENTÍFICO
# ══════════════════════════════════════════════════════════════════════════════

def generar_articulo_cientifico(df: pd.DataFrame, stats: dict):
    ruta_pdf = RESULTADOS_DIR / "articulo_cientifico.pdf"
    print(f"\nGenerando artículo científico → {ruta_pdf}")
    A4 = (8.27, 11.69)

    with PdfPages(ruta_pdf) as pdf:
        # ── Página 1: Título, Resumen y Palabras Clave ───────────────────────
        fig, ax = _text_fig(figsize=A4)
        y = 0.97

        ax.text(0.5, y, CONCURSO.upper(), ha="center", va="top",
                fontsize=8, color="gray", transform=ax.transAxes)
        y -= 0.03
        ax.plot([0.0, 1.0], [y, y], color="lightgray", linewidth=0.5, transform=ax.transAxes)
        y -= 0.03

        ax.text(0.5, y,
                "Detección de Anomalías en la Evolución Patrimonial\n"
                "de Servidores Públicos Mexicanos mediante\n"
                "Isolation Forest",
                ha="center", va="top", fontsize=16, fontweight="bold",
                color=COLOR_DARK, transform=ax.transAxes, linespacing=1.4)
        y -= 0.13

        ax.text(0.5, y,
                f"{AUTORES}  |  {FECHA}\n"
                f"Sistema 1 — Plataforma Digital Nacional, México",
                ha="center", va="top", fontsize=9, color="gray",
                transform=ax.transAxes)
        y -= 0.07

        ax.plot([0.0, 1.0], [y, y], color=COLOR_ROJO, linewidth=1, transform=ax.transAxes)
        y -= 0.025

        ax.text(0.0, y, "RESUMEN", ha="left", va="top", fontsize=10,
                fontweight="bold", color=COLOR_ROJO, transform=ax.transAxes)
        y -= 0.03
        y = _text(ax, (
            "Este trabajo presenta un prototipo de detección automática de anomalías patrimoniales "
            "en servidores públicos mexicanos, desarrollado en el marco del Datatón 2025 de la "
            "Plataforma Digital Nacional (PDN). Se procesan declaraciones patrimoniales del Sistema 1 "
            "de la PDN correspondientes a 19 entidades federativas e instituciones federales. "
            "Para cada servidor con al menos dos declaraciones anuales se calculan métricas de "
            "evolución patrimonial: tasa de crecimiento anual compuesta (CAGR), variaciones absolutas "
            "y el ratio patrimonio neto / ingresos declarados. Estas métricas se alimentan a un "
            "modelo de Isolation Forest con una tasa de contaminación del 5%, que identifica los "
            "comportamientos más alejados de la distribución típica. El sistema detecta 20 servidores "
            "con características patrimoniales altamente inusuales, con CAGRs superiores al 100% "
            "y patrimonios desproporcionados respecto a sus ingresos. Los resultados evidencian tanto "
            "posibles problemas de calidad en los datos de la PDN como casos de interés para "
            "investigación adicional por parte de autoridades competentes."
        ), 0.0, y, lh=0.038)

        y -= 0.015
        ax.plot([0.0, 1.0], [y, y], color="lightgray", linewidth=0.5, transform=ax.transAxes)
        y -= 0.025

        ax.text(0.0, y, "PALABRAS CLAVE", ha="left", va="top", fontsize=9,
                fontweight="bold", color=COLOR_ROJO, transform=ax.transAxes)
        y -= 0.03
        ax.text(0.0, y,
                "detección de anomalías  ·  Isolation Forest  ·  declaraciones patrimoniales  ·  "
                "servidores públicos  ·  Plataforma Digital Nacional  ·  aprendizaje no supervisado  ·  "
                "integridad pública  ·  CAGR patrimonial",
                ha="left", va="top", fontsize=9, color=COLOR_DARK,
                transform=ax.transAxes, style="italic")

        _footer(ax)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Título y resumen")

        # ── Página 2: Introducción ────────────────────────────────────────────
        fig, ax = _text_fig(figsize=A4)
        y = _header_bar(ax, "1. INTRODUCCIÓN")

        y = _text(ax, (
            "Las declaraciones patrimoniales y de intereses de los servidores públicos constituyen "
            "uno de los instrumentos de transparencia y rendición de cuentas más importantes en "
            "México. A través del Sistema 1 de la Plataforma Digital Nacional (PDN), miles de "
            "funcionarios de los tres niveles de gobierno reportan anualmente sus bienes, ingresos "
            "y posibles conflictos de interés."
        ), 0.0, y, lh=0.038)
        y -= 0.01

        y = _text(ax, (
            "Sin embargo, el volumen de información disponible—cientos de miles de declaraciones "
            "distribuidas en archivos JSON comprimidos—hace inviable una revisión manual exhaustiva. "
            "La detección automatizada de anomalías ofrece una alternativa: identificar de forma "
            "eficiente aquellos casos cuya evolución patrimonial se aleja significativamente del "
            "comportamiento típico, priorizando la investigación humana hacia los casos más relevantes."
        ), 0.0, y, lh=0.038)
        y -= 0.01

        y = _text(ax, (
            "Este trabajo presenta un prototipo funcional que: (1) ingesta y procesa los archivos "
            "crudos del Sistema 1, (2) calcula métricas de evolución patrimonial por servidor, "
            "(3) aplica Isolation Forest para cuantificar la anomalía de cada caso, y (4) genera "
            "un ranking de los casos más inusuales junto con visualizaciones y reportes. "
            "El sistema es un prototipo de investigación, no una herramienta de acusación; "
            "sus resultados deben ser verificados por autoridades competentes antes de cualquier acción."
        ), 0.0, y, lh=0.038)
        y -= 0.02

        y = _section(ax, "1.1 Pregunta de Investigación", y)
        y = _text(ax, (
            "¿Es posible identificar automáticamente a servidores públicos cuya declaración "
            "patrimonial presenta un crecimiento inusualmente elevado en relación con sus ingresos "
            "declarados, utilizando únicamente los datos abiertos disponibles en la PDN?"
        ), 0.0, y, lh=0.038)
        y -= 0.02

        y = _section(ax, "1.2 Contribuciones", y)
        y = _bullet(ax, "Pipeline completo de extracción, limpieza y cálculo de métricas sobre datos crudos del Sistema 1 PDN.", 0.0, y)
        y = _bullet(ax, "Aplicación de Isolation Forest multivariado con features diseñadas para capturar anomalías patrimoniales relevantes.", 0.0, y)
        y = _bullet(ax, "Identificación de 20 casos de alto interés con CAGR patrimonial extremo y patrimonio desproporcionado respecto a ingresos.", 0.0, y)
        y = _bullet(ax, "Código abierto reproducible disponible en repositorio público.", 0.0, y)
        y -= 0.02

        y = _section(ax, "1.3 Alcance y Limitaciones", y)
        y = _text(ax, (
            "El prototipo cubre 19 entidades federativas y 4 instituciones federales del Sistema 1. "
            "Se excluye el archivo SABG (Secretaría de la Función Pública) por su tamaño de 2.1 GB. "
            "El patrimonio se calcula exclusivamente a partir de bienes inmuebles, vehículos y bienes "
            "muebles registrados en MXN; no incluye inversiones (sin valor monetario en los datos fuente) "
            "ni activos en divisas extranjeras. El identificador de servidor se construye a partir del "
            "nombre y la institución, lo que puede generar colisiones entre homónimos."
        ), 0.0, y, lh=0.038)

        _footer(ax)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Introducción")

        # ── Página 3: Datos y Metodología ─────────────────────────────────────
        fig, ax = _text_fig(figsize=A4)
        y = _header_bar(ax, "2. DATOS Y METODOLOGÍA")

        y = _section(ax, "2.1 Fuente de Datos", y)
        y = _text(ax, (
            "Los datos provienen del Sistema 1 de la PDN, que concentra las declaraciones "
            "patrimoniales y de intereses de servidores públicos mexicanos. Cada entidad "
            "y organismo publica sus declaraciones en un archivo completo.json.gz con la "
            "estructura de declaración estipulada por el reglamento de la Ley General de "
            "Responsabilidades Administrativas."
        ), 0.0, y, lh=0.038)
        y = _text(ax, (
            "Cada registro contiene: datos generales del servidor (nombre, cargo, institución), "
            "ingresos netos anuales, inventario de bienes inmuebles con valor de adquisición, "
            "vehículos, bienes muebles y adeudos. Las inversiones financieras se registran por "
            "tipo pero sin valor monetario explícito en la versión actual de los datos."
        ), 0.0, y, lh=0.038)
        y -= 0.02

        y = _section(ax, "2.2 Preprocesamiento", y)
        pasos = [
            ("Extracción:", "Parseo streaming de archivos JSON.gz para no saturar la RAM. Se extraen: id, nombre, cargo, institución, fecha de actualización, bienes por categoría, ingresos y adeudos."),
            ("Limpieza:", "Se eliminan duplicados por id_declaracion; se filtran años fuera del rango 2000-actual. Cuando hay múltiples declaraciones de un mismo servidor en el mismo año, se conserva la más reciente (por fecha de actualización)."),
            ("Cálculo de patrimonio:", "Patrimonio bruto = Σ valorAdquisición (inmuebles + vehículos + muebles, solo MXN). Patrimonio neto = Patrimonio bruto − Σ montoOriginal (adeudos). Los patrimonios negativos se conservan como válidos."),
            ("Filtro de cobertura:", "Solo se incluyen servidores con al menos 2 declaraciones en años distintos, condición mínima para calcular variación temporal."),
        ]
        for lbl, txt in pasos:
            ax.text(0.0, y, lbl, ha="left", va="top", fontsize=9.5,
                    fontweight="bold", color=COLOR_AZUL, transform=ax.transAxes)
            y = _text(ax, txt, 0.14, y + 0.001, width=0.76, lh=0.037)
            y -= 0.005
        y -= 0.01

        y = _section(ax, "2.3 Ingeniería de Features", y)
        features = [
            ("pat_neto_final", "Patrimonio neto en el último año declarado — captura el nivel absoluto acumulado."),
            ("variacion_promedio_anual", "Promedio aritmético de las diferencias anuales de patrimonio neto — captura la velocidad de crecimiento."),
            ("variacion_max_anual", "Máxima variación en valor absoluto observada en un solo año — captura picos inusuales."),
            ("cagr", "Tasa de Crecimiento Anual Compuesta: (P_final/P_inicial)^(1/n) − 1. Solo calculable cuando ambos valores son positivos."),
            ("ratio_pat_ingreso", "Cociente entre patrimonio neto final e ingresos promedio anuales. Valores altos indican patrimonio desproporcionado. Se imputa la mediana cuando el ingreso no está declarado."),
        ]
        for fname, fdesc in features:
            ax.text(0.0, y, fname, ha="left", va="top", fontsize=9,
                    fontweight="bold", color=COLOR_AZUL, family="monospace",
                    transform=ax.transAxes)
            y = _text(ax, fdesc, 0.25, y + 0.001, width=0.65, fontsize=9, lh=0.035)
            y -= 0.003

        _footer(ax)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Datos y metodología")

        # ── Página 4: Isolation Forest ─────────────────────────────────────────
        fig, ax = _text_fig(figsize=A4)
        y = _header_bar(ax, "2. DATOS Y METODOLOGÍA (continuación)")

        y = _section(ax, "2.4 Modelo de Detección de Anomalías: Isolation Forest", y)
        y = _text(ax, (
            "Isolation Forest (Liu et al., 2008) es un algoritmo de detección de anomalías "
            "no supervisado basado en árboles de decisión. Su principio fundamental es que "
            "los puntos anómalos son más fáciles de aislar que los normales: requieren menos "
            "particiones aleatorias para quedar solos en una región del espacio de features."
        ), 0.0, y, lh=0.038)

        y = _text(ax, "La puntuación de anomalía (score) se define como:", 0.0, y, lh=0.038)
        y -= 0.01

        # Fórmula aproximada
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.1, y - 0.055), 0.8, 0.06,
            boxstyle="round,pad=0.01", facecolor="#FFF8E1",
            edgecolor=COLOR_NARANJA, linewidth=1.5,
            transform=ax.transAxes,
        ))
        ax.text(0.5, y - 0.02,
                "s(x, n) = 2^(−E[h(x)] / c(n))",
                ha="center", va="center", fontsize=11, color=COLOR_DARK,
                fontweight="bold", family="monospace",
                transform=ax.transAxes)
        y -= 0.075
        y = _text(ax, (
            "donde h(x) es la profundidad de aislamiento del punto x en un árbol, E[h(x)] el "
            "promedio sobre todos los árboles, y c(n) la profundidad media esperada para n muestras. "
            "Scores cercanos a −1 indican alta anomalía; cercanos a 0 indican normalidad."
        ), 0.0, y, lh=0.038)
        y -= 0.01

        y = _text(ax, "Hiperparámetros utilizados:", 0.0, y, fontsize=10, weight="bold", lh=0.038)
        params = [
            ("n_estimators = 200", "Mayor número de árboles → estimación más estable del score."),
            ("contamination = 0.05", "5% del universo se asume anómalo (umbral de clasificación)."),
            ("random_state = 42", "Semilla fija para reproducibilidad de resultados."),
            ("n_jobs = −1", "Paralelización en todos los núcleos disponibles."),
        ]
        for p, d in params:
            ax.text(0.02, y, p, ha="left", va="top", fontsize=9.5,
                    fontweight="bold", color=COLOR_AZUL, family="monospace",
                    transform=ax.transAxes)
            y = _text(ax, d, 0.26, y + 0.001, width=0.64, fontsize=9, lh=0.035)
            y -= 0.003
        y -= 0.015

        y = _section(ax, "2.5 Justificación de la Elección del Modelo", y)
        y = _bullet(ax, "No requiere datos etiquetados (no existen etiquetas de 'corrupción' validadas en los datos de la PDN).", 0.0, y)
        y = _bullet(ax, "Es robusto ante variables en distintas escalas y no asume distribución normal de los datos.", 0.0, y)
        y = _bullet(ax, "El score continuo permite generar un ranking ordenado de anomalía, más útil que una clasificación binaria.", 0.0, y)
        y = _bullet(ax, "Alta eficiencia computacional: O(n log n) en tiempo y O(n) en memoria.", 0.0, y)
        y -= 0.015

        y = _section(ax, "2.6 Reproducibilidad", y)
        y = _text(ax, (
            "Todo el código fuente está disponible públicamente. El pipeline puede reproducirse "
            "completamente ejecutando en orden: mvp_evolucion_patrimonial.py, "
            "visualizaciones_reporte.py y generar_reportes_pdf.py. Los resultados son "
            "deterministas dado el random_state fijo."
        ), 0.0, y, lh=0.038)
        ax.text(0.0, y - 0.01, REPO_URL, ha="left", va="top", fontsize=9,
                color=COLOR_AZUL, fontweight="bold", transform=ax.transAxes)

        _footer(ax)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Isolation Forest")

        # ── Página 5: Resultados — Tabla Top 10 ───────────────────────────────
        fig = _tabla_top(df, n=10)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Tabla resultados")

        # ── Página 6: Figura 1 — Ranking ──────────────────────────────────────
        fig = _fig_ranking(df)
        _add_fig_caption(fig,
            "Figura 1. Ranking de los 20 servidores con mayor anomalía patrimonial según el "
            "score del modelo Isolation Forest. El eje X muestra el score continuo (más negativo "
            "= más anómalo). Las barras incluyen el nombre y cargo del servidor.")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Figura 1 (ranking)")

        # ── Página 7: Figura 2 — CAGR ─────────────────────────────────────────
        fig = _fig_cagr(df)
        _add_fig_caption(fig,
            "Figura 2. CAGR patrimonial de los 20 servidores más anómalos. Las barras rojas "
            "representan crecimiento positivo del patrimonio; las azules, decrecimiento. "
            "Los valores superiores al 100% anual son estadísticamente extraordinarios.")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Figura 2 (CAGR)")

        # ── Página 8: Figura 3 — Distribución CAGR ────────────────────────────
        png_dist = RESULTADOS_DIR / "distribucion_cagr.png"
        if png_dist.exists():
            fig = _fig_from_png(png_dist)
            _add_fig_caption(fig,
                "Figura 3. Distribución de la CAGR patrimonial en todo el universo analizado. "
                "En azul: servidores clasificados como normales. En rojo: servidores detectados "
                "como anómalos. La cola derecha extrema de los anómalos justifica la detección.")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close()
            print("  ✓ Figura 3 (distribución CAGR)")

        # ── Página 9: Figura 4 — Scatter ──────────────────────────────────────
        png_sc = RESULTADOS_DIR / "scatter_patrimonio_ingreso.png"
        if png_sc.exists():
            fig = _fig_from_png(png_sc)
            _add_fig_caption(fig,
                "Figura 4. Scatter plot de patrimonio neto final vs. ingresos promedio anuales. "
                "Los puntos rojos corresponden a los servidores clasificados como anómalos. "
                "La separación visual confirma la utilidad del ratio patrimonio/ingresos como feature.")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close()
            print("  ✓ Figura 4 (scatter)")

        # ── Página 10: Figura 5 — Proyecciones ────────────────────────────────
        fig = _fig_proyecciones(df)
        _add_fig_caption(fig,
            "Figura 5. Proyección extrapolada del patrimonio para los 5 servidores más anómalos. "
            "La línea azul muestra el histórico reconstruido a partir de la CAGR; la línea roja "
            "punteada representa la extrapolación a 2026-2028 asumiendo continuidad de la tendencia. "
            "Solo ilustrativa — no constituye una predicción.")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Figura 5 (proyecciones)")

        # ── Página 11: Discusión ───────────────────────────────────────────────
        fig, ax = _text_fig(figsize=A4)
        y = _header_bar(ax, "3. DISCUSIÓN")

        y = _section(ax, "3.1 Interpretación de los Resultados", y)
        y = _text(ax, (
            "Los 20 servidores identificados presentan dos patrones principales: "
            "(a) patrimonios finales extremadamente elevados (superiores a $100M MXN) con patrimonios "
            "iniciales cercanos a cero, lo que implica un crecimiento total en el período de análisis "
            "que no puede explicarse razonablemente por ingresos laborales; y "
            "(b) CAGRs superiores al 100% anual, lo que equivale a más que duplicar el patrimonio "
            "cada año durante varios ejercicios consecutivos."
        ), 0.0, y, lh=0.038)
        y -= 0.01

        y = _text(ax, (
            "El caso más extremo (JESUS GREGORIO SANCHEZ RAMIREZ) presenta un crecimiento de "
            "$0.27M a $434.79M en 4 años (CAGR 535.3%), con un ratio patrimonio/ingresos de 2,176x. "
            "Esta magnitud es inconsistente con cualquier proceso de acumulación legítima ordinaria, "
            "aunque podría reflejar una herencia de bienes inmuebles, un error de captura en la PDN, "
            "o una genuina irregularidad que merece investigación."
        ), 0.0, y, lh=0.038)
        y -= 0.015

        y = _section(ax, "3.2 Calidad de los Datos", y)
        y = _text(ax, (
            "Un hallazgo secundario importante es que varios servidores con cargos operativos o técnicos "
            "(técnico judicial, supervisor de primaria, jefe de foto y video) aparecen con patrimonios "
            "de entre $100M y $1,247M MXN. Esto es altamente improbable dado el nivel salarial típico "
            "de esos puestos, lo que sugiere que parte de las anomalías detectadas pueden ser errores "
            "de registro en la plataforma (e.g., declarar en pesos un valor que corresponde a centavos, "
            "o registrar el valor de un fideicomiso institucional como bien personal)."
        ), 0.0, y, lh=0.038)
        y -= 0.01

        y = _text(ax, (
            "La concentración geográfica en Jalisco (14 de 20) refuerza esta hipótesis: "
            "es posible que la implementación de la plataforma en esa entidad tenga un campo "
            "con un factor de escala incorrecto. Sin acceso a los datos originales de los "
            "declarantes no es posible descartar ni confirmar esta hipótesis."
        ), 0.0, y, lh=0.038)
        y -= 0.015

        y = _section(ax, "3.3 Limitaciones del Estudio", y)
        y = _bullet(ax, "Sin datos de validación: no existen etiquetas oficiales de 'anómalo' para evaluar métricas de precisión o recall.", 0.0, y)
        y = _bullet(ax, "El identificador de servidor por nombre puede generar colisiones y falsas trayectorias de evolución.", 0.0, y)
        y = _bullet(ax, "La exclusión del SABG reduce la cobertura del ámbito federal.", 0.0, y)
        y = _bullet(ax, "No se considera inflación en los valores patrimoniales históricos.", 0.0, y)
        y = _bullet(ax, "Las inversiones financieras (acciones, fondos) no están incluidas por falta de valor monetario en los datos.", 0.0, y)

        _footer(ax)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Discusión")

        # ── Página 12: Conclusiones y Trabajo Futuro ──────────────────────────
        fig, ax = _text_fig(figsize=A4)
        y = _header_bar(ax, "4. CONCLUSIONES Y TRABAJO FUTURO")

        y = _section(ax, "4.1 Conclusiones", y)
        concls = [
            ("Viabilidad técnica demostrada.",
             "Es técnicamente factible aplicar Isolation Forest sobre los datos abiertos del Sistema 1 "
             "de la PDN para detectar anomalías patrimoniales sin requerir datos etiquetados."),
            ("El ratio patrimonio/ingresos es la señal más discriminativa.",
             "Los servidores detectados tienen patrimonios entre 100 y 2,000 veces su ingreso anual "
             "declarado, una magnitud imposible de explicar solo con ahorros laborales."),
            ("Los resultados requieren verificación manual.",
             "La presencia de posibles errores de captura en la PDN implica que los casos detectados "
             "deben ser revisados individualmente antes de cualquier acción administrativa o penal."),
            ("La calidad de los datos es un problema real.",
             "La concentración de anomalías en Jalisco y los valores extraordinarios de servidores "
             "con cargos operativos sugieren problemas en el proceso de registro y validación de la PDN."),
        ]
        for title_c, body_c in concls:
            ax.text(0.0, y, title_c, ha="left", va="top", fontsize=9.5,
                    fontweight="bold", color=COLOR_AZUL, transform=ax.transAxes)
            y -= 0.03
            y = _text(ax, body_c, 0.02, y, width=0.88, lh=0.037)
            y -= 0.01

        y -= 0.01
        y = _section(ax, "4.2 Trabajo Futuro", y)
        futures = [
            "Incorporar el archivo SABG para ampliar la cobertura federal.",
            "Implementar cruce con el Registro Público de la Propiedad para validar valores inmobiliarios.",
            "Integrar datos de los Sistemas 2 (Conflicto de Intereses) y 3 (Sancionados) de la PDN.",
            "Explorar modelos alternativos: Autoencoder, LOF, DBSCAN para comparación de desempeño.",
            "Desarrollar un dashboard interactivo para facilitar la revisión manual por autoridades.",
            "Implementar un módulo de deduplicación robusto usando similitud fonética (Jaro-Winkler).",
            "Ajustar el patrimonio por inflación usando el INPC para hacer comparables distintos años.",
        ]
        for f in futures:
            y = _bullet(ax, f, 0.0, y)
        y -= 0.015

        y = _section(ax, "5. REFERENCIAS", y)
        refs = [
            "Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. ICDM 2008.",
            "Secretaría de la Función Pública. (2024). Plataforma Digital Nacional — Sistema 1. México.",
            "Ley General de Responsabilidades Administrativas. (2016). Diario Oficial de la Federación.",
            "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830.",
            "McKinney, W. (2010). Data Structures for Statistical Computing in Python. SciPy 2010.",
        ]
        for i, ref in enumerate(refs, 1):
            y = _text(ax, f"[{i}]  {ref}", 0.0, y, fontsize=8.8, lh=0.038)
            y -= 0.002

        y -= 0.01
        ax.text(0.0, y, f"Código fuente: {REPO_URL}",
                ha="left", va="top", fontsize=9, color=COLOR_AZUL,
                fontweight="bold", transform=ax.transAxes)

        _footer(ax)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()
        print("  ✓ Conclusiones y referencias")

    print(f"  → PDF guardado: {ruta_pdf.resolve()}")


def _add_fig_caption(fig, caption: str):
    """Agrega un pie de figura debajo del plot."""
    wrapped = textwrap.fill(caption, width=110)
    fig.text(0.5, 0.01, wrapped, ha="center", va="bottom", fontsize=7.5,
             color="gray", style="italic")


# ══════════════════════════════════════════════════════════════════════════════
# EJECUCIÓN PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("GENERADOR DE REPORTES PDF — Evolución Patrimonial PDN S1")
    print("=" * 65)

    RESULTADOS_DIR.mkdir(exist_ok=True)

    print("\nCargando datos...")
    df = cargar_datos()
    stats = calcular_estadisticas(df)

    print(f"  Servidores en el top: {stats['n_top']}")
    print(f"  CAGR máxima detectada: {stats['cagr_max']:.1f}%")
    print(f"  Patrimonio máximo: ${stats['pat_max']/1e6:,.1f}M MXN")
    print(f"  Caso #1: {stats['top1_nombre']}")

    generar_reporte_ejecutivo(df, stats)
    generar_articulo_cientifico(df, stats)

    print("\n" + "=" * 65)
    print("COMPLETADO. Archivos generados:")
    print(f"  {(RESULTADOS_DIR / 'reporte_ejecutivo.pdf').resolve()}")
    print(f"  {(RESULTADOS_DIR / 'articulo_cientifico.pdf').resolve()}")
    print("=" * 65)
