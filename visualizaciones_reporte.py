# -*- coding: utf-8 -*-
"""
Visualizaciones para el Reporte — Evolución Patrimonial PDN Sistema 1
======================================================================
Este script es independiente del pipeline principal. Lee los archivos CSV
generados por mvp_evolucion_patrimonial.py y produce todas las gráficas
necesarias para el reporte de tesis.

Archivos de entrada esperados en resultados/:
  - top_20_anomalos.csv         → ranking de servidores anómalos
  - metricas_servidores.csv     → métricas de todos los servidores (opcional)
  - datos_limpios.csv           → serie temporal completa (opcional)

Gráficas generadas en resultados/graficas_reporte/:
  1. ranking_anomalos.png          → barras horizontales top 20 por score
  2. cagr_top20.png                → CAGR de los 20 más anómalos
  3. scatter_pat_vs_ingreso.png    → scatter patrimonio vs ingresos
  4. distribucion_patrimonio.png   → histograma de patrimonio final
  5. boxplot_por_entidad.png       → distribución patrimonial por entidad
  6. heatmap_correlacion.png       → correlación entre variables
  7. evolucion_top5.png            → líneas temporales top 5 anómalos
  8. ratio_ingreso_patrimonio.png  → ratio pat/ingreso top 20

NOTA: Para generar las gráficas 3-8 se requiere metricas_servidores.csv.
Si solo tienes top_20_anomalos.csv, solo se generarán las gráficas 1 y 2.
Ejecuta primero el pipeline completo con GUARDAR_INTERMEDIOS = True.
"""

import sys
import io
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches

# ─── CONFIGURACIÓN ────────────────────────────────────────────────────────────
RESULTADOS_DIR = Path("resultados")
OUTPUT_DIR = RESULTADOS_DIR / "graficas_reporte"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Paleta de colores consistente en todo el reporte
COLOR_ANOMALO = "#C62828"   # rojo oscuro
COLOR_NORMAL  = "#1565C0"   # azul oscuro
COLOR_ACCENT  = "#F57F17"   # naranja
COLOR_BG      = "#F5F5F5"   # fondo gris claro

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": COLOR_BG,
    "axes.grid": True,
    "grid.alpha": 0.4,
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ══════════════════════════════════════════════════════════════════════════════
# FUNCIONES DE CARGA
# ══════════════════════════════════════════════════════════════════════════════

def _limpiar_monto(serie: pd.Series) -> pd.Series:
    """Convierte columnas de montos que pueden venir como '$1.23M' o numéricas."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie
    def _parse(v):
        if pd.isna(v) or v == "N/A":
            return np.nan
        s = str(v).replace("$", "").replace(",", "").replace("M", "").strip()
        try:
            return float(s) * 1e6 if "M" in str(v) else float(s)
        except ValueError:
            return np.nan
    return serie.apply(_parse)


def _limpiar_pct(serie: pd.Series) -> pd.Series:
    """Convierte columnas de porcentaje como '12.3%' a float 0.123."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie
    def _parse(v):
        if pd.isna(v) or v == "N/A":
            return np.nan
        try:
            return float(str(v).replace("%", "").strip()) / 100
        except ValueError:
            return np.nan
    return serie.apply(_parse)


def cargar_top20() -> pd.DataFrame:
    ruta = RESULTADOS_DIR / "top_20_anomalos.csv"
    if not ruta.exists():
        print(f"[ERROR] No encontré {ruta}. ¿Ya corriste el pipeline?")
        sys.exit(1)
    df = pd.read_csv(ruta, encoding="utf-8-sig")
    # Limpiar columnas formateadas como strings
    for col in ["pat_neto_inicial", "pat_neto_final", "variacion_absoluta",
                "variacion_max_anual", "ingreso_promedio"]:
        if col in df.columns:
            df[col] = _limpiar_monto(df[col])
    if "cagr" in df.columns:
        df["cagr"] = _limpiar_pct(df["cagr"])
    if "ratio_pat_ingreso" in df.columns:
        df["ratio_pat_ingreso"] = df["ratio_pat_ingreso"].apply(
            lambda v: float(str(v).replace("x", "").strip())
            if pd.notna(v) and v != "N/A" else np.nan
        )
    return df


def cargar_metricas() -> pd.DataFrame | None:
    ruta = RESULTADOS_DIR / "metricas_servidores.csv"
    if not ruta.exists():
        print(f"[AVISO] {ruta} no encontrado.")
        print(f"        Para generarlo ejecuta: python mvp_evolucion_patrimonial.py")
        print(f"        Se omitirán las gráficas 3-6 que requieren este archivo.")
        return None
    return pd.read_csv(ruta, encoding="utf-8-sig")


def cargar_serie_temporal() -> pd.DataFrame | None:
    ruta = RESULTADOS_DIR / "datos_limpios.csv"
    if not ruta.exists():
        print(f"[AVISO] {ruta} no encontrado.")
        print(f"        Para generarlo ejecuta: python mvp_evolucion_patrimonial.py")
        print(f"        Se omitirá la gráfica 7 (evolución temporal).")
        return None
    df = pd.read_csv(ruta, encoding="utf-8-sig", parse_dates=["fecha_declaracion"])
    return df


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICA 1: Ranking por Score de Anomalía
# ══════════════════════════════════════════════════════════════════════════════

def grafica_ranking_anomalos(df: pd.DataFrame):
    """
    Barras horizontales con el score de anomalía del Isolation Forest.
    Más negativo = más anómalo. Incluye nombre, cargo e institución.
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    df_plot = df.sort_values("score_anomalia").head(20).copy()
    # Etiqueta: primeras palabras del nombre + cargo
    df_plot["etiqueta"] = df_plot.apply(
        lambda r: f"{str(r['nombre_completo'])[:30]}  |  {str(r['cargo'])[:25]}", axis=1
    )
    df_plot = df_plot.sort_values("score_anomalia", ascending=True)

    bars = ax.barh(
        df_plot["etiqueta"],
        df_plot["score_anomalia"],
        color=COLOR_ANOMALO, alpha=0.85, edgecolor="white", linewidth=0.5
    )
    # Agregar valor al final de cada barra
    for bar, val in zip(bars, df_plot["score_anomalia"]):
        ax.text(val - 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="right", fontsize=7.5, color="white")

    ax.set_title("Top 20 Servidores con Mayor Anomalía Patrimonial\n(Isolation Forest — Score más negativo = más anómalo)",
                 fontsize=12, fontweight="bold", pad=15)
    ax.set_xlabel("Score de Anomalía (Isolation Forest)")
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.invert_yaxis()
    plt.tight_layout()
    _guardar("ranking_anomalos.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICA 2: CAGR del Top 20
# ══════════════════════════════════════════════════════════════════════════════

def grafica_cagr_top20(df: pd.DataFrame):
    """
    Barras de la Tasa de Crecimiento Anual Compuesta (CAGR) del patrimonio
    para los 20 servidores más anómalos. Barras rojas = crecimiento positivo,
    azules = crecimiento negativo (patrimonio en caída).
    """
    df_plot = df.dropna(subset=["cagr"]).sort_values("score_anomalia").head(20).copy()
    df_plot["etiqueta"] = df_plot["nombre_completo"].str[:35]
    df_plot = df_plot.sort_values("cagr", ascending=False)
    colores = [COLOR_ANOMALO if v >= 0 else COLOR_NORMAL for v in df_plot["cagr"]]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(df_plot["etiqueta"], df_plot["cagr"] * 100,
            color=colores, alpha=0.85, edgecolor="white")
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("CAGR Patrimonial — Top 20 Servidores Anómalos\n(Tasa de Crecimiento Anual Compuesta del Patrimonio Neto)",
                 fontsize=12, fontweight="bold", pad=15)
    ax.set_xlabel("CAGR (%)")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax.invert_yaxis()

    patch_pos = mpatches.Patch(color=COLOR_ANOMALO, label="Crecimiento positivo")
    patch_neg = mpatches.Patch(color=COLOR_NORMAL,  label="Crecimiento negativo")
    ax.legend(handles=[patch_pos, patch_neg], fontsize=9)
    plt.tight_layout()
    _guardar("cagr_top20.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICA 3: Scatter Patrimonio vs Ingresos (requiere metricas_servidores.csv)
# ══════════════════════════════════════════════════════════════════════════════

def grafica_scatter_patrimonio_ingreso(df_met: pd.DataFrame, df_top: pd.DataFrame):
    """
    Scatter plot de todos los servidores: patrimonio final vs ingresos promedio.
    Los 20 más anómalos se resaltan y se etiquetan.
    Escala logarítmica para visualizar mejor la distribución.
    """
    df_normales = df_met[df_met["anomalia"] == 1].copy()
    df_anom = df_met[df_met["anomalia"] == -1].copy()

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.scatter(df_normales["ingreso_promedio"] / 1e6,
               df_normales["pat_neto_final"] / 1e6,
               alpha=0.2, s=10, color=COLOR_NORMAL, label=f"Normales (n={len(df_normales):,})", zorder=2)
    ax.scatter(df_anom["ingreso_promedio"] / 1e6,
               df_anom["pat_neto_final"] / 1e6,
               alpha=0.7, s=35, color=COLOR_ANOMALO, label=f"Anómalos (n={len(df_anom):,})", zorder=3)

    # Etiquetar top 5
    top5 = df_top.sort_values("score_anomalia").head(5)
    for _, row in top5.iterrows():
        nombre = str(row["nombre_completo"])[:20]
        ing = _limpiar_monto(pd.Series([row["ingreso_promedio"]])).iloc[0]
        pat = _limpiar_monto(pd.Series([row["pat_neto_final"]])).iloc[0]
        if pd.notna(ing) and pd.notna(pat):
            ax.annotate(nombre, (ing / 1e6, pat / 1e6),
                        textcoords="offset points", xytext=(6, 4),
                        fontsize=7.5, color=COLOR_ANOMALO, fontweight="bold")

    ax.set_title("Patrimonio Neto Final vs Ingresos Promedio Anuales\n(Todos los servidores — anómalos resaltados)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Ingreso Promedio Anual (millones MXN)")
    ax.set_ylabel("Patrimonio Neto Final (millones MXN)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))

    # Acortar ejes para que no los dominen extremos
    q99_x = df_met["ingreso_promedio"].quantile(0.99) / 1e6
    q01_y = df_met["pat_neto_final"].quantile(0.01) / 1e6
    q99_y = df_met["pat_neto_final"].quantile(0.99) / 1e6
    ax.set_xlim(0, max(q99_x, 1))
    ax.set_ylim(min(q01_y, 0), max(q99_y, 1))
    ax.legend(fontsize=9)
    plt.tight_layout()
    _guardar("scatter_pat_vs_ingreso.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICA 4: Distribución del Patrimonio Final
# ══════════════════════════════════════════════════════════════════════════════

def grafica_distribucion_patrimonio(df_met: pd.DataFrame):
    """
    Histograma de la distribución del patrimonio neto final de todos los servidores.
    Permite mostrar la asimetría (cola derecha larga) que justifica el uso de
    Isolation Forest en lugar de métodos basados en distribución normal.
    """
    datos = df_met["pat_neto_final"].dropna()
    # Filtrar percentil 99 para no distorsionar el histograma
    datos_plot = datos[datos.between(datos.quantile(0.01), datos.quantile(0.99))]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Distribución del Patrimonio Neto Final de Servidores Públicos",
                 fontsize=12, fontweight="bold")

    # Escala lineal
    axes[0].hist(datos_plot / 1e6, bins=80, color=COLOR_NORMAL, alpha=0.8, edgecolor="white")
    axes[0].set_title("Escala lineal (p1 – p99)")
    axes[0].set_xlabel("Patrimonio neto (millones MXN)")
    axes[0].set_ylabel("Número de servidores")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))

    # Escala logarítmica (para ver la cola derecha)
    datos_pos = datos[datos > 0]
    axes[1].hist(np.log10(datos_pos / 1e6 + 0.001), bins=80,
                 color=COLOR_ACCENT, alpha=0.8, edgecolor="white")
    axes[1].set_title("Escala log₁₀ (patrimonio > 0)")
    axes[1].set_xlabel("log₁₀(Patrimonio en MXN)")
    axes[1].set_ylabel("Número de servidores")

    plt.tight_layout()
    _guardar("distribucion_patrimonio.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICA 5: Boxplot por Entidad
# ══════════════════════════════════════════════════════════════════════════════

def grafica_boxplot_por_entidad(df_met: pd.DataFrame):
    """
    Boxplot del patrimonio neto por entidad/estado.
    Permite identificar si ciertas entidades concentran los patrimonios más altos.
    Útil para el análisis regional en el reporte.
    """
    # Calcular mediana por entidad para ordenar el eje
    mediana_entidad = (
        df_met.groupby("entidad")["pat_neto_final"].median().sort_values(ascending=False)
    )
    orden = mediana_entidad.index.tolist()

    datos_bp = [
        df_met[df_met["entidad"] == ent]["pat_neto_final"].dropna().values / 1e6
        for ent in orden
    ]

    fig, ax = plt.subplots(figsize=(14, 6))
    bp = ax.boxplot(datos_bp, patch_artist=True, vert=True,
                    flierprops=dict(marker=".", markersize=3, alpha=0.4),
                    medianprops=dict(color=COLOR_ANOMALO, linewidth=2))
    for patch in bp["boxes"]:
        patch.set_facecolor(COLOR_NORMAL)
        patch.set_alpha(0.6)

    ax.set_xticklabels(orden, rotation=45, ha="right", fontsize=9)
    ax.set_title("Distribución del Patrimonio Neto por Entidad/Institución\n(Ordenado por mediana)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Patrimonio neto (millones MXN)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
    # Limitar eje Y al percentil 95 para mejor visualización
    ax.set_ylim(bottom=0, top=df_met["pat_neto_final"].quantile(0.95) / 1e6)
    plt.tight_layout()
    _guardar("boxplot_por_entidad.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICA 6: Heatmap de Correlación entre Variables
# ══════════════════════════════════════════════════════════════════════════════

def grafica_heatmap_correlacion(df_met: pd.DataFrame):
    """
    Mapa de calor con la correlación de Pearson entre las variables del modelo.
    Útil para explicar las relaciones entre variables en el reporte metodológico.
    """
    cols = [
        "pat_neto_final", "variacion_promedio_anual", "variacion_max_anual",
        "cagr", "ingreso_promedio", "ratio_pat_ingreso", "anios_span"
    ]
    cols_exist = [c for c in cols if c in df_met.columns]
    corr = df_met[cols_exist].corr()

    labels = {
        "pat_neto_final": "Patrimonio\nneto final",
        "variacion_promedio_anual": "Variación\npromedio anual",
        "variacion_max_anual": "Variación\nmáxima anual",
        "cagr": "CAGR",
        "ingreso_promedio": "Ingreso\npromedio",
        "ratio_pat_ingreso": "Ratio\npat/ingreso",
        "anios_span": "Años de\ndatos",
    }
    corr.index = [labels.get(c, c) for c in corr.index]
    corr.columns = [labels.get(c, c) for c in corr.columns]

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, shrink=0.8, label="Correlación de Pearson")

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, fontsize=9)
    ax.set_yticklabels(corr.index, fontsize=9)

    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            val = corr.values[i, j]
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8.5, color=color, fontweight="bold")

    ax.set_title("Correlación entre Variables Patrimoniales\n(Todos los servidores con ≥ 2 declaraciones)",
                 fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    _guardar("heatmap_correlacion.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICA 7: Evolución Temporal Top 5 (requiere datos_limpios.csv)
# ══════════════════════════════════════════════════════════════════════════════

def grafica_evolucion_top5(df_serie: pd.DataFrame, df_top: pd.DataFrame):
    """
    Líneas de evolución del patrimonio neto a lo largo del tiempo para los
    5 servidores más anómalos. Muestra el crecimiento inusual de forma visual.
    """
    top5 = df_top.sort_values("score_anomalia").head(5)
    fig, axes = plt.subplots(1, 5, figsize=(18, 5), sharey=False)
    fig.suptitle("Evolución Patrimonial — Top 5 Servidores más Anómalos",
                 fontsize=13, fontweight="bold")

    colores = [COLOR_ANOMALO, "#E53935", "#EF5350", "#FF7043", "#FF8A65"]

    for idx, (ax, (_, row)) in enumerate(zip(axes, top5.iterrows())):
        id_serv = row.get("id_servidor", None)
        if id_serv is None:
            # Intentar reconstruir desde nombre e institución
            nombre = row["nombre_completo"]
            inst = row["institucion"]
            id_serv = f"{nombre}|{inst}"

        serie = df_serie[df_serie["id_servidor"] == id_serv].sort_values("anio")
        if serie.empty:
            ax.set_visible(False)
            continue

        pat = serie["patrimonio_neto"].values / 1e6
        anios = serie["anio"].values
        ax.plot(anios, pat, marker="o", color=colores[idx],
                linewidth=2.5, markersize=7)
        ax.fill_between(anios, pat, alpha=0.1, color=colores[idx])
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")

        nombre_corto = str(row["nombre_completo"])[:22]
        cagr_val = row.get("cagr", np.nan)
        cagr_str = f"{_limpiar_pct(pd.Series([cagr_val])).iloc[0]*100:.0f}%" if pd.notna(cagr_val) else "N/A"
        ax.set_title(f"{nombre_corto}\nCAGR: {cagr_str}", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Año", fontsize=8)
        ax.set_ylabel("Patrimonio neto\n(millones MXN)", fontsize=7.5)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
        ax.set_xticks(anios)
        ax.tick_params(axis="x", labelsize=7, rotation=45)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _guardar("evolucion_top5.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICA 8: Ratio Patrimonio / Ingresos Top 20
# ══════════════════════════════════════════════════════════════════════════════

def grafica_ratio_ingreso_patrimonio(df: pd.DataFrame):
    """
    Barras del ratio patrimonio/ingresos para el top 20.
    Un ratio de 5x significa que el servidor tiene un patrimonio equivalente a
    5 años de su sueldo. Valores muy altos son señal de alerta.
    """
    df_plot = df.dropna(subset=["ratio_pat_ingreso"]).sort_values(
        "ratio_pat_ingreso", ascending=False
    ).head(20).copy()
    df_plot["etiqueta"] = df_plot["nombre_completo"].str[:32]
    df_plot = df_plot.sort_values("ratio_pat_ingreso", ascending=True)

    fig, ax = plt.subplots(figsize=(11, 7))
    colores = [
        COLOR_ANOMALO if v > 10 else COLOR_ACCENT if v > 5 else COLOR_NORMAL
        for v in df_plot["ratio_pat_ingreso"]
    ]
    ax.barh(df_plot["etiqueta"], df_plot["ratio_pat_ingreso"],
            color=colores, alpha=0.85, edgecolor="white")
    ax.axvline(5, color=COLOR_ACCENT, linestyle="--", linewidth=1.2,
               label="Umbral alerta: 5x")
    ax.axvline(10, color=COLOR_ANOMALO, linestyle="--", linewidth=1.2,
               label="Umbral crítico: 10x")
    ax.set_title("Ratio Patrimonio / Ingresos — Top 20 Servidores Anómalos\n(veces el ingreso anual promedio)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Patrimonio / Ingreso anual (veces)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}x"))
    ax.legend(fontsize=9)
    ax.invert_yaxis()
    plt.tight_layout()
    _guardar("ratio_ingreso_patrimonio.png")


# ══════════════════════════════════════════════════════════════════════════════
# UTILIDADES
# ══════════════════════════════════════════════════════════════════════════════

def _guardar(nombre: str):
    ruta = OUTPUT_DIR / nombre
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {ruta}")


def imprimir_estadisticas(df_top: pd.DataFrame, df_met: pd.DataFrame | None):
    """Imprime estadísticas descriptivas para incluir en el reporte."""
    print("\n" + "=" * 60)
    print("ESTADÍSTICAS PARA EL REPORTE")
    print("=" * 60)

    if df_met is not None:
        n_total = len(df_met)
        n_anom = (df_met["anomalia"] == -1).sum() if "anomalia" in df_met.columns else "N/A"
        print(f"Total servidores analizados (≥2 años):  {n_total:,}")
        print(f"Detectados como anómalos:               {n_anom}")
        print(f"Tasa de contaminación usada:            5%")

        pat_med = df_met["pat_neto_final"].median() / 1e6
        pat_p95 = df_met["pat_neto_final"].quantile(0.95) / 1e6
        ing_med = df_met["ingreso_promedio"].median() / 1e6
        print(f"\nPatrimonio neto mediano:                ${pat_med:.3f}M MXN")
        print(f"Patrimonio neto (percentil 95):         ${pat_p95:.2f}M MXN")
        print(f"Ingreso promedio mediano:               ${ing_med:.3f}M MXN")

        if "cagr" in df_met.columns:
            cagr_med = df_met["cagr"].median() * 100
            cagr_anom = df_met[df_met["anomalia"] == -1]["cagr"].median() * 100 if "anomalia" in df_met.columns else None
            print(f"\nCAGR mediana (todos):                   {cagr_med:.1f}%")
            if cagr_anom:
                print(f"CAGR mediana (anómalos):                {cagr_anom:.1f}%")

    print(f"\nTop 3 más anómalos:")
    for _, row in df_top.sort_values("score_anomalia").head(3).iterrows():
        pat = row["pat_neto_final"]
        cagr = row["cagr"]
        pat_str  = f"${pat/1e6:,.2f}M MXN" if pd.notna(pat) else "N/A"
        cagr_str = f"{cagr*100:.1f}%" if pd.notna(cagr) else "N/A"
        print(f"  • {row['nombre_completo'][:40]}")
        print(f"    Cargo: {row['cargo'][:40]}")
        print(f"    Institución: {row['institucion'][:40]}")
        print(f"    Patrimonio final: {pat_str}  |  CAGR: {cagr_str}  |  Score: {row['score_anomalia']}")


# ══════════════════════════════════════════════════════════════════════════════
# EJECUCIÓN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generando gráficas para el reporte...")
    print(f"Salida en: {OUTPUT_DIR.resolve()}\n")

    df_top = cargar_top20()
    df_met = cargar_metricas()
    df_serie = cargar_serie_temporal()

    # Gráficas que solo requieren top_20_anomalos.csv
    print("Gráficas del top 20:")
    grafica_ranking_anomalos(df_top)
    grafica_cagr_top20(df_top)
    grafica_ratio_ingreso_patrimonio(df_top)

    # Gráficas que requieren metricas_servidores.csv
    if df_met is not None:
        print("\nGráficas de métricas globales:")
        grafica_scatter_patrimonio_ingreso(df_met, df_top)
        grafica_distribucion_patrimonio(df_met)
        grafica_boxplot_por_entidad(df_met)
        grafica_heatmap_correlacion(df_met)

    # Gráficas que requieren datos_limpios.csv
    if df_serie is not None:
        print("\nGráficas de evolución temporal:")
        grafica_evolucion_top5(df_serie, df_top)

    # Estadísticas para el reporte
    imprimir_estadisticas(df_top, df_met)

    print(f"\nListo. Todas las gráficas guardadas en: {OUTPUT_DIR.resolve()}")
