# -*- coding: utf-8 -*-
"""
Reporte Narrativo — Evolución Patrimonial PDN Sistema 1
========================================================
Genera: resultados/reporte_narrativo.pdf

Formato storytelling orientado a investigadores y autoridades no técnicas.
Detalla cada uno de los 5 casos más inusuales, explica la metodología en
lenguaje accesible e incluye consideraciones legales y recomendaciones.

Solo requiere: resultados/top_20_anomalos.csv  +  PNGs existentes.

Ejecutar:
    python generar_reporte_narrativo.py
"""

import sys, io, textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

matplotlib.rcParams.update({"figure.facecolor": "white",
                             "font.family": "DejaVu Sans", "font.size": 10})

RESULTADOS_DIR = Path("resultados")
REPO_URL = "https://github.com/HHERNANDEZF1800/experimento_1_evolucion_patrimonial"
FECHA    = "Marzo 2026"
A4       = (8.27, 11.69)

# ── Paleta ────────────────────────────────────────────────────────────────────
R  = "#C62828"   # rojo alerta
A  = "#1565C0"   # azul informativo
N  = "#E65100"   # naranja advertencia
VE = "#2E7D32"   # verde positivo
G  = "#37474F"   # gris oscuro texto
LR = "#FFEBEE"   # fondo rojo claro
LA = "#E3F2FD"   # fondo azul claro
LN = "#FFF3E0"   # fondo naranja claro
LV = "#E8F5E9"   # fondo verde claro
LG = "#FAFAFA"   # fondo gris muy claro


# ══════════════════════════════════════════════════════════════════════════════
# CARGA DE DATOS
# ══════════════════════════════════════════════════════════════════════════════

def _lm(v):
    if pd.isna(v) or str(v) == "N/A": return np.nan
    s = str(v).replace("$", "").replace(",", "").strip()
    try:
        return float(s[:-1]) * 1e6 if s.endswith("M") else float(s)
    except ValueError: return np.nan

def _lp(v):
    if pd.isna(v) or str(v) == "N/A": return np.nan
    try: return float(str(v).replace("%","").strip()) / 100
    except ValueError: return np.nan

def cargar():
    df = pd.read_csv(RESULTADOS_DIR / "top_20_anomalos.csv", encoding="utf-8-sig")
    for c in ["pat_neto_inicial","pat_neto_final","variacion_absoluta",
              "variacion_max_anual","ingreso_promedio"]:
        if c in df.columns: df[c] = df[c].apply(_lm)
    df["cagr_f"]  = df["cagr"].apply(_lp)
    df["ratio_f"] = df["ratio_pat_ingreso"].apply(
        lambda v: float(str(v).replace("x","").strip())
        if pd.notna(v) and str(v) != "N/A" else np.nan)
    return df

def serie_cagr(row):
    """Reconstruye trayectoria patrimonial via CAGR."""
    p0, p1 = row["pat_neto_inicial"], row["pat_neto_final"]
    y0, y1 = int(row["primer_anio"]), int(row["ultimo_anio"])
    cagr = row["cagr_f"]
    n = y1 - y0
    if n < 1:
        return [y0, y1], [p0, p1]
    anios = list(range(y0, y1 + 1))
    pats  = [p0 * (1 + cagr) ** i for i in range(len(anios))]
    return anios, pats


# ══════════════════════════════════════════════════════════════════════════════
# UTILIDADES DE RENDERIZADO
# ══════════════════════════════════════════════════════════════════════════════

def _ax(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    return ax

def _txt(ax, text, x, y, w=0.92, fs=9.5, color=G, weight="normal", lh=0.040,
         align="left"):
    chars = int(w * 108)
    for line in textwrap.fill(text, width=chars).split("\n"):
        ax.text(x, y, line, ha=align, va="top", fontsize=fs,
                color=color, fontweight=weight, transform=ax.transAxes)
        y -= lh
    return y - 0.005

def _bul(ax, text, x, y, fs=9.5, color=G):
    return _txt(ax, f"  \u2022  {text}", x, y, fs=fs, color=color)

def _sec(ax, title, y, fs=11.5, color=R):
    ax.text(0.0, y, title, ha="left", va="top", fontsize=fs,
            fontweight="bold", color=color, transform=ax.transAxes)
    ax.plot([0, 1], [y - 0.035, y - 0.035], color=color, linewidth=0.8,
            transform=ax.transAxes)
    return y - 0.052

def _caja(ax, x, y, w, h, bg, borde, titulo, cuerpo, fs_titulo=9, fs_cuerpo=8.8):
    """Dibuja una caja de información con fondo de color."""
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y - h), w, h, boxstyle="round,pad=0.01",
        facecolor=bg, edgecolor=borde, linewidth=1.2,
        transform=ax.transAxes, clip_on=False))
    ty = y - 0.018
    if titulo:
        ax.text(x + 0.015, ty, titulo, ha="left", va="top",
                fontsize=fs_titulo, fontweight="bold", color=borde,
                transform=ax.transAxes)
        ty -= fs_titulo * 0.0035 + 0.022
    chars = int((w - 0.03) * 108)
    for line in textwrap.fill(cuerpo, width=chars).split("\n"):
        ax.text(x + 0.015, ty, line, ha="left", va="top",
                fontsize=fs_cuerpo, color=G, transform=ax.transAxes)
        ty -= fs_cuerpo * 0.0038 + 0.010

def _pull_quote(ax, texto, y, color=R, bg=LR, h=0.08):
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, y - h), 1.0, h, boxstyle="round,pad=0.005",
        facecolor=bg, edgecolor=color, linewidth=1.5,
        transform=ax.transAxes, clip_on=False))
    ax.text(0.5, y - h/2, texto, ha="center", va="center",
            fontsize=11, fontweight="bold", color=color,
            transform=ax.transAxes)
    return y - h - 0.015

def _footer(fig):
    fig.text(0.5, 0.012, f"Prototipo experimental  •  Datatón 2025  •  {REPO_URL}",
             ha="center", va="bottom", fontsize=6.5, color="gray", style="italic")

def _png(path):
    img = np.asarray(Image.open(path))
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w/130, h/130))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0,0,1,1]); ax.imshow(img); ax.axis("off")
    return fig

def _caption(fig, texto):
    fig.text(0.5, 0.01, textwrap.fill(texto, 108),
             ha="center", va="bottom", fontsize=7.5, color="gray", style="italic")


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA: PORTADA
# ══════════════════════════════════════════════════════════════════════════════

def p_portada(pdf):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("#1A237E")
    ax  = fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")

    # Franja diagonal decorativa
    ax.add_patch(mpatches.FancyBboxPatch((0,0.55), 1, 0.45,
        boxstyle="square", facecolor="#283593", edgecolor="none",
        transform=ax.transAxes))

    # Logo / Icono (círculo con icono de gráfica)
    circle = plt.Circle((0.5, 0.85), 0.07, color=R, zorder=5, transform=ax.transAxes)
    ax.add_patch(circle)
    ax.text(0.5, 0.85, "!", ha="center", va="center",
            fontsize=28, fontweight="bold", color="white",
            transform=ax.transAxes, zorder=6)

    # Título principal
    ax.text(0.5, 0.73, "20 Trayectorias Patrimoniales",
            ha="center", va="center", fontsize=22, fontweight="bold",
            color="white", transform=ax.transAxes)
    ax.text(0.5, 0.67, "que el Algoritmo Marcó en Rojo",
            ha="center", va="center", fontsize=22, fontweight="bold",
            color="#EF9A9A", transform=ax.transAxes)

    ax.add_patch(mpatches.FancyBboxPatch((0.05,0.555), 0.90, 0.065,
        boxstyle="round,pad=0.01", facecolor=R, edgecolor="none",
        transform=ax.transAxes))
    ax.text(0.5, 0.588, "Análisis de anomalías en declaraciones patrimoniales de servidores públicos",
            ha="center", va="center", fontsize=10, color="white",
            fontweight="bold", transform=ax.transAxes)

    # Tres estadísticas clave
    cajas = [
        ("20", "casos\ndetectados"),
        ("×2,176", "veces el\ningreso anual\nmáximo"),
        ("$1,247M", "patrimonio\nmáximo\ndeclarado"),
    ]
    for i, (val, lbl) in enumerate(cajas):
        cx = 0.14 + i * 0.30
        ax.add_patch(mpatches.FancyBboxPatch((cx, 0.38), 0.22, 0.14,
            boxstyle="round,pad=0.01", facecolor="white", alpha=0.12,
            edgecolor="white", linewidth=0.8, transform=ax.transAxes))
        ax.text(cx + 0.11, 0.47, val, ha="center", va="center",
                fontsize=18, fontweight="bold", color="white",
                transform=ax.transAxes)
        ax.text(cx + 0.11, 0.40, lbl, ha="center", va="center",
                fontsize=8, color="#B0BEC5", transform=ax.transAxes)

    # Subtítulo narrativo
    ax.text(0.5, 0.33,
            "Usando datos abiertos de la Plataforma Digital Nacional · Sistema 1\n"
            "Isolation Forest · Detección de Anomalías Patrimoniales · Prototipo",
            ha="center", va="center", fontsize=10, color="#B0BEC5",
            transform=ax.transAxes, linespacing=1.6)

    # Pie de portada
    ax.add_patch(mpatches.FancyBboxPatch((0,0), 1, 0.18,
        boxstyle="square", facecolor="white", edgecolor="none",
        transform=ax.transAxes))
    ax.text(0.5, 0.145, "REPORTE TÉCNICO-NARRATIVO  |  PROTOTIPO EXPERIMENTAL",
            ha="center", va="center", fontsize=8.5, color=R,
            fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.10, FECHA + "  ·  Datatón 2025 PDN",
            ha="center", va="center", fontsize=9, color=G, transform=ax.transAxes)
    ax.text(0.5, 0.06, REPO_URL, ha="center", va="center",
            fontsize=8, color=A, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.025, (
        "AVISO LEGAL: Este análisis es un prototipo experimental de detección estadística. "
        "No constituye acusación, denuncia ni determinación de responsabilidad de ningún tipo."),
        ha="center", va="center", fontsize=7, color="gray",
        style="italic", transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Portada")


# ══════════════════════════════════════════════════════════════════════════════
# PRÓLOGO
# ══════════════════════════════════════════════════════════════════════════════

def p_prologo(pdf):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")
    ax = _ax(fig, [0.09, 0.06, 0.82, 0.91])

    ax.text(0.5, 0.98, "PRÓLOGO", ha="center", va="top", fontsize=8,
            color="gray", transform=ax.transAxes, style="italic")
    ax.plot([0,1], [0.96, 0.96], color="#EEEEEE", linewidth=0.5, transform=ax.transAxes)

    ax.text(0.5, 0.93,
            "La pregunta que motivó este análisis",
            ha="center", va="top", fontsize=18, fontweight="bold",
            color=G, transform=ax.transAxes)
    ax.text(0.5, 0.87,
            "¿Puede un algoritmo detectar lo que ningún auditor\n"
            "tiene tiempo de revisar manualmente?",
            ha="center", va="top", fontsize=12, color=A,
            transform=ax.transAxes, linespacing=1.5)

    ax.plot([0,1], [0.82, 0.82], color="#EEEEEE", linewidth=0.5, transform=ax.transAxes)
    y = 0.79

    y = _txt(ax, (
        "En México, la Ley General de Responsabilidades Administrativas (LGRA, 2016) "
        "obliga a los servidores públicos a declarar anualmente su patrimonio: "
        "bienes inmuebles, vehículos, muebles, inversiones, ingresos y deudas. "
        "El objetivo es transparente: que la ciudadanía y las autoridades puedan "
        "verificar que el enriquecimiento de quienes ejercen el poder público sea "
        "consistente con sus ingresos legítimos."
    ), 0, y, lh=0.038)

    y = _txt(ax, (
        "El problema: hay cientos de miles de declaraciones distribuidas en archivos "
        "comprimidos, con estructuras complejas y variables de calidad entre entidades. "
        "Ningún equipo humano puede revisarlas todas. El resultado es que una herramienta "
        "de transparencia extraordinariamente valiosa permanece, en la práctica, sin "
        "análisis sistemático."
    ), 0, y, lh=0.038)

    y = _pull_quote(ax,
        '"¿Y si la matemática pudiera señalar los casos que más merecen atención?"',
        y, color=A, bg=LA)

    y = _txt(ax, (
        "Este trabajo responde esa pregunta con un prototipo funcional. "
        "Procesamos declaraciones del Sistema 1 de la Plataforma Digital Nacional (PDN), "
        "calculamos métricas de evolución patrimonial para cada servidor con al menos "
        "dos declaraciones en años distintos, y aplicamos Isolation Forest "
        "— un algoritmo de detección de anomalías — para identificar "
        "los comportamientos más alejados de lo típico."
    ), 0, y, lh=0.038)

    y = _txt(ax, (
        "El resultado: 20 servidores públicos cuyas trayectorias patrimoniales son "
        "estadísticamente inusuales. Algunos casos muestran patrimonios que crecieron "
        "a tasas que ningún instrumento financiero convencional puede explicar. "
        "Otros muestran una desproporción extrema entre lo que el servidor declaró ganar "
        "y lo que declaró tener."
    ), 0, y, lh=0.038)

    y -= 0.01
    _caja(ax, 0, y, 1.0, 0.10, LN, N,
          "IMPORTANTE — Lo que este reporte afirma y lo que no afirma",
          "Este análisis detecta estadísticamente comportamientos inusuales en datos públicos. "
          "NO concluye que exista corrupción, enriquecimiento ilícito ni conducta irregular. "
          "Los datos de la PDN pueden contener errores de captura. "
          "Solo una investigación formal con acceso a documentos notariales, "
          "registros catastrales y otros medios de prueba puede determinar la causa real "
          "de cada trayectoria patrimonial detectada.")

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Prologo")


# ══════════════════════════════════════════════════════════════════════════════
# LA FUENTE DE DATOS
# ══════════════════════════════════════════════════════════════════════════════

def p_fuente_datos(pdf):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")

    # Encabezado de sección
    ax_h = _ax(fig, [0, 0.88, 1, 0.12])
    ax_h.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1,
        boxstyle="square", facecolor="#1A237E", edgecolor="none",
        transform=ax_h.transAxes))
    ax_h.text(0.5, 0.72, "CAPÍTULO 1", ha="center", va="top",
              fontsize=9, color="#7986CB", transform=ax_h.transAxes,
              fontweight="bold")
    ax_h.text(0.5, 0.42, "Los datos: ¿de dónde venimos?",
              ha="center", va="center", fontsize=16, fontweight="bold",
              color="white", transform=ax_h.transAxes)

    ax = _ax(fig, [0.09, 0.06, 0.82, 0.80])
    y = 0.98

    y = _txt(ax, (
        "Cada año, los servidores públicos mexicanos deben registrar en la PDN "
        "una fotografía detallada de su situación patrimonial. El Sistema 1 almacena "
        "esas declaraciones en archivos JSON comprimidos, uno por cada entidad federativa "
        "y organismo federal."
    ), 0, y, lh=0.038)
    y -= 0.01

    y = _sec(ax, "¿Qué contiene cada declaración?", y)

    componentes = [
        (VE, LV, "Activos declarados (lo que el servidor tiene)",
         "Bienes inmuebles con su valor de adquisición, vehículos, "
         "bienes muebles. Solo se incluyen los registrados en pesos mexicanos."),
        (R, LR, "Pasivos declarados (lo que el servidor debe)",
         "Adeudos con su monto original. Se restan de los activos para calcular "
         "el patrimonio neto: lo que queda después de pagar todas las deudas."),
        (A, LA, "Ingresos declarados",
         "Total de ingresos anuales netos. Este dato es clave para la comparación: "
         "¿es el patrimonio proporcionado a lo que el servidor gana?"),
        (N, LN, "Lo que falta en los datos",
         "Las inversiones financieras (acciones, fondos, CETES) solo registran el tipo, "
         "NO el valor monetario. Los activos en dólares tampoco se suman. "
         "Esto puede subestimar el patrimonio real."),
    ]
    cx = [0, 0.52, 0, 0.52]
    cy = [y - 0.005, y - 0.005, y - 0.145, y - 0.145]
    for i, (borde, bg, titulo, cuerpo) in enumerate(componentes):
        _caja(ax, cx[i], cy[i], 0.48, 0.13, bg, borde, titulo, cuerpo, fs_titulo=9)
    y -= 0.29

    y = _sec(ax, "Cobertura de este análisis", y)
    y = _txt(ax, (
        "Se procesaron 23 archivos: 19 entidades federativas "
        "(Aguascalientes, Baja California, BCS, Campeche, Chiapas, Chihuahua, "
        "Estado de México, Guanajuato, Guerrero, Jalisco, Michoacán, Morelos, Nayarit, "
        "Puebla, Quintana Roo, San Luis Potosí, Sinaloa, Tlaxcala, Zacatecas) "
        "y 4 instituciones federales (BANXICO, CNDH, INAI, INE)."
    ), 0, y, lh=0.038)

    y = _txt(ax, (
        "No incluidos: SABG (Secretaría de la Función Pública, 2.1 GB) — su exclusión "
        "es la principal limitación de esta versión. Los datos federales centralizados "
        "deben incorporarse en el Experimento 2."
    ), 0, y, fs=8.8, color="gray", lh=0.035)
    y -= 0.01

    y = _sec(ax, "El identificador del servidor: una limitación importante", y)
    _caja(ax, 0, y, 1.0, 0.10, LN, N,
          "Problema sin RFC ni CURP en los datos",
          "El Sistema 1 no incluye RFC ni CURP en los archivos procesados. Para rastrear "
          "la trayectoria de un servidor a lo largo de los años, usamos nombre + institución "
          "como identificador. Esto funciona en la mayoría de los casos, pero puede generar "
          "confusiones si dos personas distintas tienen el mismo nombre en la misma institución "
          "(colisiones). Este problema debe resolverse en el Experimento 2.")

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Fuente de datos")


# ══════════════════════════════════════════════════════════════════════════════
# LAS 5 SEÑALES
# ══════════════════════════════════════════════════════════════════════════════

def p_cinco_senales(pdf):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")

    ax_h = _ax(fig, [0, 0.88, 1, 0.12])
    ax_h.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1, boxstyle="square",
        facecolor=R, edgecolor="none", transform=ax_h.transAxes))
    ax_h.text(0.5, 0.72, "CAPÍTULO 2", ha="center", va="top", fontsize=9,
              color="#FFCDD2", transform=ax_h.transAxes, fontweight="bold")
    ax_h.text(0.5, 0.42, "Las cinco preguntas que le hacemos a cada servidor",
              ha="center", va="center", fontsize=15, fontweight="bold",
              color="white", transform=ax_h.transAxes)

    ax = _ax(fig, [0.09, 0.06, 0.82, 0.80])
    y = 0.98

    y = _txt(ax, (
        "Para que el algoritmo pueda comparar a todos los servidores entre sí, "
        "necesitamos traducir cada trayectoria patrimonial a un conjunto de números "
        "comparables. Elegimos cinco métricas, cada una capturando un aspecto "
        "diferente del comportamiento patrimonial:"
    ), 0, y, lh=0.038)
    y -= 0.01

    senales = [
        ("1", R, LR,
         "¿Cuánto tiene? — Nivel del patrimonio final",
         "pat_neto_final",
         "El patrimonio neto al final del período analizado. Un patrimonio elevado "
         "en términos absolutos es la primera señal: aunque por sí sola no es suficiente "
         "(hay personas que legítimamente acumulan mucho), en combinación con las demás "
         "señales se vuelve relevante."),
        ("2", R, LR,
         "¿Qué tan rápido creció? — CAGR patrimonial",
         "cagr = (P_final / P_inicial)^(1/años) − 1",
         "La Tasa de Crecimiento Anual Compuesta del patrimonio. Para contexto: "
         "un fondo de inversión excelente en México rinde 8-15% anual. Una CAGR de 100% "
         "significa que el patrimonio se duplicó cada año. Una CAGR de 5,000% es "
         "matemáticamente imposible de lograr con instrumentos financieros legítimos."),
        ("3", N, LN,
         "¿Hubo un pico inusual? — Variación máxima en un año",
         "variacion_max_anual",
         "El mayor cambio observado en un solo año. Detecta incrementos súbitos "
         "que podrían pasar desapercibidos en el promedio. Un salto de $400 millones "
         "en 12 meses es difícilmente explicable por ingresos laborales normales."),
        ("4", A, LA,
         "¿Creció consistentemente? — Variación promedio anual",
         "variacion_promedio_anual",
         "El promedio aritmético de los cambios anuales. Captura crecimientos sostenidos "
         "acelerados. Un promedio de $100M por año durante 4 años señala un patrón "
         "constante, no un evento aislado."),
        ("5", VE, LV,
         "¿Es proporcional a sus ingresos? — Ratio patrimonio/ingresos",
         "ratio = patrimonio_neto_final / ingreso_promedio_anual",
         "La señal más poderosa del modelo. Si alguien gana $1M al año y tiene "
         "$500M en patrimonio, el ratio es 500x — significaría que debió "
         "haber ahorrado el 100% de su sueldo durante 500 años consecutivos. "
         "Un ratio mayor a 10x merece análisis. Mayor a 100x: alerta alta."),
    ]
    for num, color, bg, titulo, formula, desc in senales:
        ax.add_patch(mpatches.FancyBboxPatch(
            (0, y - 0.108), 1.0, 0.105,
            boxstyle="round,pad=0.008", facecolor=bg,
            edgecolor=color, linewidth=1.0, transform=ax.transAxes))
        ax.add_patch(plt.Circle((0.028, y - 0.052), 0.022,
            color=color, transform=ax.transAxes, clip_on=False))
        ax.text(0.028, y - 0.052, num, ha="center", va="center",
                fontsize=10, fontweight="bold", color="white",
                transform=ax.transAxes)
        ax.text(0.065, y - 0.018, titulo, ha="left", va="top",
                fontsize=9.5, fontweight="bold", color=color,
                transform=ax.transAxes)
        ax.text(0.065, y - 0.044, formula, ha="left", va="top",
                fontsize=8, color=G, style="italic", family="monospace",
                transform=ax.transAxes)
        _txt(ax, desc, 0.065, y - 0.062, w=0.88, fs=8.5, lh=0.030)
        y -= 0.115

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Cinco senales")


# ══════════════════════════════════════════════════════════════════════════════
# EL MÉTODO (Isolation Forest explicado simple)
# ══════════════════════════════════════════════════════════════════════════════

def p_metodo(pdf):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")

    ax_h = _ax(fig, [0, 0.88, 1, 0.12])
    ax_h.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1, boxstyle="square",
        facecolor="#1A237E", edgecolor="none", transform=ax_h.transAxes))
    ax_h.text(0.5, 0.72, "CAPÍTULO 3", ha="center", va="top", fontsize=9,
              color="#7986CB", transform=ax_h.transAxes, fontweight="bold")
    ax_h.text(0.5, 0.42, "¿Cómo detectamos lo inusual?",
              ha="center", va="center", fontsize=15, fontweight="bold",
              color="white", transform=ax_h.transAxes)

    ax = _ax(fig, [0.09, 0.06, 0.82, 0.80])
    y = 0.98

    y = _sec(ax, "Isolation Forest: la intuición detrás del algoritmo", y)
    y = _txt(ax, (
        "Imagina que tienes 10,000 servidores públicos en una habitación y quieres "
        "identificar a los que tienen un patrimonio más inusual. "
        "Una forma ingenua sería establecer un umbral fijo: 'cualquiera con más de X millones "
        "es sospechoso'. Pero eso no funciona: hay secretarios de Estado con patrimonios "
        "legítimamente altos, y hay técnicos operativos con patrimonios que, aunque menores "
        "en valor absoluto, son completamente desproporcionados para su puesto e ingresos."
    ), 0, y, lh=0.038)

    y = _pull_quote(ax,
        "Isolation Forest no pregunta '¿cuánto tiene?'\n"
        "Pregunta: '¿qué tan diferente es respecto a todos los demás?'",
        y, color=A, bg=LA, h=0.085)

    y = _txt(ax, (
        "El algoritmo construye miles de 'divisiones aleatorias' de los datos. "
        "Piensa en ello como preguntas del tipo: '¿tiene más de X millones en inmuebles?' "
        "o '¿su CAGR supera Y%?'. Los servidores con comportamiento normal requieren "
        "muchas preguntas para quedar solos (son similares a muchos otros). "
        "Los servidores anómalos quedan solos con muy pocas preguntas: "
        "son fácilmente 'aislables' porque no se parecen a nadie más."
    ), 0, y, lh=0.038)
    y -= 0.01

    y = _sec(ax, "Cómo leer el score de anomalía", y)

    # Mini visualización del score
    ax_chart = fig.add_axes([0.09 + 0.0, 0.06 + y * 0.76, 0.82, 0.08])
    score_ejemplos = [-0.87, -0.85, -0.70, -0.50, -0.20, 0.0, 0.1]
    colores_e = [R, R, N, N, A, A, VE]
    etiquetas_e = ["Muy\nanómalo", "", "Alerta\nelevada", "", "Moderado", "Normal", "Muy\nnormal"]
    ax_chart.barh([0]*len(score_ejemplos), [1]*len(score_ejemplos),
                  left=score_ejemplos, color=colores_e, height=0.5, alpha=0.7)
    ax_chart.set_xlim(-1, 0.2)
    ax_chart.axvline(-0.8714, color=R, linestyle="--", linewidth=1.5, label="Caso #1 (-0.8714)")
    for se, et in zip(score_ejemplos, etiquetas_e):
        if et:
            ax_chart.text(se, 0.35, et, ha="center", va="bottom", fontsize=6.5, color=G)
    ax_chart.set_yticks([])
    ax_chart.set_xlabel("Score de anomalía (más negativo = más inusual)", fontsize=8)
    ax_chart.spines["top"].set_visible(False)
    ax_chart.spines["right"].set_visible(False)
    ax_chart.spines["left"].set_visible(False)
    ax_chart.set_facecolor("#FAFAFA")
    y -= 0.14

    y = _txt(ax, (
        "Un score cercano a -1 significa que el servidor fue fácilmente aislado del resto: "
        "su combinación de métricas no se parece a la de ningún otro en el conjunto. "
        "Los 20 servidores de este reporte tienen scores entre -0.831 y -0.871."
    ), 0, y, lh=0.038)
    y -= 0.01

    y = _sec(ax, "¿Por qué este método y no otro?", y)
    ventajas = [
        ("No requiere datos de 'corrupción':", "No existen etiquetas de 'enriquecimiento ilícito' validadas. IF opera sin supervisión."),
        ("No asume distribución normal:", "Los patrimonios siguen distribuciones con colas largas. IF es robusto ante esto."),
        ("Genera un ranking continuo:", "El score permite priorizar casos, no solo clasificarlos como normal/anómalo."),
        ("Es reproducible:", "Con random_state=42, el mismo código siempre produce el mismo resultado."),
    ]
    for lbl, val in ventajas:
        ax.text(0.0, y, lbl, ha="left", va="top", fontsize=9.2,
                fontweight="bold", color=A, transform=ax.transAxes)
        y = _txt(ax, val, 0.30, y + 0.002, w=0.60, fs=9, lh=0.034)
        y -= 0.004

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Metodo")


# ══════════════════════════════════════════════════════════════════════════════
# PANORAMA DE RESULTADOS
# ══════════════════════════════════════════════════════════════════════════════

def p_panorama(pdf, df, st):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")

    ax_h = _ax(fig, [0, 0.88, 1, 0.12])
    ax_h.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1, boxstyle="square",
        facecolor=R, edgecolor="none", transform=ax_h.transAxes))
    ax_h.text(0.5, 0.72, "CAPÍTULO 4", ha="center", va="top", fontsize=9,
              color="#FFCDD2", fontweight="bold", transform=ax_h.transAxes)
    ax_h.text(0.5, 0.42, "Lo que encontramos: una fotografía general",
              ha="center", va="center", fontsize=15, fontweight="bold",
              color="white", transform=ax_h.transAxes)

    ax = _ax(fig, [0.09, 0.06, 0.82, 0.80])
    y = 0.98

    # Cuatro métricas grandes
    metricas = [
        (f"× {st['ratio_max']:,.0f}", "Ratio patrimonio/ingreso máximo detectado", R),
        (f"${st['pat_max']/1e6:,.0f}M", "Patrimonio neto final máximo (MXN)", R),
        (f"{st['cagr_max']:,.0f}%", "CAGR patrimonial máxima (1 año)", N),
        (f"{st['entidades_top_n']}/20", f"Casos de {st['entidades_top']}", A),
    ]
    for i, (val, lbl, col) in enumerate(metricas):
        cx = (i % 2) * 0.51
        cy = y - (i // 2) * 0.12 - 0.005
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx, cy - 0.10), 0.47, 0.095,
            boxstyle="round,pad=0.01", facecolor=LR if col == R else LA if col == A else LN,
            edgecolor=col, linewidth=1.5, transform=ax.transAxes))
        ax.text(cx + 0.235, cy - 0.030, val, ha="center", va="center",
                fontsize=20, fontweight="bold", color=col, transform=ax.transAxes)
        ax.text(cx + 0.235, cy - 0.080, lbl, ha="center", va="center",
                fontsize=8, color=G, transform=ax.transAxes)
    y -= 0.27

    y = _sec(ax, "El imposible matemático del ahorro", y)
    y = _txt(ax, (
        "La forma más sencilla de explicar por qué estos casos son anómalos es el "
        "'argumento de la tasa de ahorro'. Si alguien gana $X al año y ahorra el 100% "
        "(lo cual es imposible: hay que comer, pagar renta, transporte, etc.), "
        "en N años puede acumular como máximo N×X. Veamos los tres primeros casos:"
    ), 0, y, lh=0.038)

    # Tabla del argumento del ahorro
    top3 = df.head(3)
    ax_tbl = fig.add_axes([0.09, 0.06 + (y - 0.35) * 0.76 - 0.01, 0.82, 0.17])
    ax_tbl.axis("off")
    filas = []
    for _, r in top3.iterrows():
        ing = r["ingreso_promedio"]
        span = int(r["anios_span"])
        max_ahorro = ing * span if pd.notna(ing) and ing > 0 else 0
        crecimiento = r["variacion_absoluta"]
        veces = crecimiento / max_ahorro if max_ahorro > 0 else float("inf")
        filas.append([
            str(r["nombre_completo"])[:25],
            f"${ing/1e6:.2f}M/año" if pd.notna(ing) else "N/D",
            f"{span} año(s)",
            f"${max_ahorro/1e6:.1f}M" if max_ahorro > 0 else "N/D",
            f"${crecimiento/1e6:.1f}M",
            f"{veces:.0f}x" if not np.isinf(veces) else "∞",
        ])
    cols_t = ["Servidor", "Ingreso anual", "Período", "Máx. ahorro\n(100% ing.)", "Crecimiento\npatrimonial", "Desproporción"]
    tbl = ax_tbl.table(cellText=filas, colLabels=cols_t, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(7.5); tbl.scale(1, 1.7)
    for ci in range(6):
        tbl[0, ci].set_facecolor(R); tbl[0, ci].set_text_props(color="white", fontweight="bold")
    for ri in range(1, 4):
        bg = LR if ri % 2 == 1 else "white"
        for ci in range(6): tbl[ri, ci].set_facecolor(bg)
        tbl[ri, 5].set_text_props(color=R, fontweight="bold")
    y -= 0.27

    y = _txt(ax, (
        "La columna 'Desproporción' responde: ¿cuántas veces el crecimiento patrimonial "
        "supera el máximo teórico que podría lograrse ahorrando el 100% del ingreso? "
        "Valores superiores a 1x son matemáticamente inexplicables solo por ahorro de ingresos declarados. "
        "Esto no prueba irregularidad — puede haber herencias, inversiones previas no declaradas "
        "inicialmente, o errores de datos — pero señala que merece explicación."
    ), 0, y - 0.01, lh=0.036, fs=9)

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Panorama de resultados")


# ══════════════════════════════════════════════════════════════════════════════
# CASO DE ESTUDIO (función genérica)
# ══════════════════════════════════════════════════════════════════════════════

HIPOTESIS = (
    "Lo que el análisis estadístico no puede determinar:\n"
    "  (a) Herencia o donación de bienes inmuebles recibida durante el período\n"
    "  (b) Activos comprados antes de entrar al servicio público y no declarados inicialmente\n"
    "  (c) Error de captura en la PDN (valor en la escala incorrecta)\n"
    "  (d) Propiedad compartida con cónyuge o familiar que se consolida en una declaración\n"
    "  (e) Crecimiento patrimonial que requiere explicación ante autoridad competente\n"
    "Solo una investigación formal puede determinar cuál es el caso."
)

def p_caso(pdf, num, row, titulo_sec="CAPÍTULO 5"):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")

    nombre = str(row["nombre_completo"])
    cargo  = str(row["cargo"])
    inst   = str(row["institucion"])
    ent    = str(row["entidad"])
    p0     = row["pat_neto_inicial"]
    p1     = row["pat_neto_final"]
    ing    = row["ingreso_promedio"]
    cagr   = row["cagr_f"]
    ratio  = row["ratio_f"]
    score  = float(row["score_anomalia"])
    span   = int(row["anios_span"])
    y0, y1 = int(row["primer_anio"]), int(row["ultimo_anio"])
    crecimiento = row["variacion_absoluta"]

    # Cálculo del imposible ahorro
    max_ahorro = ing * span if pd.notna(ing) and ing > 0 else 0
    desproporcion = (crecimiento / max_ahorro) if max_ahorro > 0 else None

    # ── Encabezado ────────────────────────────────────────────────────────────
    ax_h = _ax(fig, [0, 0.88, 1, 0.12])
    ax_h.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1, boxstyle="square",
        facecolor="#1A237E", edgecolor="none", transform=ax_h.transAxes))
    ax_h.text(0.5, 0.80, f"{titulo_sec}  ·  CASO #{num}", ha="center", va="top",
              fontsize=8.5, color="#7986CB", fontweight="bold", transform=ax_h.transAxes)
    ax_h.text(0.5, 0.40, f"{nombre[:45]}",
              ha="center", va="center", fontsize=12.5, fontweight="bold",
              color="white", transform=ax_h.transAxes)

    # ── Panel izquierdo: ficha de datos ───────────────────────────────────────
    ax_f = _ax(fig, [0.04, 0.52, 0.45, 0.34])
    ax_f.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1, boxstyle="round,pad=0.02",
        facecolor=LR, edgecolor=R, linewidth=1.5, transform=ax_f.transAxes))

    ax_f.text(0.5, 0.97, "FICHA PATRIMONIAL", ha="center", va="top",
              fontsize=9, fontweight="bold", color=R, transform=ax_f.transAxes)
    ax_f.plot([0.05, 0.95], [0.91, 0.91], color=R, linewidth=0.6, transform=ax_f.transAxes)

    datos_ficha = [
        ("Cargo",       cargo[:35]),
        ("Institución", inst[:35]),
        ("Entidad",     ent),
        ("Período",     f"{y0} — {y1}  ({span} año{'s' if span > 1 else ''})"),
        ("Pat. inicial",f"${p0/1e6:,.2f}M MXN"),
        ("Pat. final",  f"${p1/1e6:,.2f}M MXN"),
        ("Crecimiento", f"${crecimiento/1e6:,.2f}M MXN"),
        ("CAGR",        f"{cagr*100:.1f}% anual"),
        ("Ingreso prom",f"${ing/1e6:,.2f}M/año" if pd.notna(ing) and ing > 0 else "No declarado"),
        ("Ratio pat/ing",f"{ratio:.0f}x el ingreso" if pd.notna(ratio) else "N/A"),
        ("Score IF",    f"{score:.4f}"),
    ]
    yf = 0.87
    for lbl, val in datos_ficha:
        ax_f.text(0.06, yf, lbl + ":", ha="left", va="top",
                  fontsize=7.8, fontweight="bold", color=G, transform=ax_f.transAxes)
        ax_f.text(0.42, yf, val, ha="left", va="top",
                  fontsize=7.8, color=R if lbl in ["CAGR","Ratio pat/ing","Score IF"] else G,
                  transform=ax_f.transAxes)
        yf -= 0.077

    # ── Panel derecho: gráfica evolución ──────────────────────────────────────
    anios_s, pats_s = serie_cagr(row)
    ax_chart = fig.add_axes([0.54, 0.54, 0.42, 0.30])
    ax_chart.set_facecolor("#FAFAFA")
    ax_chart.plot(anios_s, [p/1e6 for p in pats_s], marker="o",
                  color=R, linewidth=2.5, markersize=7, zorder=5)
    ax_chart.fill_between(anios_s, [p/1e6 for p in pats_s], alpha=0.15, color=R)
    ax_chart.axhline(0, color="gray", linewidth=0.6, linestyle="--")
    if pd.notna(ing) and ing > 0:
        ax_chart.axhline(ing/1e6, color=A, linewidth=1.2, linestyle=":",
                         label=f"Ingreso/año (${ing/1e6:.1f}M)")
        ax_chart.legend(fontsize=6.5)
    ax_chart.set_title("Evolución patrimonial declarada", fontsize=8.5, fontweight="bold")
    ax_chart.set_ylabel("Millones MXN", fontsize=7.5)
    ax_chart.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
    ax_chart.set_xticks(anios_s)
    ax_chart.tick_params(labelsize=7.5)
    ax_chart.grid(True, alpha=0.3)
    ax_chart.spines["top"].set_visible(False)
    ax_chart.spines["right"].set_visible(False)

    # ── Gráfica comparación ahorro vs crecimiento ─────────────────────────────
    ax_cmp = fig.add_axes([0.54, 0.52 - 0.12, 0.42, 0.10])
    ax_cmp.set_facecolor("#FAFAFA")
    barras = ["Crecimiento\npatrimonial"]
    vals   = [crecimiento / 1e6]
    cols_b = [R]
    if max_ahorro > 0:
        barras.append(f"Ahorro máx.\n({span} años @ 100%)")
        vals.append(max_ahorro / 1e6)
        cols_b.append(A)
    ax_cmp.barh(barras, vals, color=cols_b, alpha=0.85, height=0.5)
    ax_cmp.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
    ax_cmp.set_title("Crecimiento vs. máximo ahorro posible", fontsize=7.5, fontweight="bold")
    ax_cmp.tick_params(labelsize=6.5)
    ax_cmp.spines["top"].set_visible(False)
    ax_cmp.spines["right"].set_visible(False)

    # ── Área de análisis narrativo ────────────────────────────────────────────
    ax_n = _ax(fig, [0.04, 0.06, 0.92, 0.41])
    yn = 0.97

    ax_n.text(0.0, yn, "Análisis del caso", ha="left", va="top",
              fontsize=10.5, fontweight="bold", color=G, transform=ax_n.transAxes)
    ax_n.plot([0, 1], [yn - 0.05, yn - 0.05], color="#EEEEEE",
              linewidth=0.5, transform=ax_n.transAxes)
    yn -= 0.10

    # Texto narrativo específico de cada caso
    if num == 1:
        yn = _txt(ax_n, (
            f"Un secretario especializado de la Agencia del Ministerio Público de Jalisco "
            f"declaró un patrimonio neto de ${p0/1e6:,.2f}M en {y0}. "
            f"Cuatro años después, en {y1}, ese patrimonio había llegado a ${p1/1e6:,.2f}M. "
            f"El crecimiento: ${crecimiento/1e6:,.2f}M en 4 años. "
            f"Su ingreso promedio declarado es de ${ing/1e6:,.2f}M anuales."
        ), 0, yn, lh=0.038, fs=9.2)
        if max_ahorro > 0 and desproporcion:
            yn = _txt(ax_n, (
                f"Incluso ahorrando el 100% de ese ingreso durante los 4 años, "
                f"el máximo acumulable sería ${max_ahorro/1e6:,.1f}M. "
                f"El crecimiento real supera ese máximo en {desproporcion:.0f}x. "
                f"Matemáticamente: el patrimonio creció {desproporcion:.0f} veces más "
                f"de lo que el ahorro total podría explicar. "
                f"Nota adicional: el ingreso declarado de ${ing/1e6:,.2f}M/año "
                f"para un secretario especializado del MP también resulta elevado para ese cargo."
            ), 0, yn, lh=0.038, fs=9.2)
    elif num == 2:
        yn = _txt(ax_n, (
            f"En un solo año — de {y0} a {y1} — el Director de Evidencia e Inteligencia "
            f"en Salud de Jalisco declaró un incremento patrimonial de ${crecimiento/1e6:,.2f}M. "
            f"Su ingreso promedio anual declarado es de ${ing/1e6:,.2f}M. "
            f"Esto significa que su patrimonio creció aproximadamente "
            f"{crecimiento/ing:.0f if pd.notna(ing) and ing > 0 else 'N/D'} veces su ingreso anual en solo 12 meses."
        ), 0, yn, lh=0.038, fs=9.2)
        yn = _txt(ax_n, (
            "Un incremento de esa magnitud en un año no es consistente con ningún "
            "instrumento de inversión o ahorro convencional. Para lograrlo mediante "
            "rendimientos financieros, se necesitaría una tasa de retorno del 7,127% "
            "sobre el patrimonio inicial — impensable en cualquier instrumento regulado."
        ), 0, yn, lh=0.038, fs=9.2)
    elif num == 3:
        yn = _txt(ax_n, (
            f"El Coordinador General de Movilidad del Gobierno de Aguascalientes "
            f"registró un incremento de ${crecimiento/1e6:,.2f}M en un solo año "
            f"({y0}–{y1}). Con un ingreso anual de ${ing/1e6:,.2f}M, "
            f"el crecimiento equivale a {crecimiento/ing:.0f if pd.notna(ing) and ing > 0 else 'N/D'} "
            f"veces su sueldo anual en 12 meses. La CAGR de {cagr*100:.1f}% es la más alta "
            f"del conjunto analizado."
        ), 0, yn, lh=0.038, fs=9.2)
        yn = _txt(ax_n, (
            "Es importante señalar que una CAGR calculada con n=1 año es simplemente el "
            "incremento porcentual entre dos declaraciones consecutivas, no un crecimiento "
            "sostenido de múltiples períodos. Esto puede deberse a activos que se "
            "comenzaron a declarar en la segunda declaración pero existían previamente. "
            "Sin embargo, la magnitud del monto sigue siendo llamativa."
        ), 0, yn, lh=0.038, fs=9.2)
    elif num == 4:
        yn = _txt(ax_n, (
            f"Una coordinadora de proyectos del INFOEM (Instituto de Transparencia del "
            f"Estado de México) declaró un patrimonio neto de "
            f"${p1/1e6:,.2f}M al finalizar el período analizado ({y1}). "
            f"Es el valor patrimonial más alto del conjunto: más de mil millones de pesos. "
            f"No se registran ingresos declarados en los datos procesados."
        ), 0, yn, lh=0.038, fs=9.2)
        yn = _txt(ax_n, (
            "Un patrimonio de esa magnitud para el cargo de 'Coordinador de Proyectos' "
            "en un organismo de transparencia estatal genera una pregunta evidente: "
            "¿cuál es el origen declarado de esos bienes? La ausencia de ingresos "
            "reportados impide el cálculo del ratio, pero la cifra absoluta "
            "es la más extrema de los 20 casos detectados."
        ), 0, yn, lh=0.038, fs=9.2)
    elif num == 5:
        yn = _txt(ax_n, (
            f"El Tesorero del Instituto Jalisciense de la Vivienda declaró un crecimiento "
            f"de ${crecimiento/1e6:,.2f}M en {span} años, llegando a un patrimonio total "
            f"de ${p1/1e6:,.2f}M. Su ingreso promedio anual declarado es ${ing/1e6:,.2f}M. "
            f"El ratio de {ratio:.0f if pd.notna(ratio) else 'N/D'}x significa que el patrimonio "
            f"equivale a {ratio:.0f if pd.notna(ratio) else 'N/D'} años de su ingreso anual declarado."
        ), 0, yn, lh=0.038, fs=9.2)
        yn = _txt(ax_n, (
            "Un tesorero tiene acceso privilegiado a los recursos financieros de la "
            "institución. El cargo no implica automáticamente irregularidad, pero sí "
            "es un factor contextual que los investigadores deben considerar junto con "
            "la magnitud del patrimonio declarado."
        ), 0, yn, lh=0.038, fs=9.2)

    # Caja legal
    yn -= 0.01
    ax_n.add_patch(mpatches.FancyBboxPatch(
        (0, yn - 0.26), 1.0, 0.24, boxstyle="round,pad=0.01",
        facecolor=LN, edgecolor=N, linewidth=1.0,
        transform=ax_n.transAxes))
    ax_n.text(0.015, yn - 0.015, "Posibles explicaciones (ninguna confirmada ni descartada):",
              ha="left", va="top", fontsize=8.5, fontweight="bold",
              color=N, transform=ax_n.transAxes)
    hip_lineas = [
        "(a) Herencia o donación de inmuebles recibida durante el período",
        "(b) Activos comprados antes del servicio público y no declarados inicialmente",
        "(c) Error de captura en la plataforma PDN (escala incorrecta)",
        "(d) Consolidación de patrimonio compartido con cónyuge o familiar",
        "(e) Crecimiento que requiere explicación ante autoridad competente",
    ]
    ty = yn - 0.055
    for h in hip_lineas:
        ax_n.text(0.025, ty, h, ha="left", va="top", fontsize=8.2,
                  color=G, transform=ax_n.transAxes)
        ty -= 0.035

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print(f"  [OK] Caso #{num}: {nombre[:35]}")


# ══════════════════════════════════════════════════════════════════════════════
# LOS PATRONES DEL CONJUNTO
# ══════════════════════════════════════════════════════════════════════════════

def p_patrones(pdf, df):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")

    ax_h = _ax(fig, [0, 0.88, 1, 0.12])
    ax_h.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1, boxstyle="square",
        facecolor="#4A148C", edgecolor="none", transform=ax_h.transAxes))
    ax_h.text(0.5, 0.72, "CAPÍTULO 6", ha="center", va="top", fontsize=9,
              color="#CE93D8", fontweight="bold", transform=ax_h.transAxes)
    ax_h.text(0.5, 0.42, "Patrones que emergen del conjunto",
              ha="center", va="center", fontsize=15, fontweight="bold",
              color="white", transform=ax_h.transAxes)

    ax = _ax(fig, [0.09, 0.06, 0.82, 0.80])
    y = 0.97

    # Gráfica de entidades
    ax_ent = fig.add_axes([0.10, 0.06 + y * 0.76 - 0.22, 0.38, 0.22])
    conteo = df["entidad"].value_counts()
    cols_e = [R if v == conteo.max() else A for v in conteo.values]
    ax_ent.barh(conteo.index[::-1], conteo.values[::-1],
                color=cols_e[::-1], alpha=0.85)
    for i, (ent, val) in enumerate(zip(conteo.index[::-1], conteo.values[::-1])):
        ax_ent.text(val + 0.05, i, str(val), va="center", fontsize=8.5,
                    fontweight="bold", color=G)
    ax_ent.set_title("Casos por entidad", fontsize=9, fontweight="bold")
    ax_ent.set_xlabel("Servidores en el Top 20", fontsize=8)
    ax_ent.tick_params(labelsize=8)
    ax_ent.spines["top"].set_visible(False); ax_ent.spines["right"].set_visible(False)
    ax_ent.set_facecolor("#FAFAFA")

    # Gráfica de sectores
    sectores_raw = df["institucion"].apply(lambda x: (
        "Educación" if "Educaci" in str(x) else
        "Fiscalía/MP" if any(k in str(x) for k in ["Fiscal","Ministerio"]) else
        "Poder Judicial" if "Judicial" in str(x) else
        "Salud" if "Salud" in str(x) else
        "Transparencia" if any(k in str(x) for k in ["INFOEM","INFO","Transparencia"]) else
        "Vivienda/Movil." if any(k in str(x) for k in ["Vivienda","Movilidad"]) else
        "Otros"
    ))
    conteo_sec = sectores_raw.value_counts()
    ax_sec = fig.add_axes([0.56, 0.06 + y * 0.76 - 0.22, 0.38, 0.22])
    wedge_cols = [R, "#E53935", N, A, VE, "#6A1B9A", G]
    ax_sec.pie(conteo_sec.values, labels=conteo_sec.index,
               colors=wedge_cols[:len(conteo_sec)],
               autopct="%1.0f%%", textprops={"fontsize": 7.5},
               pctdistance=0.7, startangle=90)
    ax_sec.set_title("Por sector institucional", fontsize=9, fontweight="bold")

    y -= 0.28

    y = _sec(ax, "Patrón 1 — Concentración en Jalisco", y)
    jalisco_n = (df["entidad"] == "Jalisco").sum()
    y = _txt(ax, (
        f"{jalisco_n} de los 20 servidores detectados pertenecen a Jalisco. "
        f"Esta sobrerepresentación sugiere dos posibilidades: (a) hay un problema "
        f"de calidad de datos específico de esa entidad — quizás un campo numérico "
        f"con escala incorrecta al momento de registrar declaraciones en la PDN — "
        f"o (b) existe un patrón genuino de acumulación inusual en servidores jaliscienses "
        f"que amerita investigación regional coordinada. "
        f"Esta hipótesis no puede resolverse sin acceso a los documentos originales."
    ), 0, y, lh=0.036)
    y -= 0.01

    y = _sec(ax, "Patrón 2 — Cargos operativos con patrimonio extraordinario", y)
    y = _txt(ax, (
        "Varios servidores con cargos técnicos u operativos (Técnico Judicial, "
        "Supervisor de Primaria, Jefe de Foto y Video, Secretario de Acuerdos) "
        "aparecen con patrimonios entre $90M y $1,247M MXN. "
        "Para esos perfiles, un patrimonio superior a $10M ya sería inusual; "
        "uno superior a $100M requiere una explicación que los datos disponibles "
        "no pueden proporcionar por sí solos."
    ), 0, y, lh=0.036)
    y -= 0.01

    y = _sec(ax, "Patrón 3 — El sector educativo de Jalisco", y)
    y = _txt(ax, (
        "Cinco de los 20 casos pertenecen a la Secretaría de Educación de Jalisco: "
        "un Director, dos Supervisores, un Director de Plantel y un Coordinador. "
        "La presencia simultánea de múltiples perfiles del mismo organismo con "
        "anomalías similares fortalece la hipótesis del error de captura sistemático "
        "en esa institución, aunque tampoco puede descartarse un patrón genuino."
    ), 0, y, lh=0.036)

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Patrones del conjunto")


# ══════════════════════════════════════════════════════════════════════════════
# LO QUE LOS DATOS NO DICEN (página legal)
# ══════════════════════════════════════════════════════════════════════════════

def p_legal(pdf):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")

    ax_h = _ax(fig, [0, 0.88, 1, 0.12])
    ax_h.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1, boxstyle="square",
        facecolor="#BF360C", edgecolor="none", transform=ax_h.transAxes))
    ax_h.text(0.5, 0.42, "Lo que el análisis afirma — y lo que NO afirma",
              ha="center", va="center", fontsize=14, fontweight="bold",
              color="white", transform=ax_h.transAxes)

    ax = _ax(fig, [0.09, 0.06, 0.82, 0.80])
    y = 0.97

    y = _pull_quote(ax,
        "Una anomalía estadística es una señal de atención, no una condena.",
        y, color=N, bg=LN, h=0.065)
    y -= 0.01

    # Dos columnas: SÍ afirma / NO afirma
    ax.text(0.0, y, "Este análisis SÍ establece:", ha="left", va="top",
            fontsize=10.5, fontweight="bold", color=VE, transform=ax.transAxes)
    ax.text(0.52, y, "Este análisis NO establece:", ha="left", va="top",
            fontsize=10.5, fontweight="bold", color=R, transform=ax.transAxes)
    y -= 0.04

    afirma = [
        "Que el crecimiento patrimonial de estas personas es estadísticamente inusual respecto a los demás servidores del conjunto analizado.",
        "Que la tasa de crecimiento (CAGR) declarada excede lo que cualquier instrumento financiero convencional puede generar.",
        "Que el patrimonio final es desproporcionado respecto al ingreso anual declarado por el propio servidor.",
        "Que los casos ameritan atención prioritaria si una autoridad competente decide iniciar una investigación.",
        "Que los datos provienen de fuentes oficiales públicas (PDN Sistema 1).",
    ]
    no_afirma = [
        "Que estas personas cometieron enriquecimiento ilícito o algún delito.",
        "Que la causa del crecimiento patrimonial es ilegítima (puede haber herencias, errores de datos, activos legítimos preexistentes).",
        "Que los datos de la PDN son exactos (puede haber errores de captura).",
        "Que la identidad de los servidores detectados coincide exactamente con personas reales (el identificador es nombre+institución, no RFC).",
        "Ninguna conclusión de responsabilidad legal, penal o administrativa.",
    ]
    ya, yb = y, y
    for txt in afirma:
        ya = _bul(ax, txt, 0.0, ya, fs=8.5, color=G)
        ya -= 0.005
    for txt in no_afirma:
        chars = int(0.45 * 108)
        for line in textwrap.fill(txt, width=chars).split("\n"):
            ax.text(0.52, yb, f"  \u2022  {line}", ha="left", va="top",
                    fontsize=8.5, color=G, transform=ax.transAxes)
            yb -= 0.040
        yb -= 0.005

    y = min(ya, yb) - 0.02

    ax.plot([0,1], [y, y], color="#EEEEEE", linewidth=0.5, transform=ax.transAxes)
    y -= 0.02

    y = _sec(ax, "Marco legal aplicable en México", y, color=A)
    y = _txt(ax, (
        "El enriquecimiento ilícito está tipificado en el artículo 224 del Código Penal "
        "Federal. La investigación de esta figura delictiva corresponde a la Fiscalía "
        "General de la República (FGR) o a sus homólogas estatales. "
        "La Secretaría de la Función Pública (SFP) puede iniciar procedimientos "
        "administrativos de responsabilidad. Los resultados de este análisis pueden "
        "ser insumo para una denuncia formal, que deberá acompañarse de medios de "
        "prueba adicionales (documentos notariales, registros catastrales, "
        "estados de cuenta) para sustentar una investigación."
    ), 0, y, lh=0.036)
    y -= 0.01

    _caja(ax, 0, y, 1.0, 0.12, LV, VE,
          "Recomendación para autoridades",
          "Los 20 casos de este reporte deben ser revisados por la SFP o la FGR "
          "para determinar si el crecimiento patrimonial tiene una explicación documentada "
          "(herencias con escrituras, inversiones previas, activos transferidos, etc.). "
          "Si no existe documentación que lo justifique, procede la investigación formal "
          "conforme a los artículos 32 y 33 de la LGRA y el artículo 224 del CPF.")

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Marco legal")


# ══════════════════════════════════════════════════════════════════════════════
# LO QUE FALTA
# ══════════════════════════════════════════════════════════════════════════════

def p_faltante(pdf):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")

    ax_h = _ax(fig, [0, 0.88, 1, 0.12])
    ax_h.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1, boxstyle="square",
        facecolor="#37474F", edgecolor="none", transform=ax_h.transAxes))
    ax_h.text(0.5, 0.42, "Limitaciones y lo que falta: hacia el Experimento 2",
              ha="center", va="center", fontsize=14, fontweight="bold",
              color="white", transform=ax_h.transAxes)

    ax = _ax(fig, [0.09, 0.06, 0.82, 0.80])
    y = 0.97

    faltante = [
        (R, LR, "1. El SABG no está incluido",
         "El archivo de la Secretaría de la Función Pública pesa 2.1 GB y contiene "
         "a los funcionarios de la administración federal central — probablemente los de "
         "mayor riesgo. Su exclusión sesga los resultados hacia entidades federativas. "
         "Solución: procesar en chunks de 10,000 registros o usar Dask."),
        (N, LN, "2. Sin valor monetario en inversiones",
         "Las acciones, CETES, fondos de inversión y otros activos financieros "
         "declarados en el Sistema 1 no tienen valor en los datos — solo el tipo. "
         "Esto subestima el patrimonio real, especialmente de funcionarios de alto nivel. "
         "Solución a largo plazo: solicitar a la PDN que incluya este campo."),
        (A, LA, "3. Sin identificador único (RFC/CURP)",
         "El identificador nombre+institución puede colapsar a dos personas diferentes "
         "o generar trayectorias fantasma. En el Experimento 2, el cruce con el "
         "Sistema 3 (Sancionados) puede proporcionar RFC para validar identidades."),
        (A, LA, "4. Sin ajuste por inflación",
         "Un patrimonio de $10M en 2021 y $15M en 2025 no es el mismo crecimiento "
         "real que $10M a $15M en 1995 a 2000. Los valores deben deflactarse con el "
         "INPC del INEGI para comparaciones temporales más precisas."),
        (VE, LV, "5. Sin validación del modelo",
         "No existen etiquetas de 'enriquecimiento ilícito confirmado' para medir "
         "la precisión del algoritmo. El Experimento 2 debe cruzar resultados "
         "con el padrón de servidores sancionados del Sistema 3 para estimar "
         "si el modelo detecta casos que ya fueron investigados."),
        (VE, LV, "6. Sin integración con otros sistemas",
         "Los Sistemas 2 (Conflicto de Intereses) y 3 (Sancionados) de la PDN, "
         "junto con Compranet, permitirían correlacionar el crecimiento patrimonial "
         "con contratos públicos, participación en empresas y sanciones previas."),
    ]

    cx_arr = [0, 0.51, 0, 0.51, 0, 0.51]
    cy_arr = [y - 0.01, y - 0.01, y - 0.155, y - 0.155, y - 0.30, y - 0.30]
    for i, (borde, bg, titulo, cuerpo) in enumerate(faltante):
        _caja(ax, cx_arr[i], cy_arr[i], 0.47, 0.135, bg, borde, titulo, cuerpo,
              fs_titulo=9, fs_cuerpo=8.3)
    y -= 0.44

    y = _sec(ax, "Qué sí funciona bien en esta versión", y, color=VE)
    y = _bul(ax, "El pipeline de ingesta y limpieza de JSON.gz funciona correctamente para los 23 archivos incluidos.", 0, y, fs=9)
    y = _bul(ax, "Isolation Forest produce rankings estables y reproducibles con random_state fijo.", 0, y, fs=9)
    y = _bul(ax, "Las cinco features capturan aspectos complementarios de la anomalía patrimonial.", 0, y, fs=9)
    y = _bul(ax, "El ratio patrimonio/ingresos es una señal de alerta de primer nivel, simple e interpretable.", 0, y, fs=9)

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Limitaciones y experimento 2")


# ══════════════════════════════════════════════════════════════════════════════
# CONCLUSIONES NARRATIVAS
# ══════════════════════════════════════════════════════════════════════════════

def p_conclusiones(pdf, st):
    fig = plt.figure(figsize=A4); fig.patch.set_facecolor("white")

    ax_h = _ax(fig, [0, 0.88, 1, 0.12])
    ax_h.add_patch(mpatches.FancyBboxPatch((0,0), 1, 1, boxstyle="square",
        facecolor="#1A237E", edgecolor="none", transform=ax_h.transAxes))
    ax_h.text(0.5, 0.72, "EPÍLOGO", ha="center", va="top", fontsize=9,
              color="#7986CB", fontweight="bold", transform=ax_h.transAxes)
    ax_h.text(0.5, 0.42, "Conclusiones: lo que los números dicen",
              ha="center", va="center", fontsize=15, fontweight="bold",
              color="white", transform=ax_h.transAxes)

    ax = _ax(fig, [0.09, 0.06, 0.82, 0.80])
    y = 0.97

    y = _txt(ax, (
        "Comenzamos con una pregunta: ¿puede un algoritmo señalar lo que ningún auditor "
        "puede revisar manualmente? Este prototipo demuestra que sí. "
        "Con datos públicos, herramientas de código abierto y una metodología reproducible, "
        "identificamos 20 trayectorias patrimoniales que no cuadran matemáticamente con "
        "los ingresos declarados por los propios servidores."
    ), 0, y, lh=0.040, fs=10)

    y = _pull_quote(ax,
        f"El caso más extremo: patrimonio de ${st['pat_max']/1e6:,.0f}M para un cargo operativo.\n"
        f"Ratio máximo: {st['ratio_max']:,.0f} veces el ingreso anual declarado.",
        y, color=R, bg=LR, h=0.080)

    y = _txt(ax, (
        "Estos números no prueban nada por sí solos. Lo que sí hacen es "
        "convertir lo intuitivo en cuantificable: la sensación de 'esto no cuadra' "
        "se vuelve un número preciso, comparable, replicable. "
        "Un investigador humano puede ahora priorizar su tiempo donde más importa."
    ), 0, y, lh=0.038)
    y -= 0.01

    conclusiones = [
        ("La herramienta funciona, y es solo el principio",
         "Este prototipo procesa 23 de los más de 35 archivos disponibles. "
         "Con el SABG incluido, cruzando los tres Sistemas de la PDN y "
         "ajustando por inflación, el análisis puede ser significativamente más poderoso. "
         "El código es público: cualquier investigador puede extenderlo."),
        ("La calidad de los datos importa tanto como el algoritmo",
         "Si los datos de la PDN tienen errores de captura sistemáticos "
         "(como parece ser el caso en Jalisco), el algoritmo los detectará también como anomalías. "
         "Mejorar la calidad del registro en la plataforma es tan urgente "
         "como desarrollar herramientas de análisis."),
        ("La transparencia tiene sentido cuando se usa",
         "México tiene una de las plataformas de declaraciones patrimoniales más "
         "completas de América Latina. Los datos están disponibles. La tecnología también. "
         "Lo que falta es el uso sistemático de ambos para el fin para el que fueron creados: "
         "la rendición de cuentas efectiva."),
    ]
    for titulo, cuerpo in conclusiones:
        ax.text(0.0, y, titulo, ha="left", va="top", fontsize=10,
                fontweight="bold", color=A, transform=ax.transAxes)
        y = _txt(ax, cuerpo, 0.02, y - 0.030, w=0.88, lh=0.036, fs=9.2)
        y -= 0.01

    ax.plot([0,1], [y, y], color="#EEEEEE", linewidth=0.5, transform=ax.transAxes)
    y -= 0.02

    ax.text(0.5, y, "Código fuente completo y datos de este análisis:",
            ha="center", va="top", fontsize=9, color=G, transform=ax.transAxes)
    y -= 0.04
    ax.text(0.5, y, REPO_URL, ha="center", va="top", fontsize=11,
            fontweight="bold", color=A, transform=ax.transAxes)
    y -= 0.04
    ax.text(0.5, y,
            f"Este trabajo es un prototipo experimental de detección estadística. "
            f"{FECHA}  ·  Datatón 2025 PDN.",
            ha="center", va="top", fontsize=8, color="gray",
            style="italic", transform=ax.transAxes)

    _footer(fig)
    pdf.savefig(fig, bbox_inches="tight"); plt.close()
    print("  [OK] Conclusiones")


# ══════════════════════════════════════════════════════════════════════════════
# EJECUCIÓN PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def g_ranking(df):
    dp = df.sort_values("score_anomalia").copy()
    dp["label"] = dp.apply(
        lambda r: f"{str(r['nombre_completo'])[:26]}  ·  {str(r['cargo'])[:20]}", axis=1)
    dp = dp.sort_values("score_anomalia", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    fig.patch.set_facecolor("white"); ax.set_facecolor("#FAFAFA")
    bars = ax.barh(dp["label"], dp["score_anomalia"],
                   color=[R if i < 5 else N if i < 10 else A for i in range(len(dp))],
                   alpha=0.85, edgecolor="none")
    for bar, val in zip(bars, dp["score_anomalia"]):
        ax.text(val - 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", ha="right", fontsize=6.5, color="white")
    ax.set_title("Ranking de anomalía patrimonial — Top 20 servidores públicos\n"
                 "(Isolation Forest · Score más negativo = más inusual estadísticamente)",
                 fontsize=10.5, fontweight="bold", pad=12)
    ax.set_xlabel("Score de Anomalía (Isolation Forest)", fontsize=9)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.invert_yaxis(); ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    p1 = mpatches.Patch(color=R, label="Top 5 (más anómalos)")
    p2 = mpatches.Patch(color=N, label="Posiciones 6-10")
    p3 = mpatches.Patch(color=A, label="Posiciones 11-20")
    ax.legend(handles=[p1,p2,p3], fontsize=8, loc="lower right")
    plt.tight_layout(); return fig

def g_cagr(df):
    dp = df.dropna(subset=["cagr_f"]).sort_values("score_anomalia").copy()
    dp["label"] = dp["nombre_completo"].str[:30]
    dp = dp.sort_values("cagr_f", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    fig.patch.set_facecolor("white"); ax.set_facecolor("#FAFAFA")
    colores = [R if v > 1 else N if v > 0 else A for v in dp["cagr_f"]]
    ax.barh(dp["label"], dp["cagr_f"] * 100, color=colores, alpha=0.85)
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.axvline(15, color=VE, linestyle=":", linewidth=1.2, label="15% (inversión excelente)")
    ax.axvline(100, color=N, linestyle=":", linewidth=1.2, label="100% (duplicar en 1 año)")
    ax.set_title("CAGR Patrimonial — Top 20 Servidores\n"
                 "(Tasa de Crecimiento Anual Compuesta del Patrimonio Neto Declarado)",
                 fontsize=10.5, fontweight="bold")
    ax.set_xlabel("CAGR  (%)", fontsize=9)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax.invert_yaxis(); ax.tick_params(labelsize=7.5)
    ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8)
    plt.tight_layout(); return fig

def g_ratio(df):
    dp = df.dropna(subset=["ratio_f"]).sort_values("ratio_f", ascending=False).head(15).copy()
    dp["label"] = dp["nombre_completo"].str[:28]
    dp = dp.sort_values("ratio_f", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    fig.patch.set_facecolor("white"); ax.set_facecolor("#FAFAFA")
    colores = [R if v > 200 else N if v > 50 else A for v in dp["ratio_f"]]
    ax.barh(dp["label"], dp["ratio_f"], color=colores, alpha=0.87)
    for v_th, col_th, lbl_th in [(10, VE, "10x"), (50, N, "50x"), (200, R, "200x")]:
        ax.axvline(v_th, color=col_th, linestyle="--", linewidth=1.2, label=f"Umbral {lbl_th}")
    ax.set_title("Ratio Patrimonio / Ingreso Anual Declarado\n"
                 "(Cuántos años de ingreso equivale el patrimonio final)",
                 fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Veces el ingreso anual (ratio)", fontsize=9)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}x"))
    ax.invert_yaxis(); ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout(); return fig

def g_proyeccion(df):
    top5 = df.dropna(subset=["cagr_f"]).sort_values("score_anomalia").head(5).copy()
    fig, axes = plt.subplots(1, 5, figsize=(14, 5.5))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Proyección Patrimonial Extrapolada 2026–2028 — Top 5 Casos\n"
        "(Aplicando la CAGR histórica  ·  Solo ilustrativa, no predictiva)",
        fontsize=11, fontweight="bold")
    for idx, (ax, (_, r)) in enumerate(zip(axes, top5.iterrows())):
        cagr = r["cagr_f"]
        y0i, y1i = int(r["primer_anio"]), int(r["ultimo_anio"])
        p0i, p1i = r["pat_neto_inicial"], r["pat_neto_final"]
        anios_h, pats_h = serie_cagr(r)
        cap = min(cagr, 1.5)
        anios_p = list(range(y1i, y1i + 4))
        pats_p  = [p1i * (1 + cap) ** i for i in range(4)]
        ax.plot(anios_h, [p/1e6 for p in pats_h], marker="o", color=A,
                linewidth=2, markersize=5, label="Histor.")
        ax.plot(anios_p, [p/1e6 for p in pats_p], marker="s", color=R,
                linewidth=2, linestyle="--", markersize=5, label="Proyec.")
        ax.axvline(y1i, color="gray", linewidth=0.8, linestyle=":")
        ax.fill_between(anios_p, [p/1e6 for p in pats_p], alpha=0.12, color=R)
        nombre_c = str(r["nombre_completo"])[:18]
        ax.set_title(f"{nombre_c}\nCAGR: {cagr*100:.0f}%", fontsize=7.5, fontweight="bold")
        ax.set_xlabel("Año", fontsize=7)
        ax.set_ylabel("Patrimonio\n(M MXN)", fontsize=6.5)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
        ax.tick_params(labelsize=6.5); ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if idx == 0: ax.legend(fontsize=6)
    plt.tight_layout(); return fig

def tabla_top20(df):
    top = df.head(20).copy()
    top["Patrimonio"] = top["pat_neto_final"].apply(
        lambda x: f"${x/1e6:,.1f}M" if pd.notna(x) else "N/A")
    top["Nombre"] = top["nombre_completo"].str[:26]
    top["Cargo"]  = top["cargo"].str[:22]
    top["Ent."]   = top["entidad"].str[:12]
    top["CAGR"]   = top["cagr_f"].apply(lambda x: f"{x*100:.0f}%" if pd.notna(x) else "N/A")
    top["Ratio"]  = top["ratio_pat_ingreso"].apply(lambda x: str(x)[:7])
    top["Score"]  = top["score_anomalia"].apply(lambda x: f"{x:.4f}")
    cols = ["Nombre","Cargo","Ent.","Patrimonio","CAGR","Ratio","Score"]
    fig, ax = plt.subplots(figsize=(8.5, 9.0))
    fig.patch.set_facecolor("white"); ax.axis("off")
    ax.set_title("Tabla 1. Los 20 servidores con mayor anomalía patrimonial detectada",
                 fontsize=11, fontweight="bold", color=G, pad=12)
    tbl = ax.table(cellText=top[cols].values, colLabels=cols,
                   loc="center", cellLoc="left")
    tbl.auto_set_font_size(False); tbl.set_fontsize(7.2); tbl.scale(1, 1.55)
    widths = [0.29, 0.22, 0.10, 0.11, 0.09, 0.09, 0.09]
    for ci, cw in enumerate(widths):
        for ri in range(21): tbl[ri, ci].set_width(cw)
    for ci in range(7):
        tbl[0, ci].set_facecolor("#1A237E")
        tbl[0, ci].set_text_props(color="white", fontweight="bold")
    for ri in range(1, 6):
        for ci in range(7):
            tbl[ri, ci].set_facecolor(LR)
    for ri in range(6, 21):
        bg = "#F5F5F5" if ri % 2 == 0 else "white"
        for ci in range(7): tbl[ri, ci].set_facecolor(bg)
    plt.tight_layout(); return fig


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("REPORTE NARRATIVO — Evolución Patrimonial PDN S1")
    print("=" * 65)

    RESULTADOS_DIR.mkdir(exist_ok=True)
    df = cargar()

    conteo_ent = df["entidad"].value_counts()
    st = {
        "n": len(df),
        "entidades_top":   conteo_ent.index[0],
        "entidades_top_n": int(conteo_ent.iloc[0]),
        "cagr_max":  df["cagr_f"].max() * 100,
        "pat_max":   df["pat_neto_final"].max(),
        "ratio_max": df["ratio_f"].dropna().max(),
        "ratio_med": df["ratio_f"].dropna().median(),
    }

    ruta_pdf = RESULTADOS_DIR / "reporte_narrativo.pdf"
    print(f"\nGenerando -> {ruta_pdf}\n")

    with PdfPages(ruta_pdf) as pdf:
        # Portada y estructura narrativa
        p_portada(pdf)
        p_prologo(pdf)
        p_fuente_datos(pdf)
        p_cinco_senales(pdf)
        p_metodo(pdf)
        p_panorama(pdf, df, st)

        # Casos de estudio individuales (top 5)
        for num, (_, row) in enumerate(df.head(5).iterrows(), 1):
            p_caso(pdf, num, row,
                   titulo_sec=f"CAPÍTULO {4 + num}")

        # Análisis del conjunto
        p_patrones(pdf, df)

        # Tabla completa
        fig = tabla_top20(df)
        pdf.savefig(fig, bbox_inches="tight"); plt.close()
        print("  [OK] Tabla Top 20")

        # Gráficas con captions
        for fig_fn, caption in [
            (lambda: g_ranking(df),
             "El eje X muestra el score continuo de Isolation Forest. Los 5 primeros "
             "(rojo) son estadísticamente los más alejados del comportamiento típico. "
             "Las posiciones 6-10 (naranja) también presentan señales de alerta significativas."),
            (lambda: g_cagr(df),
             "La línea verde punteada (15%) representa el límite de un fondo de inversión "
             "de muy alto rendimiento. La línea naranja (100%) significa duplicar el "
             "patrimonio en un año. La mayoría de los casos superan ambas referencias."),
            (lambda: g_ratio(df),
             "El ratio indica cuántos años de ingreso equivale el patrimonio. "
             "Un valor de 10x ya es elevado; valores de 200x o más son "
             "imposibles de explicar únicamente mediante ahorro de ingresos declarados."),
            (lambda: g_proyeccion(df),
             "Extrapolación de la CAGR histórica a 2026-2028. "
             "Solo ilustrativa: sirve para visualizar la magnitud del crecimiento "
             "si las tendencias observadas continuaran. "
             "La proyección está limitada a una CAGR máxima de 150% para visualización."),
        ]:
            fig = fig_fn()
            _caption(fig, caption)
            pdf.savefig(fig, bbox_inches="tight"); plt.close()

        # PNGs existentes
        for p_png, cap in [
            (RESULTADOS_DIR / "distribucion_cagr.png",
             "Distribución de CAGR en todo el universo analizado. Los servidores 'normales' "
             "(azul) se concentran en una banda estrecha. Los 'anómalos' (rojo) forman "
             "una cola extrema hacia la derecha que confirma la relevancia del modelo."),
            (RESULTADOS_DIR / "scatter_patrimonio_ingreso.png",
             "Cada punto es un servidor público. Los puntos rojos (anómalos) se separan "
             "visualmente del grupo azul (normales), especialmente en el eje vertical "
             "(patrimonio elevado con ingresos relativamente bajos)."),
        ]:
            if p_png.exists():
                fig = _png(p_png); _caption(fig, cap)
                pdf.savefig(fig, bbox_inches="tight"); plt.close()
                print(f"  [OK] {p_png.name}")

        for p_png in sorted(RESULTADOS_DIR.glob("anomalo_*.png"))[:5]:
            fig = _png(p_png)
            _caption(fig, (
                "Panel izquierdo: evolución del patrimonio neto declarado año a año. "
                "Panel derecho: comparación entre patrimonio neto (azul) e ingresos anuales (verde) "
                "por año. La desproporción entre ambas barras es la señal visual de la anomalía."
            ))
            pdf.savefig(fig, bbox_inches="tight"); plt.close()

        # Páginas finales
        p_legal(pdf)
        p_faltante(pdf)
        p_conclusiones(pdf, st)

    print(f"\n{'='*65}")
    print(f"COMPLETADO: {ruta_pdf.resolve()}")
    print(f"{'='*65}")
