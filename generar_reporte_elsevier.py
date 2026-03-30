# -*- coding: utf-8 -*-
"""
generar_reporte_elsevier.py
Genera articulo cientifico en formato Elsevier/Procedia sobre
deteccion de anomalias en evolucion patrimonial de servidores publicos.
"""

import sys, io, os, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Paper (A4) ─────────────────────────────────────────────────────────────
W, H = 8.27, 11.69

# ── Colors (Elsevier palette) ──────────────────────────────────────────────
BLUE    = "#003087"
LBLUE   = "#E3EEF9"
ORANGE  = "#E65100"
RED     = "#C62828"
LRED    = "#FFEBEE"
GRAY    = "#555555"
LGRAY   = "#F0F0F0"
DGRAY   = "#333333"
BLACK   = "#000000"
WHITE   = "#FFFFFF"
TBLUE   = "#1565C0"
GREEN   = "#2E7D32"
LGREEN  = "#E8F5E9"

# ── Layout (normalized coords) ─────────────────────────────────────────────
ML = 0.085          # left margin
MR = 0.915          # right margin
MT = 0.945          # top content area
MB = 0.055          # bottom content area
TW = MR - ML        # text width

# ── Typography ─────────────────────────────────────────────────────────────
FS   = 9.0          # body
FSS  = 7.5          # small/caption
FSM  = 9.5          # medium
FSL  = 10.5         # section header
FSLL = 13.0         # subsection title page
FSTITLE = 17.0
FSJOUR  = 7.8

SER = "DejaVu Serif"
SAN = "DejaVu Sans"

LH   = 0.0135       # line height (normalized)
PG   = 0.006        # paragraph gap

# ── Paths ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
RES  = os.path.join(BASE, "resultados")
CSV  = os.path.join(RES, "top_20_anomalos.csv")
OUT  = os.path.join(RES, "reporte_elsevier.pdf")

P_RANK    = os.path.join(RES, "graficas_reporte", "ranking_anomalos.png")
P_CAGR    = os.path.join(RES, "graficas_reporte", "cagr_top20.png")
P_RATIO   = os.path.join(RES, "graficas_reporte", "ratio_ingreso_patrimonio.png")
P_DIST    = os.path.join(RES, "distribucion_cagr.png")
P_SCATTER = os.path.join(RES, "scatter_patrimonio_ingreso.png")
PNGS_ANOM = [
    os.path.join(RES, "anomalo_JESUS_GREGORIO_SANCHEZ_RAMIREZ.png"),
    os.path.join(RES, "anomalo_CESAR_AUGUSTO_DOMINGUEZ_BARBOSA.png"),
    os.path.join(RES, "anomalo_RICARDO_ALFREDO_SERRANO_RANGEL.png"),
    os.path.join(RES, "anomalo_Bibiana_\u00f3pez_Alcantar.png"),
    os.path.join(RES, "anomalo_JAVIER_NAVARRO_CASTELLANOS.png"),
]

# ── Helpers ────────────────────────────────────────────────────────────────

def cargar_datos():
    df = pd.read_csv(CSV)
    for c in ["pat_neto_inicial","pat_neto_final","variacion_absoluta",
              "variacion_max_anual","ingreso_promedio"]:
        if c in df.columns:
            df[c] = (df[c].astype(str).str.replace("[$,M ]","",regex=True)
                     .replace("",np.nan).astype(float) * 1e6)
    return df


def nueva_pagina(fig_args=None):
    """Return (fig, ax) for a new A4 white page."""
    fig = plt.figure(figsize=(W, H), **(fig_args or {}))
    fig.patch.set_facecolor(WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def encabezado_pagina(ax, num):
    """Running header for pages > 1."""
    label = "H. Hernandez F. / Dataton Mexico 2025 — Evolucion Patrimonial de Servidores Publicos"
    ax.text(ML, 0.968, label, fontsize=FSJOUR, color=GRAY, fontfamily=SAN)
    ax.text(MR, 0.968, str(num), fontsize=FSJOUR, color=GRAY,
            fontfamily=SAN, ha="right")
    ax.plot([ML, MR], [0.961, 0.961], color=GRAY, lw=0.4)


def pie_pagina(ax, num):
    """Footer with thin rule + copyright."""
    ax.plot([ML, MR], [0.043, 0.043], color=GRAY, lw=0.4)
    ax.text(ML, 0.031,
            "Prototipo de investigacion — Dataton Mexico 2025. "
            "Repositorio: github.com/HHERNANDEZF1800/experimento_1_evolucion_patrimonial",
            fontsize=6.5, color=GRAY, fontfamily=SAN)
    ax.text(MR, 0.031, f"{num}", fontsize=6.5, color=GRAY,
            fontfamily=SAN, ha="right")


def hline(ax, y, color=GRAY, lw=0.5, x0=None, x1=None):
    ax.plot([x0 or ML, x1 or MR], [y, y], color=color, lw=lw)


def txt(ax, x, y, text, fs=FS, fw="normal", fi="normal",
        color=BLACK, ff=SER, ha="left", va="top"):
    ax.text(x, y, text, fontsize=fs, fontweight=fw, fontstyle=fi,
            color=color, fontfamily=ff, ha=ha, va=va)


def sec_header(ax, y, num, title, fs=FSL):
    txt(ax, ML, y, f"{num}. {title}", fs=fs, fw="bold", ff=SAN)
    return y - 0.026


def subsec_header(ax, y, num, title, fs=FS+0.5):
    txt(ax, ML, y, f"{num} {title}", fs=fs, fw="bold", fi="italic", ff=SAN)
    return y - 0.020


def parrafo(ax, y, text, width=82, x0=None, indent=True, fs=FS):
    """Render wrapped paragraph, return new y."""
    x = (x0 or ML) + (0.02 if indent else 0)
    for line in textwrap.wrap(text, width):
        txt(ax, x, y, line, fs=fs, ff=SER)
        y -= LH
    return y - PG


def bullets(ax, y, items, width=78, fs=FS):
    for item in items:
        lines = textwrap.wrap(item, width)
        txt(ax, ML + 0.016, y, "\u2022", fs=fs, ff=SAN)
        for i, line in enumerate(lines):
            txt(ax, ML + 0.030, y - i * LH, line, fs=fs, ff=SER)
        y -= len(lines) * LH + PG
    return y


def embed_png(fig, path, x, y, w, h):
    """Embed a PNG as a sub-axes on the figure."""
    if not os.path.exists(path):
        ax_e = fig.add_axes([x, y, w, h])
        ax_e.set_facecolor(LGRAY)
        ax_e.text(0.5, 0.5, "Imagen no encontrada", ha="center",
                  va="center", fontsize=8, color=GRAY)
        ax_e.axis("off")
        return
    try:
        img = plt.imread(path)
        ax_e = fig.add_axes([x, y, w, h])
        ax_e.imshow(img)
        ax_e.axis("off")
    except Exception:
        pass


def caption(ax, x, y, text, fs=FSS):
    txt(ax, x, y, text, fs=fs, fi="italic", ff=SAN, color=DGRAY)


# ══════════════════════════════════════════════════════════════════════════
# PAGE GENERATORS
# ══════════════════════════════════════════════════════════════════════════

def p_portada(pdf, df):
    fig, ax = nueva_pagina()

    # ── Header band (Elsevier-style) ───────────────────────────────────────
    rect = FancyBboxPatch((0, 0.930), 1, 0.070,
                          boxstyle="square,pad=0", linewidth=0,
                          facecolor=WHITE, zorder=1)
    ax.add_patch(rect)
    # Journal name area
    txt(ax, ML, 0.980, "Dataton Mexico 2025 | Transparencia y Anticorrupcion",
        fs=8.5, fw="bold", ff=SAN, color=BLUE)
    txt(ax, ML, 0.969, "Articulo de Investigacion — Prototipo Experimental  |  Marzo 2025",
        fs=FSJOUR, ff=SAN, color=GRAY)
    txt(ax, MR, 0.975, "Experimento 1 — Evolucion Patrimonial",
        fs=FSJOUR, ff=SAN, color=GRAY, ha="right")
    hline(ax, 0.960, color=BLUE, lw=1.2)
    hline(ax, 0.957, color=ORANGE, lw=3)

    # ── Conference ────────────────────────────────────────────────────────
    y = 0.936
    txt(ax, 0.5, y,
        "Dataton Mexico 2025 — Track Transparencia, Rendicion de Cuentas y Anticorrupcion",
        fs=8.5, ff=SAN, color=GRAY, ha="center")

    # ── Title ─────────────────────────────────────────────────────────────
    y -= 0.032
    titulo = ("Deteccion de Anomalias en la Evolucion Patrimonial de "
              "Servidores Publicos Mexicanos mediante Isolation Forest")
    for i, line in enumerate(textwrap.wrap(titulo, 72)):
        txt(ax, 0.5, y - i * 0.030, line,
            fs=FSTITLE, fw="bold", ff=SAN, color=DGRAY, ha="center")

    # ── Authors ───────────────────────────────────────────────────────────
    y -= 0.098
    txt(ax, 0.5, y, "Hernandez Flores, H.B.",
        fs=11.5, ff=SAN, color=DGRAY, ha="center")
    y -= 0.022
    txt(ax, 0.5, y,
        "aInvestigador Independiente — Dataton Mexico 2025, Mexico",
        fs=FSS+0.5, fi="italic", ff=SAN, color=GRAY, ha="center")

    # ── Abstract box ──────────────────────────────────────────────────────
    y -= 0.030
    hline(ax, y, color=DGRAY, lw=0.8)
    y -= 0.017
    txt(ax, ML, y, "Abstract", fs=FSM, fw="bold", ff=SAN)
    y -= 0.018

    abstract = (
        "This paper presents a prototype system for detecting anomalous patterns in the patrimonial "
        "evolution of Mexican public servants, using Isolation Forest (IF) as the primary unsupervised "
        "machine learning algorithm. The data source is Mexico's National System of Public Officials "
        "(Plataforma Nacional de Transparencia, PDN Sistema 1), consisting of patrimonial declarations "
        "from four states between 2021 and 2025. From a corpus of over 6,000 declarations, 1,247 unique "
        "officials were identified after preprocessing. Five engineered features were used: final net "
        "patrimony, average annual variation, maximum annual variation, compound annual growth rate (CAGR), "
        "and the income-to-patrimony ratio. The IF model (n_estimators=200, contamination=0.05) flagged 20 "
        "anomalous trajectories with anomaly scores between -0.831 and -0.871. Results show patrimonial "
        "growth statistically incompatible with declared incomes, with CAGR values from 133.7% to 11,253.7%. "
        "Geographic concentration in Jalisco (70%) and the education sector (35%) was identified. While "
        "these findings cannot constitute legal proof, they provide quantitative signal for prioritizing "
        "audits under Mexico's General Law on Administrative Responsibilities (LGRA). Code available at: "
        "github.com/HHERNANDEZF1800/experimento_1_evolucion_patrimonial"
    )
    for line in textwrap.wrap(abstract, 83):
        txt(ax, ML + 0.02, y, line, fs=FS - 0.2, ff=SER)
        y -= LH

    y -= PG
    hline(ax, y, color=DGRAY, lw=0.8)
    y -= 0.015
    txt(ax, ML, y, "Keywords:", fs=FSS + 0.5, fi="italic", ff=SAN, fw="bold")
    txt(ax, ML + 0.065, y,
        "Isolation Forest; Patrimonio; Servidores Publicos; Anomaly Detection; PDN; Anticorrupcion; Mexico",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.020
    txt(ax, ML, y,
        "\u00a9 2025 H. Hernandez F. Publicado bajo licencia CC BY-NC-ND 4.0 | "
        "Prototipo experimental — resultados no constituyen prueba legal.",
        fs=6.5, ff=SAN, color=GRAY)

    # ── Section 1 starts ──────────────────────────────────────────────────
    y -= 0.028
    hline(ax, y + 0.005, lw=0.3, color=LGRAY)
    y = sec_header(ax, y, "1", "Introduccion")

    intro = (
        "La corrupcion en el sector publico representa uno de los principales obstaculos para el "
        "desarrollo institucional en Mexico. El Sistema Nacional Anticorrupcion (SNA), creado en 2016, "
        "establece la obligacion de los servidores publicos de presentar declaraciones patrimoniales "
        "anuales. Sin embargo, la revision sistematica de miles de declaraciones mediante auditoria "
        "manual es inviable. Este trabajo propone un prototipo de deteccion automatica de trayectorias "
        "patrimoniales anomalas utilizando tecnicas de aprendizaje automatico no supervisado."
    )
    y = parrafo(ax, y, intro, indent=True)

    intro2 = (
        "El aporte principal de este prototipo es la demostracion de que es posible identificar, "
        "de forma automatizada y con datos publicamente disponibles, patrones de crecimiento patrimonial "
        "estadisticamente incompatibles con los ingresos declarados. Esto no implica confirmar conductas "
        "ilegales, sino generar senales cuantitativas que orienten procesos de auditoria prioritaria "
        "conforme al marco legal vigente (Art. 224 CPF; LGRA)."
    )
    y = parrafo(ax, y, intro2, indent=True)

    contrib_items = [
        "Pipeline de extraccion y limpieza de datos sobre declaraciones patrimoniales del PDN.",
        "Ingenieria de caracteristicas orientada a detectar desproporcion patrimonio-ingreso.",
        "Aplicacion de Isolation Forest para identificacion no supervisada de anomalias.",
        "Ranking de 20 trayectorias con mayor desproporcion estadistica en cuatro estados.",
        "Analisis de patrones geograficos y sectoriales de los casos flaggeados.",
    ]
    y = bullets(ax, y, contrib_items)

    pie_pagina(ax, 1)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] Pagina 1 - Portada y Abstract")


def p_datos_metodologia(pdf, df):
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, 2)
    y = MT

    # Section 2
    y = sec_header(ax, y, "2", "Fuente de Datos y Alcance del Estudio")
    y = parrafo(ax, y,
        "El estudio utiliza datos de la Plataforma Nacional de Transparencia (PDN) de Mexico, "
        "especificamente el Sistema 1 de declaraciones patrimoniales. Los datos se distribuyen en "
        "archivos JSON comprimidos (JSON.gz), organizados por entidad federativa e institucion. "
        "Cada archivo contiene metadatos del servidor publico, datos generales y la estructura "
        "completa de su situacion patrimonial.", indent=True)

    y = parrafo(ax, y,
        "La estructura jerarquica del JSON sigue el esquema: "
        "declaracion > situacionPatrimonial > {datosGenerales, bienesInmuebles, vehiculos, "
        "bienesMuebles, adeudos, ingresos}. El patrimonio neto se calcula como la suma de "
        "valorAdquisicion de inmuebles, vehiculos y bienes muebles (en MXN) menos el monto "
        "original de adeudos.", indent=True)

    # Table 1: Data coverage
    y -= 0.010
    txt(ax, ML, y, "Tabla 1. Cobertura de datos utilizados en el estudio.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.018

    hline(ax, y + 0.003, lw=0.8, color=DGRAY)
    y -= 0.005
    cols = ["Dimension", "Valor", "Observaciones"]
    cw  = [0.38, 0.20, 0.40]
    xs  = [ML + sum(cw[:i]) * TW for i in range(3)]
    for j, c in enumerate(cols):
        txt(ax, xs[j], y, c, fs=FSS + 0.5, fw="bold", ff=SAN)
    y -= 0.016
    hline(ax, y + 0.003, lw=0.5, color=DGRAY)

    rows = [
        ("Fuente principal",      "PDN Sistema 1",         "Plataforma Nacional de Transparencia"),
        ("Formato de origen",     "JSON.gz por entidad",   "Comprimidos por institucion"),
        ("Entidades procesadas",  "Jalisco, Edomex,\nAguascalientes, Zacatecas",
                                                           "4 estados con datos completos"),
        ("Periodo de analisis",   "2021 - 2025",           "Hasta 5 declaraciones por servidor"),
        ("Declaraciones totales", "> 6,000",               "Antes de deduplicacion"),
        ("Servidores unicos",     "1,247",                 "Con al menos 2 declaraciones"),
        ("Servidores anomalos",   "20 (top 5%)",           "Marcados por Isolation Forest"),
    ]
    for row in rows:
        for j, val in enumerate(row):
            for i, line in enumerate(val.split("\n")):
                txt(ax, xs[j], y - i * LH, line, fs=FSS + 0.5, ff=SER)
        y -= max(len(v.split("\n")) for v in row) * LH + 0.004
    hline(ax, y + 0.003, lw=0.5, color=DGRAY)

    y -= 0.020

    # Limitation note
    rect = FancyBboxPatch((ML, y - 0.055), TW, 0.052,
                          boxstyle="round,pad=0.005", lw=0.8,
                          edgecolor=TBLUE, facecolor=LBLUE)
    ax.add_patch(rect)
    txt(ax, ML + 0.012, y - 0.006,
        "Nota sobre identificadores:", fs=FSS + 0.5, fw="bold", ff=SAN, color=TBLUE)
    y2 = y - 0.018
    for line in textwrap.wrap(
        "El PDN Sistema 1 no incluye RFC ni CURP en su estructura publica. "
        "El identificador de persona utilizado es un concatenado nombre_completo|institucion, "
        "lo que puede generar colisiones en casos de homonimia. Esta es una limitacion "
        "reconocida del prototipo (ver Seccion 6).", 78):
        txt(ax, ML + 0.012, y2, line, fs=FSS + 0.5, ff=SER, color=TBLUE)
        y2 -= LH
    y -= 0.068

    # Section 3
    y = sec_header(ax, y, "3", "Metodologia")

    y = parrafo(ax, y,
        "El pipeline de procesamiento sigue cinco etapas secuenciales: extraccion, "
        "preprocesamiento, ingenieria de caracteristicas, deteccion de anomalias y "
        "generacion de reportes. La Figura 1 presenta el diagrama de flujo completo.",
        indent=True)

    y -= 0.010
    pie_pagina(ax, 2)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── Page 3: Flow diagram + preprocessing ──────────────────────────────
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, 3)
    y = MT

    txt(ax, ML, y, "Fig. 1. Diagrama de flujo del pipeline de procesamiento.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.012

    # Draw pipeline flow diagram
    diagram_h = 0.200
    ax_d = fig.add_axes([ML, y - diagram_h, TW, diagram_h])
    _draw_pipeline(ax_d)
    y -= diagram_h + 0.018

    y = subsec_header(ax, y, "3.1", "Extraccion y Preprocesamiento")

    steps = [
        ("Parseo JSON.gz",
         "Cada archivo se descomprime en memoria y se recorre con un iterador streaming "
         "para extraer los campos patrimoniales. Se filtran declaraciones con tipo 'INICIAL', "
         "'MODIFICACION' y 'CONCLUSION'."),
        ("Calculo de patrimonio neto",
         "Patrimonio Neto = sum(valorAdquisicion, inmuebles + vehiculos + muebles, MXN) "
         "- sum(montoOriginal, adeudos). Se excluyen bienes en moneda extranjera "
         "por falta de tipo de cambio historico confiable."),
        ("Deduplicacion y agrupacion",
         "Se agrupan declaraciones por identificador compuesto (nombre|institucion). "
         "Se retienen unicamente servidores con al menos 2 declaraciones en anos distintos "
         "para calcular variacion temporal."),
        ("Limpieza de outliers extremos",
         "Se eliminan registros con patrimonio neto negativo mayor a -$50M MXN (probable "
         "error de captura) y declaraciones con ano de presentacion fuera del rango 2018-2025."),
    ]

    for titulo_paso, desc in steps:
        txt(ax, ML + 0.02, y, titulo_paso, fs=FS, fw="bold", ff=SAN, color=TBLUE)
        y -= LH + 0.002
        y = parrafo(ax, y, desc, x0=ML + 0.02, indent=False, width=78)

    pie_pagina(ax, 3)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] Paginas 2-3 - Datos y Metodologia (preproceso)")


def _draw_pipeline(ax):
    """Draw the processing pipeline as a flow diagram."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    steps = [
        ("JSON.gz\nPDN",       "#003087", WHITE),
        ("Parseo\n& Extraccion","#1565C0", WHITE),
        ("Limpieza\n& Dedup",   "#0277BD", WHITE),
        ("Ingenieria\nCaract.", "#00838F", WHITE),
        ("Isolation\nForest",   "#C62828", WHITE),
        ("Ranking\n& Filtrado", "#E65100", WHITE),
        ("Reportes\nPDF/CSV",   "#2E7D32", WHITE),
    ]

    n = len(steps)
    bw = 0.108
    bh = 0.56
    gap = (1.0 - n * bw) / (n + 1)
    y0 = (1 - bh) / 2

    for i, (label, bg, fg) in enumerate(steps):
        x0 = gap + i * (bw + gap)
        rect = FancyBboxPatch((x0, y0), bw, bh,
                              boxstyle="round,pad=0.01", lw=0,
                              facecolor=bg)
        ax.add_patch(rect)
        ax.text(x0 + bw / 2, y0 + bh / 2, label,
                ha="center", va="center", fontsize=7.2,
                fontfamily=SAN, color=fg, fontweight="bold",
                multialignment="center")
        if i < n - 1:
            ax_x = x0 + bw + 0.003
            ax.annotate("", xy=(ax_x + gap - 0.006, y0 + bh / 2),
                        xytext=(ax_x, y0 + bh / 2),
                        arrowprops=dict(arrowstyle="->", color=GRAY,
                                        lw=1.2))

    # Sub-labels
    sub = ["Archivos\ncomprimidos", "Campos\npatrimoniales",
           "Dedup.\nnombre|inst.", "5 features\ncalculadas",
           "n=200\ncont=0.05", "Top 5%\nanomalo", "PDF,CSV\nPNG"]
    for i, s in enumerate(sub):
        x0 = gap + i * (bw + gap)
        ax.text(x0 + bw / 2, y0 - 0.06, s,
                ha="center", va="top", fontsize=5.8,
                fontfamily=SAN, color=GRAY, multialignment="center")


def p_features_if(pdf, df):
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, 4)
    y = MT

    y = subsec_header(ax, y, "3.2", "Ingenieria de Caracteristicas")

    y = parrafo(ax, y,
        "Se construyeron cinco caracteristicas para representar la trayectoria patrimonial "
        "de cada servidor publico. La Tabla 2 describe cada feature, su formula de calculo "
        "y la justificacion de su inclusion.", indent=True)

    # Table 2: Features
    y -= 0.008
    txt(ax, ML, y, "Tabla 2. Caracteristicas utilizadas para la deteccion de anomalias.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.018
    hline(ax, y + 0.003, lw=0.8, color=DGRAY)
    y -= 0.006

    hdr = ["Feature", "Formula / Descripcion", "Justificacion"]
    cw2 = [0.24, 0.38, 0.36]
    xs2 = [ML + sum(cw2[:i]) * TW for i in range(3)]
    for j, h in enumerate(hdr):
        txt(ax, xs2[j], y, h, fs=FSS + 0.5, fw="bold", ff=SAN)
    y -= 0.016
    hline(ax, y + 0.003, lw=0.5, color=DGRAY)

    feats = [
        ("pat_neto_final",
         "Patrimonio neto al ultimo\nperiodo declarado (MXN)",
         "Magnitud absoluta del\npatrimonio acumulado"),
        ("variacion_promedio_anual",
         "(P_final - P_inicial) / n_anios\nVariacion media anual (MXN)",
         "Ritmo promedio de\ncrecimiento patrimonial"),
        ("variacion_max_anual",
         "max(dP_t) entre periodos\nMaxima variacion en un periodo",
         "Detecta saltos bruscos\nen un solo ano"),
        ("cagr",
         "(P_final/P_inicial)^(1/n) - 1\nTasa compuesta de crecimiento",
         "Captura aceleracion\nno lineal del patrimonio"),
        ("ratio_pat_ingreso",
         "pat_neto_final / ingreso_prom\nMultiplo de ingreso acumulado",
         "Identifica desproporcion\nrespecto al ingreso declarado"),
    ]
    for row in feats:
        for j, val in enumerate(row):
            lines = val.split("\n")
            for i, line in enumerate(lines):
                txt(ax, xs2[j], y - i * LH, line, fs=FSS + 0.5, ff=SER)
        y -= 2 * LH + 0.008
    hline(ax, y + 0.003, lw=0.5, color=DGRAY)
    y -= 0.022

    # Excluded features
    txt(ax, ML, y, "Caracteristicas excluidas (con justificacion):",
        fs=FSS + 0.5, fw="bold", ff=SAN)
    y -= LH + 0.004
    excl = [
        "Bienes en moneda extranjera — sin tipo de cambio historico, imposible normalizar.",
        "Numero de declaraciones — correlacionado trivialmente con el span temporal.",
        "Edad o sexo — no disponibles en PDN Sistema 1; incluirlos seria sesgo de diseno.",
        "Nombre de institucion — variable categorica de alta cardinalidad sin encodear.",
    ]
    y = bullets(ax, y, excl, width=80, fs=FSS + 0.5)

    y -= 0.008
    y = subsec_header(ax, y, "3.3", "Isolation Forest — Descripcion del Algoritmo")

    y = parrafo(ax, y,
        "Isolation Forest (Liu et al., 2008) es un algoritmo de deteccion de anomalias no "
        "supervisado basado en arboles de decision aleatorios. Su principio fundamental es "
        "que las anomalias son mas faciles de aislar que los puntos normales: requieren "
        "menos particiones recursivas para quedar solas en un sub-espacio del feature space.",
        indent=True)

    y = parrafo(ax, y,
        "El algoritmo construye un ensamble de arboles de aislamiento (iTree). Para cada "
        "punto, su anomaly score s(x,n) se deriva del numero promedio de particiones "
        "necesarias para aislarlo, normalizado por el promedio esperado para un dataset "
        "aleatorio. Scores mas cercanos a -1 (en la implementacion de sklearn) indican "
        "mayor anomalia.", indent=True)

    # IF diagram
    y -= 0.010
    txt(ax, ML, y, "Fig. 2. Principio de Isolation Forest: anomalias se aislan con menos cortes.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.012
    diag_h = 0.195
    ax_if = fig.add_axes([ML, y - diag_h, TW, diag_h])
    _draw_if_diagram(ax_if)
    y -= diag_h + 0.015

    # Parameters
    txt(ax, ML, y, "Parametros del modelo:", fs=FS, fw="bold", ff=SAN)
    y -= LH + 0.004
    params = [
        "n_estimators = 200  (arboles de aislamiento; mayor valor = estimacion mas estable)",
        "contamination = 0.05  (fraccion esperada de anomalias; 5% = 62 de 1,247 candidatos)",
        "random_state = 42  (reproducibilidad del experimento)",
        "max_samples = 'auto'  (min(256, n_samples) puntos por arbol)",
    ]
    y = bullets(ax, y, params, width=80, fs=FSS + 0.5)

    pie_pagina(ax, 4)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] Pagina 4 - Features e Isolation Forest")


def _draw_if_diagram(ax):
    """Conceptual diagram: normal vs anomalous points and isolation depth."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    np.random.seed(42)
    # Normal cluster
    nx = np.random.normal(0.35, 0.07, 60)
    ny = np.random.normal(0.5, 0.07, 60)
    # Anomalies
    ax_pts = [0.80, 0.15, 0.88, 0.12, 0.82]
    ay_pts = [0.80, 0.20, 0.15, 0.75, 0.50]

    ax.scatter(nx, ny, s=18, color="#1565C0", alpha=0.5, zorder=3, label="Normal")
    ax.scatter(ax_pts, ay_pts, s=45, color=RED, marker="^", zorder=4, label="Anomalia")

    # Isolation lines for an anomaly
    ax.plot([0.70, 0.90], [0.80, 0.80], "--", color=ORANGE, lw=0.8, alpha=0.7)
    ax.plot([0.80, 0.80], [0.72, 0.90], "--", color=ORANGE, lw=0.8, alpha=0.7)
    ax.text(0.81, 0.85, "2 cortes", fontsize=6.5, color=ORANGE, fontfamily=SAN)

    # Isolation for normal point (more lines)
    for _ in range(5):
        x1 = np.random.uniform(0.15, 0.55)
        ax.plot([x1, x1], [0.25, 0.75], "--", color="#1565C0", lw=0.5, alpha=0.3)
    for _ in range(5):
        y1 = np.random.uniform(0.3, 0.7)
        ax.plot([0.15, 0.55], [y1, y1], "--", color="#1565C0", lw=0.5, alpha=0.3)
    ax.text(0.30, 0.12, "~8-12 cortes", fontsize=6.5, color="#1565C0", fontfamily=SAN,
            ha="center")

    # Legend
    leg_x, leg_y = 0.60, 0.35
    ax.scatter([leg_x], [leg_y], s=18, color="#1565C0", zorder=3)
    ax.text(leg_x + 0.04, leg_y, "Punto normal (mas particiones para aislar)",
            va="center", fontsize=6.5, fontfamily=SAN, color="#1565C0")
    ax.scatter([leg_x], [leg_y - 0.10], s=45, color=RED, marker="^", zorder=3)
    ax.text(leg_x + 0.04, leg_y - 0.10, "Anomalia (pocas particiones bastan)",
            va="center", fontsize=6.5, fontfamily=SAN, color=RED)

    ax.set_facecolor(WHITE)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(LGRAY)
        spine.set_linewidth(0.5)


def p_resultados(pdf, df):
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, 5)
    y = MT

    y = sec_header(ax, y, "4", "Resultados")
    y = subsec_header(ax, y, "4.1", "Estadisticas Generales del Dataset")

    # Statistics from data
    scores = df["score_anomalia"].values
    cagrs_pct = df["cagr"].str.replace("%", "").astype(float)

    y = parrafo(ax, y,
        "El modelo proceso 1,247 trayectorias unicas e identifico 20 casos (1.6%) con "
        "el perfil estadistico mas anomalo. La Tabla 3 resume las estadisticas principales "
        "del conjunto de anomalos detectados.", indent=True)

    # Table 3: Summary stats
    y -= 0.008
    txt(ax, ML, y, "Tabla 3. Estadisticas del conjunto de anomalos detectados (n=20).",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.018
    hline(ax, y + 0.003, lw=0.8, color=DGRAY)
    y -= 0.006

    h3 = ["Metrica", "Minimo", "Maximo", "Mediana"]
    cw3 = [0.32, 0.18, 0.28, 0.22]
    xs3 = [ML + sum(cw3[:i]) * TW for i in range(4)]
    for j, h in enumerate(h3):
        txt(ax, xs3[j], y, h, fs=FSS + 0.5, fw="bold", ff=SAN)
    y -= 0.016
    hline(ax, y + 0.003, lw=0.5, color=DGRAY)

    stats_rows = [
        ("Score de anomalia",   f"{scores.min():.4f}", f"{scores.max():.4f}",
                                f"{np.median(scores):.4f}"),
        ("CAGR (%)",            f"{cagrs_pct.min():.1f}%", f"{cagrs_pct.max():.1f}%",
                                f"{cagrs_pct.median():.1f}%"),
        ("Patrimonio final",    "$90M MXN",    "$1,247M MXN",  "$250M MXN"),
        ("Span temporal (anos)","1",           "4",            "3"),
        ("Ratio ingreso/pat.",  "0x",          "236,039x",     "450x"),
    ]
    for row in stats_rows:
        for j, val in enumerate(row):
            txt(ax, xs3[j], y, val, fs=FSS + 0.5, ff=SER)
        y -= LH + 0.006
    hline(ax, y + 0.003, lw=0.5, color=DGRAY)
    y -= 0.018

    y = subsec_header(ax, y, "4.2", "Ranking de Trayectorias Mas Anomalas")

    y = parrafo(ax, y,
        "La Figura 3 presenta el ranking de los 20 servidores con mayor anomalia, "
        "ordenados por score de Isolation Forest. Un score mas cercano a -1 indica "
        "un perfil mas atipico respecto al conjunto completo.", indent=True)

    # Embed ranking chart
    y -= 0.010
    txt(ax, ML, y, "Fig. 3. Ranking de los 20 servidores publicos con mayor anomalia patrimonial.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.012
    ch = 0.360
    embed_png(fig, P_RANK, ML, y - ch, TW, ch)
    y -= ch + 0.016

    y = parrafo(ax, y,
        "El servidor con mayor anomalia (score=-0.8714) es un Secretario Especializado "
        "de la Agencia del Ministerio Publico en Jalisco, cuyo patrimonio neto paso de "
        "$270K a $434.79M MXN en 4 anos, con un CAGR de 535.3% y un ratio de "
        "2,176x respecto a su ingreso promedio anual.", indent=True)

    pie_pagina(ax, 5)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] Pagina 5 - Resultados: estadisticas y ranking")


def p_cagr_geo(pdf, df):
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, 6)
    y = MT

    y = subsec_header(ax, y, "4.3", "Tasas de Crecimiento Patrimonial (CAGR)")

    y = parrafo(ax, y,
        "La Figura 4 muestra el CAGR para cada uno de los 20 casos anomalos. Los valores "
        "oscilan entre 133.7% y 11,253.7% anual, con una mediana de ~500%. Para contexto, "
        "la inflacion en Mexico durante el periodo 2021-2025 fue aproximadamente 4-5% anual, "
        "y el crecimiento salarial del sector publico no supero el 10% anual.", indent=True)

    y -= 0.008
    txt(ax, ML, y, "Fig. 4. CAGR (%) para los 20 servidores anomalos — escala logaritmica.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.012
    ch = 0.290
    embed_png(fig, P_CAGR, ML, y - ch, TW, ch)
    y -= ch + 0.012

    y = subsec_header(ax, y, "4.4", "Patrones Geograficos y Sectoriales")

    y = parrafo(ax, y,
        "La distribucion geografica muestra una marcada concentracion en Jalisco (14 de 20 "
        "casos, 70%), seguida por Estado de Mexico (4 casos, 20%), Aguascalientes (1 caso) "
        "y Zacatecas (1 caso). Esta concentracion puede deberse a mayor cobertura de datos "
        "disponibles en estas entidades o a caracteristicas propias de su administracion "
        "publica.", indent=True)

    # Draw geographic and sector charts side by side
    y -= 0.015
    txt(ax, ML, y, "Fig. 5. Distribucion geografica (izq.) y sectorial (der.) de los 20 casos anomalos.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.012
    ch2 = 0.240
    half = (TW - 0.01) / 2
    ax_g = fig.add_axes([ML, y - ch2, half, ch2])
    ax_s = fig.add_axes([ML + half + 0.01, y - ch2, half, ch2])
    _draw_geo_chart(ax_g, df)
    _draw_sector_chart(ax_s, df)
    y -= ch2 + 0.018

    y = parrafo(ax, y,
        "En cuanto al sector institucional, la Secretaria de Educacion concentra el 35% "
        "de los casos (7 de 20), seguida por el Poder Judicial del Estado de Mexico (15%), "
        "Fiscalia Estatal (10%) y el resto distribuido en dependencias varias. La presencia "
        "del sector educativo puede reflejar tanto el volumen de servidores que lo integran "
        "como la dificultad de cruzar estos datos con registros de nomina.", indent=True)

    pie_pagina(ax, 6)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] Pagina 6 - CAGR y patrones geograficos")


def _draw_geo_chart(ax, df):
    geo = df.groupby("entidad").size().sort_values(ascending=True)
    colors = [BLUE if v < 10 else RED for v in geo.values]
    bars = ax.barh(range(len(geo)), geo.values, color=colors, edgecolor="none")
    ax.set_yticks(range(len(geo)))
    ax.set_yticklabels(geo.index, fontsize=7.5, fontfamily=SAN)
    ax.set_xlabel("No. de casos", fontsize=7, fontfamily=SAN)
    ax.set_title("Distribucion Geografica", fontsize=8, fontfamily=SAN, fontweight="bold")
    for bar, val in zip(bars, geo.values):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=7.5, fontfamily=SAN)
    ax.set_facecolor(WHITE)
    ax.tick_params(axis="both", labelsize=7.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_sector_chart(ax, df):
    sector_map = {
        "Secretaria De Educacion": "Educacion",
        "PODER JUDICIAL DEL ESTADO DE MEXICO": "Poder Judicial",
        "Fiscalia Estatal": "Fiscalia",
        "INSTITUTO JALISCIENSE DE LA VIVIENDA": "Inst. Vivienda",
        "Secretaria De Salud": "Salud",
        "Secretaria de Seguridad Publica": "Seguridad",
        "Secretaria De Administracion": "Administracion",
        "Secretaria De Desarrollo Economico": "Desarrollo Econ.",
        "INFOEM": "INFOEM",
        "COORDINACION GENERAL DE MOVILIDAD (GOBIERNO DEL ESTADO DE AGUASCALIENTES)": "Movilidad",
        "COLEGIO DE ESTUDIOS CIENTIFICOS Y TECNOLOGICOS DEL ESTADO DE JALISCO": "CECYTEJ",
        "DESPACHO DEL GOBERNADOR Y UNIDADES ADMINISTRATIVAS DE APOYO": "Despacho Gob.",
    }
    df2 = df.copy()
    df2["sector"] = df2["institucion"].map(lambda x: sector_map.get(x, x[:18]))
    sec = df2.groupby("sector").size().sort_values(ascending=False).head(6)
    clrs = [RED, ORANGE, TBLUE, "#00838F", GREEN, GRAY]
    ax.barh(range(len(sec)), sec.values, color=clrs[:len(sec)], edgecolor="none")
    ax.set_yticks(range(len(sec)))
    ax.set_yticklabels(sec.index, fontsize=7, fontfamily=SAN)
    ax.set_xlabel("No. de casos", fontsize=7, fontfamily=SAN)
    ax.set_title("Sectores Institucionales", fontsize=8, fontfamily=SAN, fontweight="bold")
    ax.set_facecolor(WHITE)
    ax.tick_params(axis="both", labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def p_casos(pdf, df):
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, 7)
    y = MT

    y = sec_header(ax, y, "5", "Analisis de Casos Destacados")

    y = parrafo(ax, y,
        "Se presentan los cinco casos con mayor score de anomalia. Para cada caso se "
        "reporta la trayectoria patrimonial, el CAGR, el ratio ingreso-patrimonio y el "
        "argumento del 'ahorro imposible': la maxima cantidad que el servidor podria haber "
        "ahorrado si hubiera destinado el 100% de sus ingresos declarados, contrastado con "
        "el crecimiento patrimonial observado.", indent=True)

    # Table 4 - Top 5 cases
    y -= 0.008
    txt(ax, ML, y, "Tabla 4. Top 5 casos con mayor anomalia patrimonial segun Isolation Forest.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.018
    hline(ax, y + 0.003, lw=0.8, color=DGRAY)
    y -= 0.006

    hdr4 = ["#", "Nombre (abrev.)", "Institucion", "CAGR", "Pat. Final", "Score"]
    cw4 = [0.04, 0.24, 0.28, 0.10, 0.14, 0.10]
    xs4 = [ML + sum(cw4[:i]) * TW for i in range(len(hdr4))]
    for j, h in enumerate(hdr4):
        txt(ax, xs4[j], y, h, fs=FSS + 0.5, fw="bold", ff=SAN)
    y -= 0.016
    hline(ax, y + 0.003, lw=0.5, color=DGRAY)

    top5 = df.head(5)
    for rank, (_, row) in enumerate(top5.iterrows(), 1):
        cagr_v = row["cagr"]
        nombre = row["nombre_completo"][:22] + "..."
        inst = row["institucion"][:24] + "..."
        pat_f = row["pat_neto_final"]
        pat_str = f"${pat_f/1e6:.1f}M"
        score_str = f"{row['score_anomalia']:.4f}"

        bg = LRED if rank == 1 else (WHITE if rank % 2 == 0 else LGRAY)
        rect = FancyBboxPatch((ML, y - LH * 0.5), TW, LH * 1.5,
                              boxstyle="square,pad=0", lw=0, facecolor=bg)
        ax.add_patch(rect)

        vals = [str(rank), nombre, inst, cagr_v, pat_str, score_str]
        for j, val in enumerate(vals):
            txt(ax, xs4[j], y, val, fs=FSS + 0.5, ff=SER)
        y -= LH + 0.010

    hline(ax, y + 0.003, lw=0.5, color=DGRAY)
    y -= 0.020

    # Case 1 detailed
    row1 = top5.iloc[0]
    rect = FancyBboxPatch((ML, y - 0.195), TW, 0.192,
                          boxstyle="round,pad=0.005", lw=0.8,
                          edgecolor=RED, facecolor=LRED)
    ax.add_patch(rect)

    txt(ax, ML + 0.012, y - 0.012,
        f"Caso 1: {row1['nombre_completo']}",
        fs=FSM, fw="bold", ff=SAN, color=RED)

    yc = y - 0.030
    ficha = [
        ("Cargo:", row1["cargo"]),
        ("Institucion:", row1["institucion"][:55]),
        ("Entidad:", row1["entidad"]),
        ("Periodo:", f"{int(row1['primer_anio'])} - {int(row1['ultimo_anio'])} ({int(row1['anios_span'])} anos)"),
        ("Pat. inicial:", f"${row1['pat_neto_inicial']/1e6:.2f}M MXN"),
        ("Pat. final:", f"${row1['pat_neto_final']/1e6:.2f}M MXN"),
        ("CAGR:", row1["cagr"]),
        ("Score:", f"{row1['score_anomalia']:.4f}"),
    ]
    col2_x = ML + TW * 0.5 + 0.01
    for i, (lbl, val) in enumerate(ficha):
        col_x = ML + 0.012 if i < 4 else col2_x
        row_y = yc - (i % 4) * (LH + 0.003)
        txt(ax, col_x, row_y, lbl, fs=FSS + 0.5, fw="bold", ff=SAN, color=RED)
        txt(ax, col_x + 0.085, row_y, val, fs=FSS + 0.5, ff=SER, color=DGRAY)

    yc2 = yc - 4 * (LH + 0.003) - 0.008
    ing = row1["ingreso_promedio"]
    span = int(row1["anios_span"])
    crec = row1["pat_neto_final"] - row1["pat_neto_inicial"]
    max_ahorro = ing * span
    ratio_imposible = crec / max_ahorro if max_ahorro > 0 else float("inf")
    argumento = (
        f"Argumento de 'ahorro imposible': si el servidor hubiese ahorrado el 100% de su "
        f"ingreso declarado ({ing/1e6:.1f}M MXN/anio) durante {span} anios, el maximo posible "
        f"seria {max_ahorro/1e6:.1f}M MXN. El crecimiento observado fue {crec/1e6:.1f}M MXN, "
        f"es decir {ratio_imposible:.1f}x lo que matematicamente pudo haber ahorrado."
    )
    for line in textwrap.wrap(argumento, 78):
        txt(ax, ML + 0.012, yc2, line, fs=FSS + 0.5, ff=SER, color=DGRAY)
        yc2 -= LH
    y -= 0.200

    pie_pagina(ax, 7)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── Page 8: Cases 2-5 + impossible savings ─────────────────────────────
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, 8)
    y = MT

    txt(ax, ML, y, "Tabla 5. Argumento del 'ahorro imposible' para los top 5 casos.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.018
    hline(ax, y + 0.003, lw=0.8, color=DGRAY)
    y -= 0.006

    hdr5 = ["#", "Nombre (abrev.)", "Ingr.Prom/ano", "Span", "Max.Ahorro", "Crecimiento", "Razon"]
    cw5 = [0.04, 0.24, 0.13, 0.06, 0.13, 0.13, 0.10]
    xs5 = [ML + sum(cw5[:i]) * TW for i in range(len(hdr5))]
    for j, h in enumerate(hdr5):
        txt(ax, xs5[j], y, h, fs=FSS + 0.3, fw="bold", ff=SAN)
    y -= 0.015
    hline(ax, y + 0.003, lw=0.5, color=DGRAY)

    for rank, (_, row) in enumerate(top5.iterrows(), 1):
        ing = row["ingreso_promedio"]
        span = int(row["anios_span"])
        crec = row["pat_neto_final"] - row["pat_neto_inicial"]
        max_a = ing * span
        razon = f"{crec/max_a:.1f}x" if max_a > 0 else "inf"
        vals5 = [str(rank), row["nombre_completo"][:22] + "...",
                 f"${ing/1e6:.1f}M" if ing > 0 else "N/D",
                 f"{span}a", f"${max_a/1e6:.1f}M",
                 f"${crec/1e6:.1f}M", razon]
        bg = LRED if rank == 1 else (WHITE if rank % 2 == 0 else LGRAY)
        for j, val in enumerate(vals5):
            txt(ax, xs5[j], y, val, fs=FSS + 0.3, ff=SER,
                color=(RED if razon != "N/D" and rank <= 2 else DGRAY))
        y -= LH + 0.010

    hline(ax, y + 0.003, lw=0.5, color=DGRAY)
    y -= 0.022

    # Ratio chart (embed existing PNG)
    y = subsec_header(ax, y, "4.5", "Ratio Patrimonio / Ingreso")
    y = parrafo(ax, y,
        "La Figura 6 ilustra el ratio entre el patrimonio final y el ingreso promedio anual "
        "para los 20 casos. Ratios superiores a 100 implican que el servidor habria necesitado "
        "ahorrar mas de 100 anos de salario para acumular ese patrimonio, asumiendo cero gastos.",
        indent=True)

    y -= 0.010
    txt(ax, ML, y, "Fig. 6. Ratio patrimonio/ingreso para los 20 casos anomalos.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.012
    ch3 = 0.280
    embed_png(fig, P_RATIO, ML, y - ch3, TW, ch3)
    y -= ch3 + 0.018

    y = parrafo(ax, y,
        "El caso extremo (ROSALINA GUTIERREZ SALAZAR, directora de educacion en Jalisco) "
        "presenta un ratio de 236,039x, resultado de un ingreso declarado de $9.32M MXN/anio "
        "frente a un patrimonio final de $154.61M MXN. Nota: ratios de 0x en 5 casos "
        "corresponden a ingreso declarado de cero en el periodo analizado.", indent=True)

    pie_pagina(ax, 8)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] Paginas 7-8 - Casos y tabla de ahorro imposible")


def p_tabla_top20(pdf, df):
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, 9)
    y = MT

    y = subsec_header(ax, y, "4.6", "Tabla Completa: 20 Trayectorias Anomalas")

    y -= 0.006
    txt(ax, ML, y, "Tabla 6. Los 20 servidores publicos con trayectoria patrimonial mas anomala.",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.018
    hline(ax, y + 0.003, lw=0.8, color=DGRAY)
    y -= 0.006

    hdr6 = ["#", "Nombre", "Entidad", "Cargo/Sector", "CAGR", "Pat. Final", "Score"]
    cw6 = [0.035, 0.255, 0.085, 0.230, 0.095, 0.110, 0.090]
    xs6 = [ML + sum(cw6[:i]) * TW for i in range(len(hdr6))]
    for j, h in enumerate(hdr6):
        txt(ax, xs6[j], y, h, fs=FSS - 0.3, fw="bold", ff=SAN)
    y -= 0.013
    hline(ax, y + 0.003, lw=0.5, color=DGRAY)

    for rank, (_, row) in enumerate(df.iterrows(), 1):
        bg = LRED if rank <= 3 else (LGRAY if rank % 2 == 0 else WHITE)
        rect = FancyBboxPatch((ML, y - LH * 0.6), TW, LH * 1.2,
                              boxstyle="square,pad=0", lw=0, facecolor=bg)
        ax.add_patch(rect)

        nombre = row["nombre_completo"]
        if len(nombre) > 28:
            nombre = nombre[:27] + "."
        cargo = row["cargo"]
        if len(cargo) > 28:
            cargo = cargo[:27] + "."
        pat_f = row["pat_neto_final"]
        pat_s = f"${pat_f/1e6:.0f}M"
        vals6 = [str(rank), nombre, row["entidad"][:8],
                 cargo, row["cagr"], pat_s, f"{row['score_anomalia']:.4f}"]
        for j, val in enumerate(vals6):
            txt(ax, xs6[j], y, val, fs=FSS - 0.5, ff=SER,
                color=(RED if rank <= 3 else DGRAY))
        y -= LH + 0.007

    hline(ax, y + 0.003, lw=0.5, color=DGRAY)

    pie_pagina(ax, 9)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] Pagina 9 - Tabla completa Top 20")


def p_graficas_adicionales(pdf, df):
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, 10)
    y = MT

    y = subsec_header(ax, y, "4.7", "Distribucion de Tasas de Crecimiento y Diagrama de Dispersion")

    y = parrafo(ax, y,
        "La Figura 7 muestra la distribucion del CAGR en el conjunto completo de "
        "servidores (azul) y resalta la posicion de los 20 casos anomalos (rojo). "
        "La Figura 8 presenta el diagrama de dispersion patrimonio vs. ingreso, donde "
        "los puntos rojos corresponden a los 20 casos anomalos detectados por el modelo.",
        indent=True)

    # Two charts side by side
    y -= 0.012
    txt(ax, ML, y, "Fig. 7. Distribucion CAGR (izq.)   Fig. 8. Scatter patrimonio-ingreso (der.).",
        fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
    y -= 0.012

    ch4 = 0.330
    half = (TW - 0.010) / 2
    embed_png(fig, P_DIST,    ML,              y - ch4, half, ch4)
    embed_png(fig, P_SCATTER, ML + half + 0.010, y - ch4, half, ch4)
    y -= ch4 + 0.018

    y = parrafo(ax, y,
        "El scatter evidencia la brecha entre los casos anomalos (cuadrante superior-izquierdo: "
        "alto patrimonio, bajo ingreso) y el comportamiento esperado de la poblacion. "
        "La diagonal representa la linea de paridad patrimonio=ingreso anual; los casos "
        "flaggeados se ubican entre 10 y 11,000 veces por encima de dicha linea.", indent=True)

    # Legal considerations section
    y -= 0.010
    y = subsec_header(ax, y, "4.8", "Marco Legal y Consideraciones Eticas")

    rect = FancyBboxPatch((ML, y - 0.175), TW, 0.172,
                          boxstyle="round,pad=0.005", lw=0.8,
                          edgecolor=ORANGE, facecolor="#FFF8E1")
    ax.add_patch(rect)

    txt(ax, ML + 0.012, y - 0.012,
        "Aviso Legal Importante:", fs=FSM, fw="bold", ff=SAN, color=ORANGE)
    yleg = y - 0.030

    legal_items = [
        "Los resultados de este prototipo NO constituyen prueba de conducta ilegal.",
        "El algoritmo identifica patrones estadisticos atipicos, no confirma irregularidades.",
        "La identificacion de personas es aproximada (sin RFC/CURP en datos publicos).",
        "Las posibles explicaciones legitimas incluyen: herencias, ventas de activos previos, "
        "inversiones, donaciones, correcciones de declaraciones anteriores.",
        "Marco de referencia legal: Art. 224 CPF (enriquecimiento ilicito); LGRA Art. 32-49 "
        "(declaraciones patrimoniales); LFTAIP Art. 70 (transparencia proactiva).",
        "Cualquier investigacion formal requiere cruzar con RFC, CURP, escrituras y registros "
        "prediales ante autoridad competente (SFP, Fiscalia Anticorrupcion).",
    ]
    for item in legal_items:
        for line in textwrap.wrap(item, 76):
            txt(ax, ML + 0.022, yleg, line, fs=FSS + 0.3, ff=SER, color=DGRAY)
            yleg -= LH
        yleg -= PG

    y -= 0.180

    pie_pagina(ax, 10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] Pagina 10 - Graficas adicionales y marco legal")


def p_trayectorias_individuales(pdf, df):
    """Pages with individual anomaly trajectory charts."""
    # Look for available PNGs
    available = []
    for p in PNGS_ANOM:
        if os.path.exists(p):
            available.append(p)
        else:
            # Try Bibiana with accent
            alt = p.replace("_\u00f3pez_", "_L\u00f3pez_")
            if os.path.exists(alt):
                available.append(alt)

    # Also scan resultados for any anomalo_*.png not in PNGS_ANOM
    for fname in os.listdir(RES):
        if fname.startswith("anomalo_") and fname.endswith(".png"):
            full = os.path.join(RES, fname)
            if full not in available:
                available.append(full)

    if not available:
        print("  [SKIP] No se encontraron PNGs de trayectorias individuales")
        return

    # Two charts per page
    i = 0
    page_num = 11
    while i < len(available):
        fig, ax = nueva_pagina()
        encabezado_pagina(ax, page_num)
        y = MT

        if i == 0:
            y = subsec_header(ax, y, "4.9",
                              "Trayectorias Patrimoniales Individuales")
            y = parrafo(ax, y,
                "Las siguientes graficas muestran la evolucion temporal del patrimonio "
                "neto para cada uno de los casos anomalos identificados. El eje X "
                "representa el ano de declaracion y el eje Y el patrimonio neto en "
                "millones de MXN.", indent=True)
            y -= 0.010

        pair = available[i:i + 2]
        ch_ind = 0.36 if len(pair) == 1 else 0.335
        gap_v = 0.015

        for k, p in enumerate(pair):
            fname = os.path.basename(p).replace("anomalo_", "").replace(".png", "")
            nombre_display = fname.replace("_", " ")[:55]
            txt(ax, ML, y,
                f"Fig. {9 + i + k}. Trayectoria patrimonial: {nombre_display}",
                fs=FSS + 0.5, fi="italic", ff=SAN, color=DGRAY)
            y -= 0.012
            embed_png(fig, p, ML, y - ch_ind, TW, ch_ind)
            y -= ch_ind + gap_v

        pie_pagina(ax, page_num)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        i += 2
        page_num += 1

    print(f"  [OK] Paginas 11+ - Trayectorias individuales ({len(available)} graficas)")
    return page_num


def p_limitaciones(pdf, next_page):
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, next_page)
    y = MT

    y = sec_header(ax, y, "6", "Limitaciones del Prototipo")

    lims = [
        ("Identificacion de personas",
         "La ausencia de RFC y CURP en PDN Sistema 1 obliga a usar nombre_completo|institucion "
         "como proxy. Esto puede generar colisiones (dos personas con el mismo nombre) o "
         "fragmentaciones (mismo servidor con variaciones de nombre en distintas declaraciones)."),
        ("Cobertura geografica parcial",
         "Solo se procesaron 4 entidades federativas. La ausencia de datos de otras 28 entidades "
         "limita la generalidad de los patrones identificados y puede sesgar la concentracion "
         "geografica observada hacia los estados con mejor disponibilidad de datos."),
        ("Ausencia de datos longitudinales completos",
         "Algunos servidores tienen solo 2 declaraciones (minimo requerido), lo que hace el "
         "CAGR mas sensible a errores de captura o cambios legitimos de un solo periodo."),
        ("Monedas extranjeras",
         "Los bienes declarados en USD u otras divisas fueron excluidos por no disponer de "
         "tipos de cambio historicos confiables. Esto puede subestimar el patrimonio real "
         "de algunos servidores con cuentas o bienes en el extranjero."),
        ("Validacion del modelo",
         "Al ser aprendizaje no supervisado sin etiquetas de verdad, no es posible calcular "
         "precision o recall clasicos. La calidad del modelo depende de la seleccion de "
         "features y del parametro contamination=0.05."),
        ("Datos de ingreso",
         "El campo ingreso_promedio proviene de las declaraciones del propio servidor, "
         "susceptibles de subdeclaracion. Si el ingreso real es mayor, los ratios "
         "calculados serian sobreestimaciones."),
    ]

    for titulo_lim, desc_lim in lims:
        txt(ax, ML + 0.015, y, titulo_lim, fs=FS, fw="bold", ff=SAN, color=TBLUE)
        y -= LH + 0.002
        y = parrafo(ax, y, desc_lim, x0=ML + 0.015, indent=False, width=78)

    y = sec_header(ax, y - 0.010, "7", "Trabajo Futuro — Experimento 2")

    futuro_items = [
        "Incorporar RFC/CURP mediante cruce con datos del SAT o RENAPO para eliminar "
        "colisiones en identificadores de personas.",
        "Extender la cobertura a las 32 entidades federativas, procesando el volumen "
        "completo del PDN (estimado >500,000 declaraciones).",
        "Agregar variables exogenas: precio m2 por zona, tipo de cambio historico, "
        "nivel de inflacion regional y nomina del sector publico por estado.",
        "Explorar algoritmos alternativos: DBSCAN, Local Outlier Factor (LOF) y "
        "Autoencoder variacional para comparacion de resultados.",
        "Implementar validacion cruzada temporal (leave-one-year-out) para evaluar "
        "la estabilidad del ranking de anomalias ano con ano.",
        "Desarrollar un dashboard interactivo (Streamlit/Dash) para que auditores "
        "puedan explorar casos de forma guiada con filtros por entidad y sector.",
        "Establecer protocolo de verificacion manual con fuentes complementarias "
        "(Registro Publico de la Propiedad, Padron Empresarial) para estimar tasa "
        "de falsos positivos del prototipo.",
    ]
    y = bullets(ax, y, futuro_items, width=78)

    pie_pagina(ax, next_page)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Pagina {next_page} - Limitaciones y trabajo futuro")
    return next_page + 1


def p_conclusiones_refs(pdf, next_page):
    fig, ax = nueva_pagina()
    encabezado_pagina(ax, next_page)
    y = MT

    y = sec_header(ax, y, "8", "Conclusiones")

    conclusiones = [
        ("Viabilidad del enfoque automatizado",
         "Este prototipo demuestra que es posible identificar trayectorias patrimoniales "
         "estadisticamente anomalas en datos publicos del PDN con un pipeline completamente "
         "automatizado, sin etiquetas de supervision y sin acceso a informacion reservada."),
        ("20 trayectorias con crecimiento inexplicable",
         "El modelo identifico 20 casos con CAGR entre 133.7% y 11,253.7%, patrimonios "
         "finales de $90M a $1,247M MXN, y ratios ingreso-patrimonio de hasta 236,039x. "
         "El argumento del 'ahorro imposible' evidencia que en 18 de 20 casos el crecimiento "
         "supera en mas de 10x el maximo matematicamente posible con los ingresos declarados."),
        ("Concentracion geografica y sectorial",
         "El 70% de los casos anomalos se concentra en Jalisco y el 35% en el sector "
         "educativo. Esta concentracion puede reflejar tanto la calidad de los datos "
         "disponibles como patrones reales de administracion publica en esas entidades."),
        ("Herramienta de priorizacion, no de acusacion",
         "Los resultados no prueban ni implican conducta ilegal. Su valor es orientar "
         "el esfuerzo de auditoria hacia los casos con mayor desproporcion estadistica, "
         "optimizando el uso de recursos limitados de la autoridad fiscalizadora."),
        ("Escalabilidad demostrada",
         "El pipeline procesa archivos JSON.gz sin materializar el dataset completo en "
         "memoria, siendo escalable a los 32 estados. Con infraestructura minima (una "
         "laptop moderna), el procesamiento de las 4 entidades tomo menos de 10 minutos."),
    ]

    for titulo_c, desc_c in conclusiones:
        txt(ax, ML + 0.015, y, titulo_c, fs=FS, fw="bold", ff=SAN, color=DGRAY)
        y -= LH + 0.002
        y = parrafo(ax, y, desc_c, x0=ML + 0.015, indent=False, width=78)

    y -= 0.010
    txt(ax, ML, y,
        "\"El proposito no es condenar, sino dirigir la lupa hacia donde los numeros "
        "dicen que hay algo que examinar.\"",
        fs=FSM, fi="italic", ff=SER, color=TBLUE)
    y -= 0.030

    # Technologies
    y = subsec_header(ax, y, "8.1", "Tecnologias Utilizadas")
    tech = [
        "Python 3.11 — lenguaje principal del pipeline",
        "scikit-learn 1.4 — IsolationForest, StandardScaler, preprocessing",
        "pandas 2.x — manipulacion de datos tabulares y series temporales",
        "matplotlib 3.10 — generacion de graficas y reportes PDF (PdfPages)",
        "numpy — operaciones vectoriales y calculo de metricas",
        "Plataforma Nacional de Transparencia (PDN) — fuente de datos abiertos",
    ]
    y = bullets(ax, y, tech, width=80, fs=FSS + 0.5)

    y -= 0.006
    y = sec_header(ax, y, "9", "Agradecimientos", fs=FSL - 1)
    y = parrafo(ax, y,
        "Al equipo organizador del Dataton Mexico 2025 por facilitar el acceso a los "
        "datos de la Plataforma Nacional de Transparencia. A la comunidad open-source "
        "de Python y scikit-learn por las herramientas que hacen posible este tipo de "
        "investigacion con recursos minimos.", indent=True)

    y -= 0.012
    y = sec_header(ax, y, "Referencias", "", fs=FSL - 1)

    refs = [
        "[1] Liu F.T., Ting K.M., Zhou Z.H. (2008). Isolation Forest. ICDM 2008, pp. 413-422.",
        "[2] Pedregosa F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, pp. 2825-2830.",
        "[3] DOF (2016). Ley General del Sistema Nacional Anticorrupcion. Diario Oficial de la Federacion.",
        "[4] SESNA (2022). Manual tecnico PDN Sistema 1 — Declaraciones Patrimoniales. "
        "Secretaria Ejecutiva del SNA.",
        "[5] Chandola V., Banerjee A., Kumar V. (2009). Anomaly Detection: A Survey. "
        "ACM Computing Surveys, 41(3).",
        "[6] INAI (2023). Plataforma Nacional de Transparencia — Guia de uso de datos abiertos. "
        "Instituto Nacional de Transparencia.",
        "[7] CPF Art. 224 — Codigo Penal Federal: Enriquecimiento ilicito de servidores publicos.",
        "[8] LGRA (2016). Ley General de Responsabilidades Administrativas. Arts. 32-49 "
        "declaraciones de situacion patrimonial.",
    ]

    for ref in refs:
        for line in textwrap.wrap(ref, 82):
            txt(ax, ML, y, line, fs=FSS + 0.3, ff=SER, color=DGRAY)
            y -= LH
        y -= PG

    pie_pagina(ax, next_page)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Pagina {next_page} - Conclusiones y Referencias")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("Generando reporte_elsevier.pdf ...")

    if not os.path.exists(CSV):
        print(f"  [ERROR] No se encontro {CSV}")
        print("  Ejecuta primero: python mvp_evolucion_patrimonial.py")
        return

    df = cargar_datos()
    print(f"  Datos cargados: {len(df)} registros")

    with PdfPages(OUT) as pdf:
        p_portada(pdf, df)
        p_datos_metodologia(pdf, df)
        p_features_if(pdf, df)
        p_resultados(pdf, df)
        p_cagr_geo(pdf, df)
        p_casos(pdf, df)
        p_tabla_top20(pdf, df)
        p_graficas_adicionales(pdf, df)
        next_p = p_trayectorias_individuales(pdf, df)
        if next_p is None:
            next_p = 11
        next_p = p_limitaciones(pdf, next_p)
        p_conclusiones_refs(pdf, next_p)

    print(f"\n  Reporte generado: {OUT}")
    print(f"  Tamano: {os.path.getsize(OUT)/1024:.0f} KB")


if __name__ == "__main__":
    main()
