"""
MVP: Detección de Anomalías en Evolución Patrimonial - Sistema 1 PDN
======================================================================
Datos: Plataforma Digital Nacional (PDN), Sistema 1 - Declaraciones Patrimoniales
Estructura real de los archivos:
  sistema_1/Entidades Federativas/{Estado}/completo.json.gz
  sistema_1/Federacion/{Institucion}/completo.json.gz

Flujo general:
  1. Leer y parsear todos los JSON.gz → DataFrame plano
  2. Limpiar datos
  3. Calcular patrimonio neto e ingresos por servidor por año
  4. Calcular variación anual y tasa de crecimiento anualizada (CAGR)
  5. Isolation Forest para detectar anomalías
  6. Top 20 servidores más anómalos
  7. Visualizaciones para servidores detectados

NOTAS SOBRE DECISIONES DE DISEÑO:
- ID de servidor: No existe RFC/CURP en datosGenerales. Se usa
  `nombre + primerApellido + segundoApellido + institución` como proxy.
  Esto puede tener colisiones si dos personas tienen el mismo nombre en la
  misma institución. Ajustar si en tus datos hay un campo identificador mejor.
- Patrimonio bruto = valorAdquisicion de inmuebles + vehículos + bienesMuebles
- Adeudos = montoOriginal de deudas (se restan al patrimonio bruto)
- Inversiones: los registros NO contienen valor monetario, solo tipo/subtipo,
  por lo que no se incluyen en el cálculo de patrimonio.
- Cuando hay múltiples declaraciones de un mismo servidor en el mismo año,
  se conserva la más reciente (por fecha de actualizacion).
- El archivo SABG pesa 2.1 GB. Se puede excluir con EXCLUIR_SABG = True
  para pruebas rápidas. Para el análisis final, ponlo en False.
"""

# ─── Importaciones ────────────────────────────────────────────────────────────
import gzip
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")

# ─── CONFIGURACIÓN ────────────────────────────────────────────────────────────
BASE_DIR = Path("sistema_1")           # Carpeta raíz del sistema 1
EXCLUIR_SABG = True                    # True = omite el archivo de 2.1 GB (SABG)
                                       # Ponlo en False para análisis completo
RANDOM_STATE = 42                      # Semilla para reproducibilidad
CONTAMINATION = 0.05                   # 5% de los datos se asumen anómalos
TOP_N = 20                             # Cantidad de servidores en el ranking
OUTPUT_DIR = Path("resultados")        # Carpeta donde se guardan las salidas


# ══════════════════════════════════════════════════════════════════════════════
# PASO 1: LECTURA Y CONSOLIDACIÓN DE TODOS LOS JSON.GZ
# ══════════════════════════════════════════════════════════════════════════════

def encontrar_archivos(base_dir: Path, excluir_sabg: bool = True) -> list[Path]:
    """
    Recorre la estructura de carpetas y devuelve todos los archivos completo.json.gz.
    La estructura puede tener uno o dos niveles de profundidad:
      - Entidades Federativas/{Estado}/completo.json.gz  (un nivel)
      - Federacion/{Institucion}/completo.json.gz        (un nivel)
    """
    archivos = []
    for ruta in base_dir.rglob("completo.json.gz"):
        if excluir_sabg and "SABG" in str(ruta):
            print(f"  [OMITIDO] {ruta}  (2.1 GB — activa EXCLUIR_SABG=False para incluirlo)")
            continue
        archivos.append(ruta)
    return archivos


def _a_float(val, default=0.0) -> float:
    """
    Convierte un valor a float de forma robusta.
    Maneja: int, float, strings con comas ('303,859'), None, etc.
    """
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(str(val).replace(",", "").strip())
    except (TypeError, ValueError):
        return default


def _extraer_valor(obj: dict | None, *keys: str, default=0.0) -> float:
    """
    Navega un dict anidado siguiendo la cadena de keys y devuelve el valor numérico.
    Si algún nivel no existe o no es numérico, devuelve `default`.
    Ejemplo: _extraer_valor(ingresos, 'totalIngresosAnualesNetos', 'valor')
    """
    curr = obj
    for k in keys:
        if not isinstance(curr, dict):
            return default
        curr = curr.get(k)
    return _a_float(curr, default)


def _sumar_bienes(lista_bienes: list, campo_valor: str = "valorAdquisicion") -> float:
    """
    Suma los valores monetarios de una lista de bienes (inmuebles, vehículos, muebles).
    Cada bien tiene la estructura: {campo_valor: {valor: X, moneda: "MXN"}}
    Solo suma bienes donde moneda == "MXN" (ignora activos en dólares u otras divisas).

    NOTA: Se usa valorAdquisicion (precio de compra), no valor de mercado actual,
    porque la PDN no siempre registra valor catastral o valor actual.
    Puedes cambiar esto si tu análisis requiere valor de mercado.
    """
    total = 0.0
    for bien in lista_bienes:
        datos_valor = bien.get(campo_valor, {})
        if isinstance(datos_valor, dict):
            moneda = datos_valor.get("moneda", "MXN")
            if moneda == "MXN":
                total += _a_float(datos_valor.get("valor", 0))
    return total


def _sumar_adeudos(lista_adeudos: list) -> float:
    """
    Suma los montos originales de todos los adeudos declarados.
    Campo: adeudo[].montoOriginal.valor
    """
    total = 0.0
    for adeudo in lista_adeudos:
        total += _extraer_valor(adeudo, "montoOriginal", "valor")
    return total


def parsear_registro(rec: dict, estado_o_institucion: str) -> dict | None:
    """
    Extrae los campos relevantes de un registro JSON del Sistema 1.
    Devuelve un dict plano listo para añadir a un DataFrame, o None si el
    registro no tiene la información mínima necesaria.

    Campos extraídos:
      - id_declaracion: ID del registro (único por declaración)
      - tipo_declaracion: INICIAL / MODIFICACIÓN / CONCLUSIÓN
      - fecha_declaracion: fecha de actualización (datetime)
      - anio: año de la declaración (int)
      - entidad: estado o institución de origen del archivo
      - institucion: nombre del ente público del servidor
      - nombre_completo: nombre + apellidos
      - cargo: puesto del servidor
      - ingreso_anual_neto: total de ingresos anuales netos (MXN)
      - patrimonio_inmuebles: suma de valorAdquisicion de inmuebles (MXN)
      - patrimonio_vehiculos: suma de valorAdquisicion de vehículos (MXN)
      - patrimonio_muebles: suma de valorAdquisicion de bienesMuebles (MXN)
      - adeudos_total: suma de montoOriginal de adeudos (MXN)
      - patrimonio_bruto: inmuebles + vehiculos + muebles
      - patrimonio_neto: patrimonio_bruto - adeudos_total
    """
    try:
        meta = rec.get("metadata", {})
        sp = rec["declaracion"]["situacionPatrimonial"]
        dg = sp.get("datosGenerales", {})
        empleo = sp.get("datosEmpleoCargoComision", {})
        ingresos = sp.get("ingresos", {})
        bi = sp.get("bienesInmuebles", {})
        veh = sp.get("vehiculos", {})
        bm = sp.get("bienesMuebles", {})
        adeudos_sec = sp.get("adeudos", {})

        # ── Fecha y año ──────────────────────────────────────────────────────
        fecha_str = meta.get("actualizacion", "")
        try:
            fecha = pd.to_datetime(fecha_str, utc=True)
            anio = fecha.year
        except Exception:
            return None  # Sin fecha válida, no podemos calcular evolución temporal

        # ── Identificación del servidor ──────────────────────────────────────
        nombre = str(dg.get("nombre", "") or "").strip()
        ap1 = str(dg.get("primerApellido", "") or "").strip()
        ap2 = str(dg.get("segundoApellido", "") or "").strip()
        nombre_completo = f"{nombre} {ap1} {ap2}".strip()
        if not nombre_completo:
            return None  # Registro sin nombre, descartado

        institucion = str(
            empleo.get("nombreEntePublico") or meta.get("institucion") or ""
        ).strip()

        # ID proxy del servidor: nombre + institución
        # ADVERTENCIA: puede haber colisiones entre personas con el mismo nombre
        id_servidor = f"{nombre_completo}|{institucion}"

        cargo = str(empleo.get("empleoCargoComision", "") or "").strip()

        # ── Ingresos ─────────────────────────────────────────────────────────
        ingreso_neto = _extraer_valor(ingresos, "totalIngresosAnualesNetos", "valor")

        # ── Bienes y patrimonio bruto ─────────────────────────────────────────
        pat_inmuebles = _sumar_bienes(bi.get("bienInmueble", []))
        pat_vehiculos = _sumar_bienes(veh.get("vehiculo", []))
        pat_muebles = _sumar_bienes(bm.get("bienMueble", []))
        patrimonio_bruto = pat_inmuebles + pat_vehiculos + pat_muebles

        # ── Adeudos (pasivos) ─────────────────────────────────────────────────
        adeudos_total = _sumar_adeudos(adeudos_sec.get("adeudo", []))

        # Patrimonio neto = activos declarados - deudas
        patrimonio_neto = patrimonio_bruto - adeudos_total

        return {
            "id_declaracion": rec.get("id"),
            "id_servidor": id_servidor,
            "nombre_completo": nombre_completo,
            "cargo": cargo,
            "institucion": institucion,
            "entidad": estado_o_institucion,
            "tipo_declaracion": meta.get("tipo", ""),
            "fecha_declaracion": fecha,
            "anio": anio,
            "ingreso_anual_neto": ingreso_neto,
            "patrimonio_inmuebles": pat_inmuebles,
            "patrimonio_vehiculos": pat_vehiculos,
            "patrimonio_muebles": pat_muebles,
            "adeudos_total": adeudos_total,
            "patrimonio_bruto": patrimonio_bruto,
            "patrimonio_neto": patrimonio_neto,
        }
    except (KeyError, TypeError):
        return None  # Registro malformado, se descarta silenciosamente


def cargar_todos_los_datos(base_dir: Path, excluir_sabg: bool = True) -> pd.DataFrame:
    """
    Lee todos los archivos completo.json.gz, parsea cada registro y devuelve
    un DataFrame consolidado con todos los servidores y sus declaraciones.
    Procesamiento streaming: lee un archivo a la vez para no saturar la RAM.
    """
    archivos = encontrar_archivos(base_dir, excluir_sabg)
    print(f"\nArchivos a procesar: {len(archivos)}")

    registros = []
    for ruta in archivos:
        # Derivar nombre del estado/institución desde la ruta del archivo
        partes = ruta.parts
        entidad = partes[-2]  # La carpeta padre del archivo es el estado/institución
        print(f"  Leyendo: {'/'.join(partes[-3:])} ...", end=" ", flush=True)

        try:
            with gzip.open(ruta, "rt", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        n_procesados = 0
        for rec in data:
            parsed = parsear_registro(rec, entidad)
            if parsed:
                registros.append(parsed)
                n_procesados += 1

        print(f"{n_procesados:,} registros válidos")

    df = pd.DataFrame(registros)
    print(f"\nTotal registros consolidados: {len(df):,}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# PASO 2: LIMPIEZA DE DATOS
# ══════════════════════════════════════════════════════════════════════════════

def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpieza y preparación del DataFrame consolidado.

    Decisiones tomadas:
    - Patrimonios negativos (adeudos > activos): se conservan, son válidos.
    - Ingresos = 0: probablemente no declarados, no se imputan.
    - Registros duplicados (mismo servidor, mismo año): se conserva el más
      reciente por fecha_declaracion (declaración más actualizada).
    - Años fuera de rango (< 2000 o > año actual): se descartan como errores.
    """
    print("\n--- PASO 2: Limpieza ---")
    print(f"Registros iniciales: {len(df):,}")

    # Eliminar duplicados exactos
    df = df.drop_duplicates(subset="id_declaracion", keep="first")
    print(f"Tras eliminar id_declaracion duplicados: {len(df):,}")

    # Filtrar años razonables
    anio_actual = pd.Timestamp.now().year
    df = df[(df["anio"] >= 2000) & (df["anio"] <= anio_actual)]
    print(f"Tras filtrar años inválidos (< 2000 o > {anio_actual}): {len(df):,}")

    # Si hay múltiples declaraciones del mismo servidor en el mismo año,
    # quedarse con la más reciente
    df = (
        df.sort_values("fecha_declaracion")
          .drop_duplicates(subset=["id_servidor", "anio"], keep="last")
    )
    print(f"Tras conservar solo la declaración más reciente por servidor/año: {len(df):,}")

    # Reportar cobertura de campos clave
    con_ingresos = (df["ingreso_anual_neto"] > 0).sum()
    con_patrimonio = (df["patrimonio_bruto"] > 0).sum()
    print(f"Registros con ingresos > 0: {con_ingresos:,} ({con_ingresos/len(df)*100:.1f}%)")
    print(f"Registros con patrimonio_bruto > 0: {con_patrimonio:,} ({con_patrimonio/len(df)*100:.1f}%)")

    return df.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# PASO 3 & 4: MÉTRICAS POR SERVIDOR
# ══════════════════════════════════════════════════════════════════════════════

def calcular_metricas_por_servidor(df: pd.DataFrame) -> pd.DataFrame:
    """
    Para cada servidor (id_servidor), calcula:
      - Número de declaraciones
      - Años con datos
      - Patrimonio neto en el primer y último año registrado
      - Variación absoluta total (último - primero)
      - CAGR: tasa de crecimiento anual compuesta del patrimonio neto
      - Variación promedio año a año
      - Ingresos promedio anuales
      - Ratio patrimonio/ingresos (último año)

    La CAGR se calcula como:
        CAGR = (V_final / V_inicial)^(1/n_años) - 1
    donde n_años = último_año - primer_año

    ADVERTENCIA: Si V_inicial es 0 o negativo, la CAGR no está definida.
    En esos casos se asigna NaN y se excluye de los análisis que requieren CAGR.
    """
    print("\n--- PASO 3 & 4: Métricas por servidor ---")

    # Ordenar cronológicamente
    df_sorted = df.sort_values(["id_servidor", "anio"])

    metricas = []
    for id_serv, grupo in df_sorted.groupby("id_servidor"):
        if len(grupo) < 2:
            # Se necesitan al menos 2 años para calcular variación
            continue

        grupo = grupo.sort_values("anio")
        anios = grupo["anio"].values
        pat_neto = grupo["patrimonio_neto"].values
        ingresos = grupo["ingreso_anual_neto"].values

        primer_anio = int(anios[0])
        ultimo_anio = int(anios[-1])
        n_anios = ultimo_anio - primer_anio  # años de diferencia (no conteo)

        pat_inicial = float(pat_neto[0])
        pat_final = float(pat_neto[-1])
        variacion_absoluta = pat_final - pat_inicial

        # Variación año a año (promedio de las diferencias anuales)
        diff_anuales = np.diff(pat_neto)
        variacion_promedio_anual = float(np.mean(diff_anuales))
        variacion_max_anual = float(np.max(np.abs(diff_anuales)))

        # CAGR: solo calculable si hay >1 año de diferencia y pat_inicial > 0
        if n_anios > 0 and pat_inicial > 0 and pat_final > 0:
            cagr = (pat_final / pat_inicial) ** (1 / n_anios) - 1
        else:
            cagr = np.nan

        ingreso_promedio = float(np.mean(ingresos[ingresos > 0])) if (ingresos > 0).any() else 0.0
        ingreso_ultimo = float(ingresos[-1]) if ingresos[-1] > 0 else np.nan
        ratio_pat_ingreso = pat_final / ingreso_ultimo if (ingreso_ultimo and ingreso_ultimo > 0) else np.nan

        # Tomar datos del último registro para nombre/cargo/institución
        ultimo = grupo.iloc[-1]

        metricas.append({
            "id_servidor": id_serv,
            "nombre_completo": ultimo["nombre_completo"],
            "cargo": ultimo["cargo"],
            "institucion": ultimo["institucion"],
            "entidad": ultimo["entidad"],
            "n_declaraciones": len(grupo),
            "primer_anio": primer_anio,
            "ultimo_anio": ultimo_anio,
            "anios_span": n_anios,
            "pat_neto_inicial": pat_inicial,
            "pat_neto_final": pat_final,
            "variacion_absoluta": variacion_absoluta,
            "variacion_promedio_anual": variacion_promedio_anual,
            "variacion_max_anual": variacion_max_anual,
            "cagr": cagr,
            "ingreso_promedio": ingreso_promedio,
            "ratio_pat_ingreso": ratio_pat_ingreso,
        })

    df_metricas = pd.DataFrame(metricas)
    print(f"Servidores con ≥ 2 años de datos: {len(df_metricas):,}")
    print(f"Servidores con CAGR calculable: {df_metricas['cagr'].notna().sum():,}")
    return df_metricas


# ══════════════════════════════════════════════════════════════════════════════
# PASO 5: ISOLATION FOREST
# ══════════════════════════════════════════════════════════════════════════════

FEATURES = [
    "pat_neto_final",         # Nivel de patrimonio acumulado
    "variacion_promedio_anual",  # Velocidad de cambio patrimonial
    "variacion_max_anual",    # Cambio máximo en un solo año
    "cagr",                   # Tasa de crecimiento compuesta
    "ratio_pat_ingreso",      # Relación patrimonio/ingresos
]

def aplicar_isolation_forest(df_metricas: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica Isolation Forest para detectar servidores con comportamiento
    patrimonial anómalo.

    Características usadas:
      - pat_neto_final: patrimonio acumulado alto
      - variacion_promedio_anual: crecimiento acelerado o caídas bruscas
      - variacion_max_anual: pico anual inusual
      - cagr: tasa de crecimiento compuesta
      - ratio_pat_ingreso: patrimonio desproporcionado respecto a ingresos

    NOTA: Se excluyen filas con NaN en cualquier feature. Si el ratio_pat_ingreso
    está ausente (ingresos no declarados), se imputa con 0 para no perder esos
    registros — ajusta si prefieres excluirlos.
    """
    print("\n--- PASO 5: Isolation Forest ---")

    df_if = df_metricas.copy()

    # Imputar ratio_pat_ingreso nulo con mediana (servidores sin ingresos declarados)
    mediana_ratio = df_if["ratio_pat_ingreso"].median()
    df_if["ratio_pat_ingreso"] = df_if["ratio_pat_ingreso"].fillna(mediana_ratio)

    # Eliminar filas con NaN en features obligatorias
    df_modelo = df_if.dropna(subset=FEATURES).copy()
    print(f"Registros para el modelo: {len(df_modelo):,} (de {len(df_if):,} totales)")

    X = df_modelo[FEATURES].values

    modelo = IsolationForest(
        n_estimators=200,      # Más árboles = más estable
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,             # Usar todos los núcleos disponibles
    )
    df_modelo["anomalia"] = modelo.fit_predict(X)          # -1 = anómalo, 1 = normal
    df_modelo["score_anomalia"] = modelo.score_samples(X)  # Más negativo = más anómalo

    n_anomalos = (df_modelo["anomalia"] == -1).sum()
    print(f"Servidores detectados como anómalos: {n_anomalos:,} ({n_anomalos/len(df_modelo)*100:.1f}%)")

    return df_modelo


# ══════════════════════════════════════════════════════════════════════════════
# PASO 6: TOP 20 SERVIDORES ANÓMALOS
# ══════════════════════════════════════════════════════════════════════════════

def top_anomalos(df_modelo: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
    """
    Filtra los servidores detectados como anómalos (-1) y los ordena
    por score de anomalía ascendente (más negativo = más anómalo).
    Devuelve los N más anómalos con sus datos relevantes.
    """
    cols_mostrar = [
        "nombre_completo", "cargo", "institucion", "entidad",
        "primer_anio", "ultimo_anio", "anios_span",
        "pat_neto_inicial", "pat_neto_final", "variacion_absoluta",
        "cagr", "variacion_max_anual", "ingreso_promedio",
        "ratio_pat_ingreso", "score_anomalia",
    ]
    top = (
        df_modelo[df_modelo["anomalia"] == -1]
        .sort_values("score_anomalia")
        .head(n)[cols_mostrar]
        .copy()
    )
    # Formatear montos en millones para legibilidad
    for col in ["pat_neto_inicial", "pat_neto_final", "variacion_absoluta",
                "variacion_max_anual", "ingreso_promedio"]:
        top[col] = top[col].apply(lambda x: f"${x/1e6:,.2f}M" if pd.notna(x) else "N/A")
    top["cagr"] = top["cagr"].apply(lambda x: f"{x*100:.1f}%" if pd.notna(x) else "N/A")
    top["ratio_pat_ingreso"] = top["ratio_pat_ingreso"].apply(
        lambda x: f"{x:.1f}x" if pd.notna(x) else "N/A"
    )
    top["score_anomalia"] = top["score_anomalia"].round(4)
    return top


# ══════════════════════════════════════════════════════════════════════════════
# PASO 7: VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════

def graficar_servidor(id_servidor: str, df_raw: pd.DataFrame,
                      df_metricas: pd.DataFrame, output_dir: Path):
    """
    Genera dos gráficas para un servidor detectado como anómalo:
      1. Evolución del patrimonio neto a lo largo del tiempo
      2. Comparación patrimonio neto vs ingresos anuales

    Parámetros:
      id_servidor: identificador del servidor en df_metricas
      df_raw: DataFrame con todos los registros limpios (uno por servidor/año)
      df_metricas: DataFrame con métricas calculadas
      output_dir: carpeta donde guardar las imágenes
    """
    # Datos del servidor en la serie temporal
    serie = df_raw[df_raw["id_servidor"] == id_servidor].sort_values("anio")
    if serie.empty:
        print(f"  [WARN] Sin datos temporales para: {id_servidor[:60]}")
        return

    info = df_metricas[df_metricas["id_servidor"] == id_servidor].iloc[0]
    nombre = info["nombre_completo"]
    cargo = info["cargo"]
    cagr_str = f"{info['cagr']*100:.1f}%" if pd.notna(info["cagr"]) else "N/A"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Servidor anómalo: {nombre}\n{cargo} — {info['institucion']}",
        fontsize=11, fontweight="bold", y=1.02
    )

    # ── Gráfica 1: Evolución del patrimonio neto ──────────────────────────────
    ax1 = axes[0]
    ax1.plot(serie["anio"], serie["patrimonio_neto"] / 1e6,
             marker="o", color="#d32f2f", linewidth=2, markersize=7)
    ax1.fill_between(serie["anio"], serie["patrimonio_neto"] / 1e6,
                     alpha=0.12, color="#d32f2f")
    ax1.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax1.set_title(f"Patrimonio neto (CAGR: {cagr_str})", fontsize=10)
    ax1.set_xlabel("Año")
    ax1.set_ylabel("Millones MXN")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(serie["anio"].unique())

    # ── Gráfica 2: Patrimonio neto vs Ingresos ────────────────────────────────
    ax2 = axes[1]
    anios = serie["anio"].values
    pat = serie["patrimonio_neto"].values / 1e6
    ing = serie["ingreso_anual_neto"].values / 1e6

    ax2.bar(anios - 0.2, pat, width=0.4, label="Patrimonio neto", color="#1976d2", alpha=0.85)
    ax2.bar(anios + 0.2, ing, width=0.4, label="Ingresos anuales", color="#388e3c", alpha=0.85)
    ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax2.set_title("Patrimonio neto vs Ingresos anuales", fontsize=10)
    ax2.set_xlabel("Año")
    ax2.set_ylabel("Millones MXN")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_xticks(anios)

    plt.tight_layout()

    # Nombre de archivo seguro (sin caracteres especiales)
    nombre_archivo = "".join(c if c.isalnum() else "_" for c in nombre[:40])
    ruta_img = output_dir / f"anomalo_{nombre_archivo}.png"
    plt.savefig(ruta_img, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta_img}")


def graficar_distribucion_cagr(df_modelo: pd.DataFrame, output_dir: Path):
    """
    Histograma de la distribución de CAGR de todos los servidores,
    marcando los anómalos detectados por Isolation Forest.
    Útil para mostrar a los asesores el contraste normal vs anómalo.
    """
    normales = df_modelo[df_modelo["anomalia"] == 1]["cagr"].dropna()
    anomalos = df_modelo[df_modelo["anomalia"] == -1]["cagr"].dropna()

    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.linspace(
        df_modelo["cagr"].quantile(0.01),
        df_modelo["cagr"].quantile(0.99),
        60
    )
    ax.hist(normales, bins=bins, color="#1976d2", alpha=0.6, label=f"Normales (n={len(normales):,})")
    ax.hist(anomalos, bins=bins, color="#d32f2f", alpha=0.7, label=f"Anómalos (n={len(anomalos):,})")
    ax.set_title("Distribución de CAGR patrimonial\n(Isolation Forest)", fontsize=12)
    ax.set_xlabel("CAGR (tasa de crecimiento anual compuesta)")
    ax.set_ylabel("Número de servidores")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    ruta = output_dir / "distribucion_cagr.png"
    plt.savefig(ruta, dpi=120)
    plt.close()
    print(f"  Guardada: {ruta}")


def graficar_scatter_patrimonio_ingreso(df_modelo: pd.DataFrame, output_dir: Path):
    """
    Scatter plot: patrimonio final vs ingresos promedio.
    Los puntos anómalos se resaltan en rojo.
    Sirve para visualizar cuáles servidores tienen patrimonio
    desproporcionado respecto a sus ingresos.
    """
    normales = df_modelo[df_modelo["anomalia"] == 1]
    anomalos = df_modelo[df_modelo["anomalia"] == -1]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        normales["ingreso_promedio"] / 1e6,
        normales["pat_neto_final"] / 1e6,
        alpha=0.3, s=15, color="#1976d2", label="Normales"
    )
    ax.scatter(
        anomalos["ingreso_promedio"] / 1e6,
        anomalos["pat_neto_final"] / 1e6,
        alpha=0.8, s=40, color="#d32f2f", label="Anómalos", zorder=5
    )

    ax.set_title("Patrimonio neto final vs Ingresos promedio anuales", fontsize=12)
    ax.set_xlabel("Ingreso promedio anual (millones MXN)")
    ax.set_ylabel("Patrimonio neto final (millones MXN)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))

    # Acotar ejes para mejorar visualización (excluye outliers extremos)
    ax.set_xlim(left=0, right=normales["ingreso_promedio"].quantile(0.98) / 1e6)
    ax.set_ylim(
        bottom=df_modelo["pat_neto_final"].quantile(0.01) / 1e6,
        top=df_modelo["pat_neto_final"].quantile(0.98) / 1e6,
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    ruta = output_dir / "scatter_patrimonio_ingreso.png"
    plt.savefig(ruta, dpi=120)
    plt.close()
    print(f"  Guardada: {ruta}")


# ══════════════════════════════════════════════════════════════════════════════
# EJECUCIÓN PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)

    # ── Paso 1: Leer y consolidar ─────────────────────────────────────────────
    print("=" * 60)
    print("PASO 1: Lectura y consolidación de datos")
    print("=" * 60)
    df_raw = cargar_todos_los_datos(BASE_DIR, excluir_sabg=EXCLUIR_SABG)

    # Guardar el consolidado crudo (opcional, puede ser grande)
    # df_raw.to_parquet(OUTPUT_DIR / "datos_consolidados.parquet", index=False)

    # ── Paso 2: Limpiar ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PASO 2: Limpieza de datos")
    print("=" * 60)
    df_limpio = limpiar_datos(df_raw)

    # ── Pasos 3 & 4: Métricas por servidor ───────────────────────────────────
    print("\n" + "=" * 60)
    print("PASOS 3 & 4: Cálculo de métricas por servidor")
    print("=" * 60)
    df_metricas = calcular_metricas_por_servidor(df_limpio)

    # ── Paso 5: Isolation Forest ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PASO 5: Detección de anomalías (Isolation Forest)")
    print("=" * 60)
    df_modelo = aplicar_isolation_forest(df_metricas)

    # ── Paso 6: Top 20 anómalos ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"PASO 6: Top {TOP_N} servidores más anómalos")
    print("=" * 60)
    top20 = top_anomalos(df_modelo, n=TOP_N)
    print(top20.to_string(index=False))

    # Guardar tabla como CSV
    ruta_csv = OUTPUT_DIR / f"top_{TOP_N}_anomalos.csv"
    top20.to_csv(ruta_csv, index=False, encoding="utf-8-sig")
    print(f"\nTabla guardada en: {ruta_csv}")

    # Guardar archivos intermedios para visualizaciones_reporte.py
    # metricas_servidores.csv: incluye columna 'anomalia' y 'score_anomalia'
    df_modelo.to_csv(OUTPUT_DIR / "metricas_servidores.csv", index=False, encoding="utf-8-sig")
    print(f"Métricas completas guardadas en: {OUTPUT_DIR / 'metricas_servidores.csv'}")

    # datos_limpios.csv: serie temporal con id_servidor para cruzar con métricas
    df_limpio.to_csv(OUTPUT_DIR / "datos_limpios.csv", index=False, encoding="utf-8-sig")
    print(f"Datos limpios guardados en: {OUTPUT_DIR / 'datos_limpios.csv'}")

    # ── Paso 7: Visualizaciones ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PASO 7: Generando visualizaciones")
    print("=" * 60)

    # Gráficas globales
    print("Gráficas de distribución y dispersión:")
    graficar_distribucion_cagr(df_modelo, OUTPUT_DIR)
    graficar_scatter_patrimonio_ingreso(df_modelo, OUTPUT_DIR)

    # Gráficas individuales para los top 5 más anómalos
    print("\nGráficas individuales (top 5 más anómalos):")
    top5_ids = (
        df_modelo[df_modelo["anomalia"] == -1]
        .sort_values("score_anomalia")
        .head(5)["id_servidor"]
        .tolist()
    )
    for id_serv in top5_ids:
        graficar_servidor(id_serv, df_limpio, df_modelo, OUTPUT_DIR)

    print("\n" + "=" * 60)
    print(f"MVP completado. Resultados en: {OUTPUT_DIR.resolve()}")
    print("=" * 60)
