# Detección de Anomalías en la Evolución Patrimonial de Servidores Públicos

**Tesis de posgrado — Plataforma Digital Nacional (PDN), Sistema 1**

---

## Descripción del proyecto

Este proyecto analiza las declaraciones patrimoniales de servidores públicos mexicanos disponibles en el **Sistema 1 de la Plataforma Digital Nacional (PDN)**. El objetivo es identificar, mediante técnicas de aprendizaje automático no supervisado, a aquellos servidores cuya evolución patrimonial presenta comportamientos estadísticamente inusuales en relación con sus ingresos declarados.

El análisis es relevante para estudios de transparencia, combate a la corrupción e integridad pública, ya que permite detectar casos donde el crecimiento patrimonial no guarda proporción con los ingresos reportados por el servidor.

---

## Objetivos

1. **Consolidar** todas las declaraciones patrimoniales del Sistema 1 en un solo conjunto de datos analítico.
2. **Calcular** métricas de evolución patrimonial por servidor: patrimonio neto, variación anual, tasa de crecimiento anualizada (CAGR) y ratio patrimonio/ingresos.
3. **Detectar anomalías** usando Isolation Forest (scikit-learn), un algoritmo no supervisado robusto ante distribuciones no normales y escalas heterogéneas.
4. **Visualizar** los resultados para comunicar hallazgos de forma clara en el reporte de tesis.

---

## Estructura del repositorio

```
experimento_1_evolucion_patrimonial/
│
├── sistema_1/                          # Datos originales PDN (no incluidos en el repo)
│   ├── Entidades Federativas/
│   │   ├── Aguascalientes/
│   │   │   └── completo.json.gz
│   │   └── ... (20 estados)
│   └── Federacion/
│       ├── Banxico/completo.json.gz
│       ├── Cndh/completo.json.gz
│       ├── Inai/completo.json.gz
│       ├── Ine/completo.json.gz
│       └── SABG/completo.json.gz       # 2.1 GB — excluido por defecto en MVP
│
├── mvp_evolucion_patrimonial.py        # Pipeline principal (pasos 1-7)
├── visualizaciones_reporte.py          # Script de gráficas para el reporte
├── resultados/                         # Generado automáticamente al correr el pipeline
│   ├── top_20_anomalos.csv
│   ├── metricas_servidores.csv
│   ├── datos_limpios.csv
│   ├── distribucion_cagr.png
│   ├── scatter_patrimonio_ingreso.png
│   ├── anomalo_*.png
│   └── graficas_reporte/               # Generado por visualizaciones_reporte.py
│       ├── ranking_anomalos.png
│       ├── cagr_top20.png
│       ├── scatter_pat_vs_ingreso.png
│       ├── distribucion_patrimonio.png
│       ├── boxplot_por_entidad.png
│       ├── heatmap_correlacion.png
│       ├── evolucion_top5.png
│       └── ratio_ingreso_patrimonio.png
│
├── venv_s1_declaraciones/              # Entorno virtual Python (no incluido en repo)
└── README.md
```

---

## Datos

### Fuente
Plataforma Digital Nacional (PDN) — Sistema 1: Evolución Patrimonial, Declaración de Intereses y Constancia de Presentación de Declaración Fiscal.

### Cobertura
- **20 entidades federativas**: Aguascalientes, Baja California, Baja California Sur, Campeche, Chiapas, Chihuahua, Estado de México, Guanajuato, Guerrero, Jalisco, Michoacán, Morelos, Nayarit, Puebla, Quintana Roo, San Luis Potosí, Sinaloa, Tlaxcala, Zacatecas.
- **5 instituciones federales**: Banxico, CNDH, INAI, INE, SABG (SFP).
- **Tipos de declaración**: INICIAL, MODIFICACIÓN, CONCLUSIÓN.

### Campos utilizados

| Campo | Descripción |
|---|---|
| `metadata.actualizacion` | Fecha de la declaración |
| `metadata.tipo` | Tipo: INICIAL / MODIFICACIÓN / CONCLUSIÓN |
| `datosGenerales` | Nombre y apellidos del declarante |
| `datosEmpleoCargoComision` | Cargo, institución y nivel de gobierno |
| `ingresos.totalIngresosAnualesNetos.valor` | Ingresos anuales netos (MXN) |
| `bienesInmuebles.bienInmueble[].valorAdquisicion.valor` | Valor de adquisición de inmuebles |
| `vehiculos.vehiculo[].valorAdquisicion.valor` | Valor de adquisición de vehículos |
| `bienesMuebles.bienMueble[].valorAdquisicion.valor` | Valor de bienes muebles |
| `adeudos.adeudo[].montoOriginal.valor` | Monto original de adeudos/deudas |

> **Nota:** Las inversiones (`inversiones.inversion[]`) no contienen valor monetario en los datos, solo el tipo de instrumento financiero, por lo que no se incluyen en el cálculo del patrimonio.

---

## Metodología

### Definición de patrimonio neto

```
Patrimonio bruto = Σ(inmuebles) + Σ(vehículos) + Σ(bienes muebles)
Patrimonio neto  = Patrimonio bruto - Σ(adeudos)
```

Se usa `valorAdquisicion` (precio de compra declarado) como proxy del valor de los activos, dado que la PDN no siempre registra valor catastral o valor de mercado actualizado.

### Identificador de servidor

No existe RFC ni CURP en los campos públicos de `datosGenerales`. El identificador de servidor se construye como:

```
id_servidor = nombre + primerApellido + segundoApellido + nombreEntePublico
```

Esto puede generar colisiones entre homónimos en la misma institución. Para el MVP esto es aceptable; en una versión productiva se recomienda solicitar el campo de RFC o CURP a la PDN.

### Cálculo de CAGR

La tasa de crecimiento anual compuesta del patrimonio se calcula como:

```
CAGR = (Patrimonio_final / Patrimonio_inicial)^(1 / n_años) - 1
```

Solo se calcula cuando `Patrimonio_inicial > 0` y `n_años > 0`. Si el patrimonio inicial es cero o negativo, la CAGR se registra como `NaN`.

### Isolation Forest

El modelo se entrena con las siguientes características:

| Característica | Justificación |
|---|---|
| `pat_neto_final` | Detecta patrimonios absolutamente altos |
| `variacion_promedio_anual` | Detecta crecimiento sostenido acelerado |
| `variacion_max_anual` | Detecta saltos bruscos en un solo año |
| `cagr` | Tasa de crecimiento compuesta inusual |
| `ratio_pat_ingreso` | Patrimonio desproporcionado vs ingresos |

**Parámetros:**
- `contamination = 0.05` (se asume que ~5% de los datos son anómalos)
- `n_estimators = 200`
- `random_state = 42`

El score de anomalía es negativo para anómalos; valores más negativos indican mayor anomalía.

---

## Requisitos

### Dependencias Python

```
pandas >= 2.0
numpy >= 1.24
matplotlib >= 3.7
scikit-learn >= 1.3
```

### Instalación

```bash
# Crear y activar el entorno virtual (ya incluido en el repo si clonaste completo)
python -m venv venv_s1_declaraciones
venv_s1_declaraciones\Scripts\activate   # Windows
# source venv_s1_declaraciones/bin/activate  # Linux/Mac

# Instalar dependencias
pip install pandas numpy matplotlib scikit-learn
```

---

## Ejecución

### Paso 1: Correr el pipeline principal

```bash
# Activar el entorno virtual
venv_s1_declaraciones\Scripts\activate

# Correr el pipeline completo (excluye SABG de 2.1 GB por defecto)
python mvp_evolucion_patrimonial.py
```

**Tiempo estimado:** 5-15 minutos dependiendo del hardware (sin SABG).

Para incluir el archivo SABG (Secretaría de la Función Pública, ~2.1 GB descomprimido), editar en `mvp_evolucion_patrimonial.py`:

```python
EXCLUIR_SABG = False  # Cambia de True a False
```

### Paso 2: Generar gráficas para el reporte

Una vez que el pipeline generó los CSVs en `resultados/`:

```bash
python visualizaciones_reporte.py
```

Las gráficas se guardan en `resultados/graficas_reporte/`.

### Archivos generados

| Archivo | Descripción |
|---|---|
| `resultados/top_20_anomalos.csv` | Ranking de los 20 servidores más anómalos |
| `resultados/metricas_servidores.csv` | Métricas completas de todos los servidores (con etiqueta anomalía) |
| `resultados/datos_limpios.csv` | Serie temporal limpia (un registro por servidor/año) |
| `resultados/graficas_reporte/*.png` | 8 gráficas para el reporte de tesis |

---

## Consideraciones y limitaciones

1. **Valor de adquisición vs. valor de mercado**: Los montos de activos representan el precio histórico de compra, no el valor actual. Esto puede subestimar el patrimonio real de servidores con activos adquiridos hace muchos años.

2. **Inversiones sin valor monetario**: El campo de inversiones en la PDN no incluye montos, solo el tipo de instrumento (AFORE, fondos, etc.). Esto excluye potencialmente una parte significativa del patrimonio financiero.

3. **Ausencia de RFC/CURP**: La falta de un identificador único confiable obliga a usar el nombre como proxy, lo que puede generar tanto falsos positivos (mismo nombre = personas distintas) como falsos negativos (misma persona con nombre registrado diferente).

4. **Declaraciones incompletas**: Muchos servidores solo tienen declaración INICIAL o solo tienen declaraciones de un año. Solo se analizan servidores con 2 o más años de datos.

5. **SABG excluido en MVP**: El archivo de la Secretaría de la Función Pública contiene datos federales voluminosos. Para el análisis final se recomienda incluirlo.

---

## Estructura del código

```
mvp_evolucion_patrimonial.py
│
├── encontrar_archivos()         # Descubrir todos los .json.gz
├── parsear_registro()           # Extraer campos de un registro JSON
├── cargar_todos_los_datos()     # Paso 1: consolidar todos los archivos
├── limpiar_datos()              # Paso 2: deduplicar y filtrar
├── calcular_metricas_por_servidor()  # Pasos 3-4: CAGR, variaciones
├── aplicar_isolation_forest()   # Paso 5: detección de anomalías
├── top_anomalos()               # Paso 6: ranking
└── graficar_*()                 # Paso 7: visualizaciones

visualizaciones_reporte.py
│
├── cargar_top20()               # Lee top_20_anomalos.csv
├── cargar_metricas()            # Lee metricas_servidores.csv
├── cargar_serie_temporal()      # Lee datos_limpios.csv
├── grafica_ranking_anomalos()   # Barras horizontales por score
├── grafica_cagr_top20()         # CAGR del top 20
├── grafica_scatter_*()          # Scatter patrimonio vs ingresos
├── grafica_distribucion_*()     # Histograma patrimonio
├── grafica_boxplot_*()          # Boxplot por entidad
├── grafica_heatmap_*()          # Correlación entre variables
├── grafica_evolucion_top5()     # Líneas temporales
└── imprimir_estadisticas()      # Estadísticas para el reporte
```

---

## Autor

Tesis de maestría — 2025
Datos: Plataforma Digital Nacional — [https://www.plataformadigitalnacional.org](https://www.plataformadigitalnacional.org)
