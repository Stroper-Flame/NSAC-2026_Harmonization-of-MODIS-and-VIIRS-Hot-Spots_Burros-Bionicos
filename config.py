import os

# Apunta directamente a tu carpeta existente
DIR_DATOS = "Data"

RUTA_PANEL = os.path.join(DIR_DATOS, "panel_maestro.parquet")
RUTA_SERIE_FINAL = os.path.join(DIR_DATOS, "serie_armonizada_mexico.parquet")
RUTA_DATASET_SKLEARN = os.path.join(DIR_DATOS, "dataset_armonizacion.joblib")
RUTA_MODELO = os.path.join(DIR_DATOS, "modelo_armonizacion.joblib")

# Bounding Box de México
LON_MIN, LAT_MIN, LON_MAX, LAT_MAX = -118.4, 14.5, -86.7, 32.7

# Parámetros espaciales y temporales
RES_GRADOS = 0.25  # ~25 km por celda
ANIO_INICIO_VIIRS = 2012  # Inicio operativo de VIIRS S-NPP
ANIO_FIN_ESTABLE = 2020  # Fin de ventana estable antes de deriva orbital
MAX_MESES_ACTIVOS = 8  # Umbral para filtrar volcanes/refinerías fijas