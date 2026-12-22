# api_hackathon.py
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(
    title="API Predicción de Incendios - Hackathon",
    version="1.0",
    description="API backend para conectar el modelo de ensamble y los datos históricos con el frontend."
)

# Habilitar CORS para permitir peticiones desde cualquier origen web
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CARPETA_BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_PARQUET = os.path.join(CARPETA_BASE, "incendios_db_general_2012_2025.parquet")
RUTA_CSV = os.path.join(CARPETA_BASE, "hotspots_harmonized.csv")
RUTA_PREDICCIONES = os.path.join(CARPETA_BASE, "predicciones_ensamble.csv")

print("Cargando base maestra y artefactos del modelo...")
df_hotspots = pd.DataFrame()

try:
    if os.path.exists(RUTA_PARQUET):
        df_hotspots = pd.read_parquet(RUTA_PARQUET)
    elif os.path.exists(RUTA_CSV):
        df_hotspots = pd.read_csv(RUTA_CSV)
    else:
        print("Advertencia: No se encontró ni el .parquet ni el .csv en la carpeta del proyecto.")

    # Pre-procesar columnas de fecha al iniciar para que las consultas sean instantáneas
    if not df_hotspots.empty and "acq_date" in df_hotspots.columns:
        df_hotspots["acq_date"] = pd.to_datetime(df_hotspots["acq_date"])
        df_hotspots["anio"] = df_hotspots["acq_date"].dt.year
        df_hotspots["mes"] = df_hotspots["acq_date"].dt.month
        df_hotspots["acq_date_str"] = df_hotspots["acq_date"].dt.strftime("%Y-%m-%d")
        print(f"Base de datos cargada con éxito: {len(df_hotspots)} registros listos.")
except Exception as e:
    print(f"Error al cargar la base de datos: {e}")

# Opcional: Descomenta cuando tengas los archivos .pkl de tu modelo de ensamble en esta carpeta
# modelo_clasificador = joblib.load(os.path.join(CARPETA_BASE, "modelo_clasificador.pkl"))
# modelo_regressor = joblib.load(os.path.join(CARPETA_BASE, "modelo_regressor.pkl"))
# scaler = joblib.load(os.path.join(CARPETA_BASE, "scaler.pkl"))


@app.get("/")
def home():
    return {
        "status": "online",
        "registros_cargados": len(df_hotspots),
        "mensaje": "API de incendios del Hackathon operando al 100% 🚀"
    }


@app.get("/hotspots")
def obtener_hotspots(limit: int = 1000, anio: int = None, mes: int = None):
    """Devuelve los focos limpios para pintar en el mapa interactivo."""
    if df_hotspots.empty:
        raise HTTPException(status_code=404, detail="Base de datos de hotspots no disponible.")
    
    df = df_hotspots
    if anio is not None:
        df = df[df["anio"] == anio]
    if mes is not None:
        df = df[df["mes"] == mes]
    
    # Seleccionar columnas limpias serializables a JSON
    cols_excluir = ["acq_date"]
    cols_finales = [c for c in df.columns if c not in cols_excluir]
    resultado = df[cols_finales].head(limit).to_dict(orient="records")
    
    return {"total": len(resultado), "data": resultado}


@app.get("/calendario-quemas")
def calendario_quemas():
    """Devuelve la matriz de incendios por Año vs Mes para el Calendario de Actividad."""
    if df_hotspots.empty:
        raise HTTPException(status_code=404, detail="Base de datos no disponible.")
    
    matriz = (
        df_hotspots.groupby(["anio", "mes"])
        .agg(
            total_incendios=("frp", "count"),
            frp_promedio=("frp", "mean")
        )
        .reset_index()
        .sort_values(["anio", "mes"])
    )
    matriz["frp_promedio"] = matriz["frp_promedio"].round(2)
    return matriz.to_dict(orient="records")


@app.get("/predicciones")
def obtener_predicciones(anio: int = 2026):
    """Devuelve las proyecciones generadas por el modelo ensamblado."""
    if not os.path.exists(RUTA_PREDICCIONES):
        raise HTTPException(status_code=404, detail="Archivo 'predicciones_ensamble.csv' aún no generado.")
    
    df_pred = pd.read_csv(RUTA_PREDICCIONES