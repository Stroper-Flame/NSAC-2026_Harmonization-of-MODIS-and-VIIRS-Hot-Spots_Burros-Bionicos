import glob
import numpy as np
import pandas as pd
import config


def cargar_parquets(patron: str) -> pd.DataFrame:
    archivos = sorted(glob.glob(patron))
    if not archivos:
        raise FileNotFoundError(f"No se encontraron archivos con el patrón: {patron}")
    return pd.concat([pd.read_parquet(f) for f in archivos], ignore_index=True)


def limpiar_y_filtrar(
    df_modis: pd.DataFrame,
    df_viirs: pd.DataFrame,
    res_grados: float = config.RES_GRADOS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 1. Filtro de calidad semántica, confianza y borde de barrido (VZA <= 30°)
    mod = df_modis[
        (df_modis["type"] == 0)
        & (df_modis["confidence"] >= 30)
        & ((df_modis["scan"] * df_modis["track"]) <= 1.6)
    ].copy()

    vir = df_viirs[
        (df_viirs["confidence"] != "l")
        & ((df_viirs["scan"] * df_viirs["track"]) <= 0.6)
    ].copy()

    # Estandarizar identificador de plataforma MODIS
    mod["satellite"] = (
        mod["satellite"]
        .astype(str)
        .str.strip()
        .replace({"T": "Terra", "A": "Aqua"})
    )

    # 2. Variables temporales y coordenadas de malla regular
    for d in (mod, vir):
        d["fecha"] = pd.to_datetime(d["acq_date"])
        d["anio"] = d["fecha"].dt.year
        d["mes"] = d["fecha"].dt.month
        d["lat_grid"] = (d["latitude"] / res_grados).round() * res_grados
        d["lon_grid"] = (d["longitude"] / res_grados).round() * res_grados

    # 3. Excluir fuentes estacionarias (>8 meses activos al año)
    def excluir_estacionarios(df: pd.DataFrame) -> pd.DataFrame:
        meses_activos = df.groupby(["lat_grid", "lon_grid", "anio"])["mes"].transform("nunique")
        return df[meses_activos <= config.MAX_MESES_ACTIVOS].copy()

    return excluir_estacionarios(mod), excluir_estacionarios(vir)


def construir_panel_espaciotemporal(mod: pd.DataFrame, vir: pd.DataFrame) -> pd.DataFrame:
    keys = ["anio", "mes", "lat_grid", "lon_grid"]

    # Separar Terra y Aqua en conteos y FRP
    agg_mod = mod.pivot_table(
        index=keys,
        columns="satellite",
        values="frp",
        aggfunc=["count", "sum"],
        fill_value=0,
    ).reset_index()
    agg_mod.columns = [
        f"modis_{stat}_{sat.lower()}" if sat else stat
        for stat, sat in agg_mod.columns
    ]

    # Agregar VIIRS (referencia de alta sensibilidad)
    agg_vir = (
        vir.groupby(keys)
        .agg(viirs_cnt=("frp", "count"), viirs_frp=("frp", "sum"))
        .reset_index()
    )

    panel = pd.merge(agg_mod, agg_vir, on=keys, how="outer")

    cols_modis = [c for c in panel.columns if c.startswith("modis_")]
    panel[cols_modis] = panel[cols_modis].fillna(0)

    # Rellenar ceros reales en VIIRS únicamente durante su periodo operativo (>= 2012)
    mask_viirs = panel["anio"] >= config.ANIO_INICIO_VIIRS
    panel.loc[mask_viirs, ["viirs_cnt", "viirs_frp"]] = panel.loc[
        mask_viirs, ["viirs_cnt", "viirs_frp"]
    ].fillna(0)

    # Normalizar por días del mes D(t) -> Tasa diaria comparable
    panel["dias_mes"] = pd.to_datetime(
        dict(year=panel["anio"], month=panel["mes"], day=1)
    ).dt.days_in_month

    for col in cols_modis:
        panel[f"{col}_dia"] = panel[col] / panel["dias_mes"]
    panel["viirs_tasa_dia"] = panel["viirs_cnt"] / panel["dias_mes"]

    # Ingeniería de características espaciotemporales (memoria temporal + contexto espacial)
    panel = panel.sort_values(["lat_grid", "lon_grid", "anio", "mes"]).reset_index(drop=True)

    for sat in ["terra", "aqua"]:
        col_dia = f"modis_count_{sat}_dia"
        if col_dia in panel.columns:
            panel[f"{col_dia}_lag1"] = (
                panel.groupby(["lat_grid", "lon_grid"])[col_dia].shift(1).fillna(0)
            )
            panel[f"{col_dia}_regional"] = panel.groupby(["anio", "mes"])[col_dia].transform("mean")

    # Codificación cíclica del mes
    panel["mes_sin"] = np.sin(2 * np.pi * panel["mes"] / 12.0)
    panel["mes_cos"] = np.cos(2 * np.pi * panel["mes"] / 12.0)

    return panel