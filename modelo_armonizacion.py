import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.utils import Bunch
import config


def obtener_features(panel: pd.DataFrame) -> list[str]:
    return [
        c
        for c in panel.columns
        if c.startswith("modis_") and c.endswith(("_dia", "_lag1", "_regional"))
    ] + ["lat_grid", "lon_grid", "mes_sin", "mes_cos"]


def crear_dataset_sklearn(panel: pd.DataFrame) -> Bunch:
    features = obtener_features(panel)
    df_valid = panel[
        (panel["anio"] >= config.ANIO_INICIO_VIIRS)
        & (panel["anio"] <= config.ANIO_FIN_ESTABLE)
    ].dropna(subset=["viirs_tasa_dia"])

    return Bunch(
        data=df_valid[features],
        target=df_valid["viirs_tasa_dia"],
        feature_names=features,
        target_name="viirs_tasa_dia",
        meta=df_valid[["anio", "mes", "lat_grid", "lon_grid"]],
        DESCR="Dataset espaciotemporal MODIS -> VIIRS México (2012-2020)",
    )


def entrenar_y_proyectar(
    panel: pd.DataFrame, dataset: Bunch
) -> tuple[pd.DataFrame, HistGradientBoostingRegressor, dict]:
    features = dataset.feature_names
    X_all = dataset.data
    y_all = dataset.target
    anios = dataset.meta["anio"]

    # Validación temporal: entrenar <= 2018, validar 2019-2020
    mask_train = anios <= 2018
    mask_val = anios >= 2019

    modelo = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=200,
        learning_rate=0.05,
        max_depth=8,
        random_state=42,
    )

    modelo.fit(X_all[mask_train], y_all[mask_train])
    pred_val = modelo.predict(X_all[mask_val])

    metricas = {
        "mae_val": mean_absolute_error(y_all[mask_val], pred_val),
        "rmse_val": root_mean_squared_error(y_all[mask_val], pred_val),
    }

    # Reentrenar con toda la ventana estable (2012-2020)
    modelo.fit(X_all, y_all)

    # Proyectar sobre todo el historial
    panel = panel.copy()
    panel["viirs_tasa_dia_armonizada"] = modelo.predict(panel[features])
    panel["viirs_cnt_armonizado"] = panel["viirs_tasa_dia_armonizada"] * panel["dias_mes"]

    panel["serie_final_tasa_dia"] = np.where(
        panel["anio"] >= config.ANIO_INICIO_VIIRS,
        panel["viirs_tasa_dia"],
        panel["viirs_tasa_dia_armonizada"],
    )
    panel["serie_final_conteo"] = np.where(
        panel["anio"] >= config.ANIO_INICIO_VIIRS,
        panel["viirs_cnt"],
        panel["viirs_cnt_armonizado"].round(1),
    )
    panel["fuente_serie"] = np.where(
        panel["anio"] >= config.ANIO_INICIO_VIIRS,
        "VIIRS Observado",
        "MODIS Armonizado",
    )

    return panel, modelo, metricas