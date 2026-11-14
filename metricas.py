import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    mean_poisson_deviance,
)
from sklearn.utils import Bunch
import config


def _calcular_metricas_bloque(sub_df: pd.DataFrame, nombre_periodo: str) -> dict:
    # A) Nivel Celda-Mes (tasa diaria)
    y_true_celda = sub_df["viirs_tasa_dia"].values
    y_pred_celda = sub_df["pred_tasa_strict"].values
    y_pred_clip = np.clip(y_pred_celda, 1e-9, None)

    mae_celda = mean_absolute_error(y_true_celda, y_pred_celda)
    rmse_celda = root_mean_squared_error(y_true_celda, y_pred_celda)
    dev_poisson = mean_poisson_deviance(y_true_celda, y_pred_clip)

    # B) Nivel Nacional Mensual (conteo total México)
    mensual = sub_df.groupby(["anio", "mes"])[["viirs_cnt", "pred_cnt_strict"]].sum()
    y_true_nac = mensual["viirs_cnt"].values
    y_pred_nac = mensual["pred_cnt_strict"].values

    mae_nac = mean_absolute_error(y_true_nac, y_pred_nac)
    rmse_nac = root_mean_squared_error(y_true_nac, y_pred_nac)
    r2_nac = r2_score(y_true_nac, y_pred_nac)
    corr_nac = np.corrcoef(y_true_nac, y_pred_nac)[0, 1]
    sesgo_pct = ((y_pred_nac.sum() - y_true_nac.sum()) / y_true_nac.sum()) * 100
    mape_nac = np.mean(np.abs((y_true_nac - y_pred_nac) / np.maximum(y_true_nac, 1))) * 100

    return {
        "Periodo": nombre_periodo,
        "MAE_Celda (focos/día)": round(mae_celda, 4),
        "RMSE_Celda (focos/día)": round(rmse_celda, 4),
        "Poisson_Deviance": round(dev_poisson, 4),
        "R2_Nacional_Mensual": round(r2_nac, 4),
        "Pearson_r": round(corr_nac, 4),
        "MAE_Nacional (focos/mes)": round(mae_nac, 1),
        "RMSE_Nacional (focos/mes)": round(rmse_nac, 1),
        "MAPE_Nacional (%)": round(mape_nac, 2),
        "Sesgo_Relativo (%)": round(sesgo_pct, 2),
    }


def evaluar_armonizacion(
    panel: pd.DataFrame,
    dataset: Bunch,
    graficar: bool = True,
) -> pd.DataFrame:
    """
    Evalúa el modelo de armonización con un corte temporal estricto (train <= 2018)
    para evitar fuga de datos en la ventana de validación (2019-2020) y auditar
    el comportamiento post-deriva orbital (2021-2025).
    """
    features = dataset.feature_names
    mask_train = dataset.meta["anio"] <= 2018

    modelo_eval = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=200,
        learning_rate=0.05,
        max_depth=8,
        random_state=42,
    )
    modelo_eval.fit(dataset.data[mask_train], dataset.target[mask_train])

    df_eval = panel.copy()
    df_eval["pred_tasa_strict"] = modelo_eval.predict(df_eval[features])
    df_eval["pred_cnt_strict"] = df_eval["pred_tasa_strict"] * df_eval["dias_mes"]

    bloques = [
        ("Entrenamiento (2012-2018)", (df_eval["anio"] >= config.ANIO_INICIO_VIIRS) & (df_eval["anio"] <= 2018)),
        ("Validación Estable (2019-2020)", (df_eval["anio"] >= 2019) & (df_eval["anio"] <= config.ANIO_FIN_ESTABLE)),
        ("Post-Deriva Orbital (2021-2025)", (df_eval["anio"] > config.ANIO_FIN_ESTABLE)),
    ]

    resultados = [
        _calcular_metricas_bloque(df_eval[mask], nombre)
        for nombre, mask in bloques
        if mask.any()
    ]
    tabla_metricas = pd.DataFrame(resultados)

    if graficar:
        val_mensual = (
            df_eval[(df_eval["anio"] >= 2019) & (df_eval["anio"] <= config.ANIO_FIN_ESTABLE)]
            .groupby(["anio", "mes"])[["viirs_cnt", "pred_cnt_strict"]]
            .sum()
            .reset_index()
        )

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # 1. Dispersión Real vs Predicho
        axes[0].scatter(
            val_mensual["viirs_cnt"],
            val_mensual["pred_cnt_strict"],
            color="darkorange",
            alpha=0.8,
            edgecolors="k",
        )
        lim_max = max(val_mensual["viirs_cnt"].max(), val_mensual["pred_cnt_strict"].max()) * 1.05
        axes[0].plot([0, lim_max], [0, lim_max], "r--", label="Identidad (y = x)")
        axes[0].set_title("Validación 2019–2020: VIIRS Real vs Armonizado (Mensual)")
        axes[0].set_xlabel("VIIRS Observado (focos/mes)")
        axes[0].set_ylabel("Predicción Armonizada (focos/mes)")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 2. Residuales
        residuales = val_mensual["pred_cnt_strict"] - val_mensual["viirs_cnt"]
        axes[1].bar(range(len(residuales)), residuales, color="steelblue", alpha=0.8)
        axes[1].axhline(0, color="red", linestyle="--")
        axes[1].set_title("Residuales Mensuales (Predicho - Real) en 2019–2020")
        axes[1].set_xlabel("Mes de validación (0 = Ene 2019, 23 = Dic 2020)")
        axes[1].set_ylabel("Error de conteo (focos/mes)")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    return tabla_metricas