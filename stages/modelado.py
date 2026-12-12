"""Etapa de modelado matemático de la relación espaciamiento-velocidad mediante SciPy.

Ajusta y compara dos modelos usando `scipy.optimize.curve_fit`:
  1. Modelo lineal de referencia:   v(s) = a + b * s
  2. Modelo de Weidmann:            v(s) = v0 * (1 - exp((ell - s) / (v0 * T)))

Incluye:
  - Restricciones (bounds) y valores iniciales (p0) físicamente válidos para Weidmann.
  - Métricas MSE, RMSE y R² (R² solo cuando existe variabilidad suficiente en v).
  - Residuos e_i = v_i - v_hat_i y estadísticas de dispersión de errores.
  - Incertidumbre de parámetros: SE(θ_j) = sqrt(Cov(θ)_jj) e IC 95% = θ_hat ± 1.96*SE,
    reportados como válidos solo cuando la covarianza es finita, bien condicionada y
    los parámetros no quedan pegados a los límites del ajuste.
  - Validación fuera de muestra sin fuga temporal. Se corren las DOS estrategias y las dos
    quedan en los CSV (columna estrategia_validacion), para compararlas en el informe:
      * `bloques_temporales`: reserva el bloque final (1 - proporcion_entrenamiento) de
        cada experimento con un margen de separación (embargo) igual a ventana_suavizado
        frames para evitar autocorrelación inmediata en la frontera. El test sale de los
        mismos experimentos del ajuste: mide cuánto aguanta el modelo dentro de condiciones
        ya vistas.
      * `experimentos`: reserva experimentos completos para test, así que mide si el modelo
        generaliza a condiciones (densidades) que no vio. Con la partición fija
        (PARTICION_EXPERIMENTOS) se ajusta con 01, 03, 05 y 07, se evalúa con 02, 04, 06 y 08
        y el 09 queda aparte (conjunto "aparte"): se evalúa con el modelo ya ajustado, nunca
        entra al ajuste. Si los nombres no calzan con la partición fija, se reserva un
        experimento de cada tantos estratificado por espaciamiento medio. Con menos de
        2 experimentos se vuelve a bloques temporales (respaldo documentado).
  La estrategia pedida con --estrategia-validacion es la principal: define las predicciones
  exportadas y los atributos del objeto (estrategia_efectiva, experimentos_test, ...).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from pipeline.paralelo import guardar_csvs

ARCHIVO_PARAMETROS = "modelado_parametros.csv"
ARCHIVO_METRICAS = "modelado_metricas.csv"
ARCHIVO_RESIDUOS_RESUMEN = "modelado_resumen_residuos.csv"
CARPETA_MODELADO = "modelado"

Z_IC95 = 1.96
MIN_OBSERVACIONES_AJUSTE = 10
UMBRAL_VARIABILIDAD_R2 = 1e-12
MAX_CONDICION_COV = 1e12

ESTRATEGIA_BLOQUES = "bloques_temporales"
ESTRATEGIA_EXPERIMENTOS = "experimentos"

# Partición fija por experimentos, por el código al final del nombre (uni_corr_500_01 -> "01").
# ajuste: entra al ajuste | test: se evalúa fuera de muestra | lo demás (el 09) queda aparte:
# se evalúa con el modelo ya ajustado y no entra al ajuste. El 09 tiene 20,6 % de tiempo
# detenido y un flujo de 1,3 p/s, así que se analiza como caso de extrapolación.
PARTICION_EXPERIMENTOS = {
    "ajuste": ("01", "03", "05", "07"),
    "test": ("02", "04", "06", "08"),
}

COLUMNAS_PARAMETROS = [
    "alcance",
    "estrategia_validacion",
    "modelo",
    "convergio",
    "parametro",
    "valor",
    "error_estandar",
    "ic95_inferior",
    "ic95_superior",
    "incertidumbre_valida",
    "nota_incertidumbre",
]

COLUMNAS_METRICAS = [
    "alcance",
    "estrategia_validacion",
    "modelo",
    "conjunto",
    "n",
    "mse",
    "rmse",
    "r2",
    "r2_valido",
    "residuo_medio",
    "residuo_std",
    "residuo_max_abs",
]

COLUMNAS_RESIDUOS_RESUMEN = [
    "alcance",
    "estrategia_validacion",
    "modelo",
    "conjunto",
    "n",
    "media",
    "mediana",
    "desviacion_estandar",
    "p05",
    "p95",
    "min",
    "max",
    "max_abs",
]

COLUMNAS_PREDICCIONES = [
    "experimento",
    "conjunto",
    "id_peaton",
    "frame",
    "tiempo_s",
    "s_mean",
    "v_observada",
    "v_pred_lineal",
    "residuo_lineal",
    "v_pred_weidmann",
    "residuo_weidmann",
]


def modelo_lineal(s: np.ndarray, a: float, b: float) -> np.ndarray:
    """Modelo lineal de referencia: v(s) = a + b * s."""
    return a + b * s


def modelo_weidmann(s: np.ndarray, v0: float, T: float, ell: float) -> np.ndarray:
    """Modelo de Weidmann: v(s) = v0 * (1 - exp((ell - s) / (v0 * T)))."""
    exponente = np.clip((ell - s) / (v0 * T), -500.0, 500.0)
    return v0 * (1.0 - np.exp(exponente))


def calcular_metricas(v_obs: np.ndarray, v_pred: np.ndarray) -> dict[str, Any]:
    """Calcula MSE, RMSE, R² (solo con variabilidad suficiente) y resumen de residuos."""
    obs = np.asarray(v_obs, dtype=float)
    pred = np.asarray(v_pred, dtype=float)
    validos = np.isfinite(obs) & np.isfinite(pred)
    obs = obs[validos]
    pred = pred[validos]
    n = int(len(obs))
    if n == 0:
        return {
            "n": 0,
            "mse": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "r2_valido": False,
            "residuo_medio": float("nan"),
            "residuo_std": float("nan"),
            "residuo_max_abs": float("nan"),
        }

    residuos = obs - pred
    mse = float(np.mean(residuos**2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(residuos**2))
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    if n >= 2 and ss_tot > UMBRAL_VARIABILIDAD_R2:
        r2 = float(1.0 - ss_res / ss_tot)
        r2_valido = True
    else:
        r2 = float("nan")
        r2_valido = False

    return {
        "n": n,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "r2_valido": r2_valido,
        "residuo_medio": float(np.mean(residuos)),
        "residuo_std": float(np.std(residuos, ddof=1)) if n >= 2 else float("nan"),
        "residuo_max_abs": float(np.max(np.abs(residuos))),
    }


@dataclass
class AjusteModelo:
    """Resultado completo de un ajuste de curva con curve_fit."""

    nombre: str
    nombres_parametros: tuple[str, ...]
    parametros: np.ndarray | None
    covarianza: np.ndarray | None
    bounds: tuple[np.ndarray, np.ndarray] | None
    convergio: bool
    nota: str = ""

    def predecir(self, s: np.ndarray) -> np.ndarray:
        s_arr = np.asarray(s, dtype=float)
        if not self.convergio or self.parametros is None:
            return np.full(len(s_arr), np.nan, dtype=float)
        if self.nombre == "lineal":
            return modelo_lineal(s_arr, *self.parametros)
        return modelo_weidmann(s_arr, *self.parametros)

    def filas_parametros(self, alcance: str, estrategia: str) -> list[dict[str, Any]]:
        if not self.convergio or self.parametros is None:
            return [
                {
                    "alcance": alcance,
                    "estrategia_validacion": estrategia,
                    "modelo": self.nombre,
                    "convergio": False,
                    "parametro": p,
                    "valor": float("nan"),
                    "error_estandar": float("nan"),
                    "ic95_inferior": float("nan"),
                    "ic95_superior": float("nan"),
                    "incertidumbre_valida": False,
                    "nota_incertidumbre": self.nota or "El ajuste no convergió.",
                }
                for p in self.nombres_parametros
            ]

        cov = self.covarianza
        cov_valida = (
            cov is not None
            and cov.shape == (len(self.parametros), len(self.parametros))
            and bool(np.all(np.isfinite(cov)))
            and bool(np.all(np.diag(cov) >= 0.0))
        )
        cond_ok = False
        if cov_valida and cov is not None:
            try:
                cond_ok = bool(np.isfinite(np.linalg.cond(cov)) and np.linalg.cond(cov) < MAX_CONDICION_COV)
            except np.linalg.LinAlgError:
                cond_ok = False

        se_arr = np.sqrt(np.diag(cov)) if cov_valida and cov is not None else np.full(len(self.parametros), np.nan)
        filas: list[dict[str, Any]] = []
        for i, nombre_p in enumerate(self.nombres_parametros):
            val = float(self.parametros[i])
            se = float(se_arr[i]) if np.isfinite(se_arr[i]) else float("nan")
            en_borde = False
            if self.bounds is not None:
                lo, hi = float(self.bounds[0][i]), float(self.bounds[1][i])
                en_borde = (np.isfinite(lo) and abs(val - lo) <= 1e-6) or (np.isfinite(hi) and abs(val - hi) <= 1e-6)

            valida = cov_valida and cond_ok and np.isfinite(se) and not en_borde
            if valida:
                ic_inf = val - Z_IC95 * se
                ic_sup = val + Z_IC95 * se
                nota = "Aproximación asintótica (asume independencia; autocorrelación temporal puede subestimar SE)."
            else:
                ic_inf = float("nan")
                ic_sup = float("nan")
                if en_borde:
                    nota = "Parámetro en límite (bound); IC95% asintótico no válido."
                elif not cov_valida:
                    nota = "Matriz de covarianza no finita o inválida."
                else:
                    nota = "Matriz de covarianza mal condicionada; IC95% no confiable."

            filas.append({
                "alcance": alcance,
                "estrategia_validacion": estrategia,
                "modelo": self.nombre,
                "convergio": True,
                "parametro": nombre_p,
                "valor": val,
                "error_estandar": se,
                "ic95_inferior": ic_inf,
                "ic95_superior": ic_sup,
                "incertidumbre_valida": valida,
                "nota_incertidumbre": nota,
            })
        return filas


def _codigo_experimento(nombre: str) -> str:
    """Código al final del nombre: uni_corr_500_01 -> '01'."""
    return nombre.rsplit("_", 1)[-1]


class ModeladoVelocidadEspaciamiento(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Ajusta, evalúa y valida los modelos lineal y de Weidmann con SciPy."""

    def __init__(
        self,
        ajustar_por_experimento: bool = True,
        exportar_predicciones: bool = True,
        maxfev: int = 20000,
        particion_experimentos: dict[str, tuple[str, ...]] | None = PARTICION_EXPERIMENTOS,
    ) -> None:
        self.ajustar_por_experimento = ajustar_por_experimento
        self.exportar_predicciones = exportar_predicciones
        self.maxfev = maxfev
        # None desactiva la partición fija y deja solo la estratificada por espaciamiento medio
        self.particion_experimentos = particion_experimentos
        self.parametros = pd.DataFrame(columns=COLUMNAS_PARAMETROS)
        self.metricas = pd.DataFrame(columns=COLUMNAS_METRICAS)
        self.resumen_residuos = pd.DataFrame(columns=COLUMNAS_RESIDUOS_RESUMEN)
        # ajustes de la estrategia principal y de cada estrategia ejecutada (pa las figuras)
        self.ajustes_globales: dict[str, AjusteModelo] = {}
        self.ajustes_por_estrategia: dict[str, dict[str, AjusteModelo]] = {}
        self.estrategia_efectiva: str = ""
        self.estrategias_ejecutadas: list[str] = []
        self.experimentos_test: list[str] = []
        self.experimentos_aparte: list[str] = []

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        for exp in experimentos:
            if exp.espaciamiento is None:
                raise ValueError(
                    f"{exp.nombre}: falta exp.espaciamiento; ejecuta AnalisisEspaciamiento "
                    "antes de ModeladoVelocidadEspaciamiento."
                )

        con_datos = [exp for exp in experimentos if not exp.espaciamiento.empty]
        filas_params: list[dict[str, Any]] = []
        filas_metricas: list[dict[str, Any]] = []
        filas_residuos: list[dict[str, Any]] = []
        self.ajustes_globales = {}
        self.ajustes_por_estrategia = {}
        self.estrategias_ejecutadas = []
        self.experimentos_test = []
        self.experimentos_aparte = []

        if not con_datos:
            print("  Modelado: sin observaciones válidas de espaciamiento para ajustar modelos.")
            self.parametros = pd.DataFrame(columns=COLUMNAS_PARAMETROS)
            self.metricas = pd.DataFrame(columns=COLUMNAS_METRICAS)
            self.resumen_residuos = pd.DataFrame(columns=COLUMNAS_RESIDUOS_RESUMEN)
            self._exportar_salidas(experimentos, contexto)
            return experimentos

        # 1. Modelo global con cada estrategia de validación (sin fuga temporal).
        # La pedida por el usuario va primero y es la principal; la otra queda al lado
        # para comparar en el informe. Con un solo experimento no hay nada que comparar.
        principal = contexto.estrategia_validacion
        estrategias = [principal]
        if len(con_datos) >= 2:
            estrategias.append(ESTRATEGIA_BLOQUES if principal == ESTRATEGIA_EXPERIMENTOS else ESTRATEGIA_EXPERIMENTOS)

        resumenes: list[tuple[str, list[str], list[str]]] = []
        for i, estrategia in enumerate(estrategias):
            train, test, aparte, estrategia_ef, exps_test, exps_aparte = self._separar_global(
                con_datos, contexto, estrategia
            )
            aj_lin, aj_wei = self._ajustar_y_registrar(
                alcance="global",
                estrategia=estrategia_ef,
                train_df=train,
                test_df=test,
                filas_params=filas_params,
                filas_metricas=filas_metricas,
                filas_residuos=filas_residuos,
                aparte_df=aparte,
            )
            self.ajustes_por_estrategia[estrategia_ef] = {"lineal": aj_lin, "weidmann": aj_wei}
            self.estrategias_ejecutadas.append(estrategia_ef)
            resumenes.append((estrategia_ef, exps_test, exps_aparte))

            if i == 0:
                self.estrategia_efectiva = estrategia_ef
                self.experimentos_test = exps_test
                self.experimentos_aparte = exps_aparte
                self.ajustes_globales = {"lineal": aj_lin, "weidmann": aj_wei}
                # predicciones y residuos de la estrategia principal sobre cada experimento
                pred_global = self._construir_tabla_predicciones(train, test, aj_lin, aj_wei, aparte)
                for exp in experimentos:
                    sub = pred_global[pred_global["experimento"] == exp.nombre].reset_index(drop=True)
                    exp.predicciones_modelado = sub

        # 2. Ajustes individuales por experimento (usando bloques temporales propios)
        if self.ajustar_por_experimento:
            for exp in con_datos:
                tr_e, te_e = self._separar_bloques_temporales(
                    exp.espaciamiento.assign(experimento=exp.nombre),
                    proporcion=contexto.proporcion_entrenamiento,
                    embargo_frames=contexto.ventana_suavizado,
                )
                self._ajustar_y_registrar(
                    alcance=exp.nombre,
                    estrategia=ESTRATEGIA_BLOQUES,
                    train_df=tr_e,
                    test_df=te_e,
                    filas_params=filas_params,
                    filas_metricas=filas_metricas,
                    filas_residuos=filas_residuos,
                )

        self.parametros = pd.DataFrame(filas_params, columns=COLUMNAS_PARAMETROS)
        self.metricas = pd.DataFrame(filas_metricas, columns=COLUMNAS_METRICAS)
        self.resumen_residuos = pd.DataFrame(filas_residuos, columns=COLUMNAS_RESIDUOS_RESUMEN)
        for estrategia_ef, exps_test, exps_aparte in resumenes:
            self._imprimir_resumen_global(estrategia_ef, exps_test, exps_aparte)
        self._exportar_salidas(experimentos, contexto)
        return experimentos

    def _separar_global(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
        estrategia: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, list[str], list[str]]:
        """Separa train, test y aparte según la estrategia, sin mezcla aleatoria de frames.

        Devuelve (train, test, aparte, estrategia efectiva, nombres de test, nombres aparte).
        """
        if estrategia == ESTRATEGIA_EXPERIMENTOS and len(experimentos) >= 2:
            fija = self._separar_experimentos_fijo(experimentos)
            if fija is not None:
                return fija

            # ordenar por espaciamiento medio y seleccionar test estratificado
            ordenados = sorted(experimentos, key=lambda e: float(e.espaciamiento["s_mean"].mean()))
            n_exp = len(ordenados)
            n_test = max(1, min(n_exp - 1, int(round(n_exp * (1.0 - contexto.proporcion_entrenamiento)))))
            posiciones_test = sorted({
                int(round((i + 1) * (n_exp - 1) / (n_test + 1))) if n_exp > 2 else n_exp - 1
                for i in range(n_test)
            })
            # garantizar exactamente n_test experimentos distintos
            idx_test = set(posiciones_test)
            for cand in range(n_exp - 1, -1, -1):
                if len(idx_test) >= n_test:
                    break
                idx_test.add(cand)
            nombres_test = [ordenados[i].nombre for i in sorted(idx_test)]
            train_partes = [
                e.espaciamiento.assign(experimento=e.nombre)
                for i, e in enumerate(ordenados)
                if i not in idx_test
            ]
            test_partes = [
                e.espaciamiento.assign(experimento=e.nombre)
                for i, e in enumerate(ordenados)
                if i in idx_test
            ]
            return (
                pd.concat(train_partes, ignore_index=True),
                pd.concat(test_partes, ignore_index=True),
                pd.DataFrame(),
                ESTRATEGIA_EXPERIMENTOS,
                nombres_test,
                [],
            )

        # estrategia bloques_temporales (o respaldo cuando solo hay 1 experimento)
        estrategia_ef = (
            ESTRATEGIA_BLOQUES
            if estrategia == ESTRATEGIA_BLOQUES
            else "bloques_temporales_respaldo"
        )
        train_partes = []
        test_partes = []
        for exp in experimentos:
            tr, te = self._separar_bloques_temporales(
                exp.espaciamiento.assign(experimento=exp.nombre),
                proporcion=contexto.proporcion_entrenamiento,
                embargo_frames=contexto.ventana_suavizado,
            )
            train_partes.append(tr)
            test_partes.append(te)
        return (
            pd.concat(train_partes, ignore_index=True) if train_partes else pd.DataFrame(),
            pd.concat(test_partes, ignore_index=True) if test_partes else pd.DataFrame(),
            pd.DataFrame(),
            estrategia_ef,
            [],
            [],
        )

    def _separar_experimentos_fijo(
        self,
        experimentos: list[Experimento],
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, list[str], list[str]] | None:
        """Partición fija por código de experimento; None si no aplica a estos nombres.

        Aplica solo si hay al menos un experimento de ajuste y uno de test entre los
        cargados. Todo lo que no está ni en ajuste ni en test queda aparte: se evalúa con el
        modelo ya ajustado y no influye en el ajuste.
        """
        if not self.particion_experimentos:
            return None
        por_codigo = {_codigo_experimento(e.nombre): e for e in experimentos}
        ajuste = [por_codigo[c] for c in self.particion_experimentos.get("ajuste", ()) if c in por_codigo]
        test = [por_codigo[c] for c in self.particion_experimentos.get("test", ()) if c in por_codigo]
        if not ajuste or not test:
            return None
        usados = {e.nombre for e in ajuste + test}
        aparte = [e for e in experimentos if e.nombre not in usados]

        def unir(lista: list[Experimento]) -> pd.DataFrame:
            if not lista:
                return pd.DataFrame()
            return pd.concat([e.espaciamiento.assign(experimento=e.nombre) for e in lista], ignore_index=True)

        return (
            unir(ajuste),
            unir(test),
            unir(aparte),
            ESTRATEGIA_EXPERIMENTOS,
            [e.nombre for e in test],
            [e.nombre for e in aparte],
        )

    @staticmethod
    def _separar_bloques_temporales(
        df: pd.DataFrame,
        proporcion: float,
        embargo_frames: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Separa un experimento en bloque temporal inicial (train) y final (test) con embargo."""
        if df.empty:
            return df.copy(), df.copy()
        frames_unicos = np.sort(df["frame"].unique())
        if len(frames_unicos) < 2:
            return df.copy(), df.iloc[0:0].copy()

        corte_idx = max(1, min(len(frames_unicos) - 1, int(np.floor(len(frames_unicos) * proporcion))))
        frame_corte = int(frames_unicos[corte_idx - 1])
        train_df = df[df["frame"] <= frame_corte].copy()

        # aplicar embargo temporal para evitar dependencia inmediata en la frontera
        test_con_embargo = df[df["frame"] > frame_corte + embargo_frames].copy()
        if not test_con_embargo.empty:
            test_df = test_con_embargo
        else:
            test_df = df[df["frame"] > frame_corte].copy()
        return train_df, test_df

    def _ajustar_y_registrar(
        self,
        alcance: str,
        estrategia: str,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        filas_params: list[dict[str, Any]],
        filas_metricas: list[dict[str, Any]],
        filas_residuos: list[dict[str, Any]],
        aparte_df: pd.DataFrame | None = None,
    ) -> tuple[AjusteModelo, AjusteModelo]:
        def columnas(df: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
            if df is None or df.empty:
                return np.array([], dtype=float), np.array([], dtype=float)
            return df["s_mean"].to_numpy(dtype=float), df["v"].to_numpy(dtype=float)

        s_tr, v_tr = columnas(train_df)
        s_te, v_te = columnas(test_df)
        s_ap, v_ap = columnas(aparte_df)

        aj_lineal = self.ajustar_lineal(s_tr, v_tr)
        aj_weidmann = self.ajustar_weidmann(s_tr, v_tr)

        conjuntos = [("train", s_tr, v_tr), ("test", s_te, v_te)]
        # los experimentos aparte no entran al ajuste: solo se evalúan con el modelo ya ajustado
        if len(s_ap) > 0:
            conjuntos.append(("aparte", s_ap, v_ap))

        for ajuste in (aj_lineal, aj_weidmann):
            filas_params.extend(ajuste.filas_parametros(alcance, estrategia))
            for conjunto, s_ev, v_ev in conjuntos:
                v_pred = ajuste.predecir(s_ev)
                m = calcular_metricas(v_ev, v_pred)
                filas_metricas.append({
                    "alcance": alcance,
                    "estrategia_validacion": estrategia,
                    "modelo": ajuste.nombre,
                    "conjunto": conjunto,
                    **m,
                })
                filas_residuos.append(
                    self._resumir_residuos(alcance, estrategia, ajuste.nombre, conjunto, v_ev, v_pred)
                )

        return aj_lineal, aj_weidmann

    def ajustar_lineal(self, s: np.ndarray, v: np.ndarray) -> AjusteModelo:
        """Ajusta v(s) = a + b*s mediante scipy.optimize.curve_fit."""
        if len(s) < MIN_OBSERVACIONES_AJUSTE or float(np.ptp(s)) <= 1e-12:
            return AjusteModelo(
                nombre="lineal",
                nombres_parametros=("a", "b"),
                parametros=None,
                covarianza=None,
                bounds=None,
                convergio=False,
                nota="Observaciones o variabilidad en espaciamiento insuficientes para ajuste lineal.",
            )
        p0 = np.array([float(np.mean(v)), 0.0], dtype=float)
        try:
            popt, pcov = curve_fit(modelo_lineal, s, v, p0=p0, maxfev=self.maxfev)
            return AjusteModelo(
                nombre="lineal",
                nombres_parametros=("a", "b"),
                parametros=np.asarray(popt, dtype=float),
                covarianza=np.asarray(pcov, dtype=float),
                bounds=None,
                convergio=True,
            )
        except (RuntimeError, ValueError) as error:
            return AjusteModelo(
                nombre="lineal",
                nombres_parametros=("a", "b"),
                parametros=None,
                covarianza=None,
                bounds=None,
                convergio=False,
                nota=f"Error en curve_fit lineal: {error}",
            )

    def ajustar_weidmann(self, s: np.ndarray, v: np.ndarray) -> AjusteModelo:
        """Ajusta el modelo de Weidmann con p0 y bounds físicamente válidos."""
        if len(s) < MIN_OBSERVACIONES_AJUSTE or float(np.ptp(s)) <= 1e-12:
            return AjusteModelo(
                nombre="weidmann",
                nombres_parametros=("v0", "T", "ell"),
                parametros=None,
                covarianza=None,
                bounds=None,
                convergio=False,
                nota="Observaciones o variabilidad en espaciamiento insuficientes para Weidmann.",
            )

        # Restricciones físicamente válidas:
        #   v0  en [0.1, 4.0] m/s  (velocidad deseada peatonal positiva y realista)
        #   T   en [0.05, 10.0] s  (tiempo característico de separación positivo)
        #   ell en [0.05, ell_max] m (tamaño característico positivo acotado por datos)
        ell_max = float(np.clip(np.percentile(s, 50), 0.6, 2.5))
        lb = np.array([0.1, 0.05, 0.05], dtype=float)
        ub = np.array([4.0, 10.0, ell_max], dtype=float)

        v0_init = float(np.clip(np.percentile(v, 95), 0.5, 3.0))
        t_init = 1.0
        ell_init = float(np.clip(np.percentile(s, 5) * 0.8, lb[2] + 0.01, ub[2] - 0.01))
        p0 = np.array([v0_init, t_init, ell_init], dtype=float)

        try:
            popt, pcov = curve_fit(
                modelo_weidmann,
                s,
                v,
                p0=p0,
                bounds=(lb, ub),
                maxfev=self.maxfev,
            )
            return AjusteModelo(
                nombre="weidmann",
                nombres_parametros=("v0", "T", "ell"),
                parametros=np.asarray(popt, dtype=float),
                covarianza=np.asarray(pcov, dtype=float),
                bounds=(lb, ub),
                convergio=True,
            )
        except (RuntimeError, ValueError) as error:
            return AjusteModelo(
                nombre="weidmann",
                nombres_parametros=("v0", "T", "ell"),
                parametros=None,
                covarianza=None,
                bounds=(lb, ub),
                convergio=False,
                nota=f"Error en curve_fit Weidmann: {error}",
            )

    @staticmethod
    def _resumir_residuos(
        alcance: str,
        estrategia: str,
        modelo: str,
        conjunto: str,
        v_obs: np.ndarray,
        v_pred: np.ndarray,
    ) -> dict[str, Any]:
        validos = np.isfinite(v_obs) & np.isfinite(v_pred)
        e = v_obs[validos] - v_pred[validos]
        n = int(len(e))
        if n == 0:
            return {
                "alcance": alcance,
                "estrategia_validacion": estrategia,
                "modelo": modelo,
                "conjunto": conjunto,
                "n": 0,
                "media": float("nan"),
                "mediana": float("nan"),
                "desviacion_estandar": float("nan"),
                "p05": float("nan"),
                "p95": float("nan"),
                "min": float("nan"),
                "max": float("nan"),
                "max_abs": float("nan"),
            }
        p05, p95 = [float(x) for x in np.percentile(e, [5, 95])]
        return {
            "alcance": alcance,
            "estrategia_validacion": estrategia,
            "modelo": modelo,
            "conjunto": conjunto,
            "n": n,
            "media": float(np.mean(e)),
            "mediana": float(np.median(e)),
            "desviacion_estandar": float(np.std(e, ddof=1)) if n >= 2 else float("nan"),
            "p05": p05,
            "p95": p95,
            "min": float(np.min(e)),
            "max": float(np.max(e)),
            "max_abs": float(np.max(np.abs(e))),
        }

    @staticmethod
    def _construir_tabla_predicciones(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        aj_lin: AjusteModelo,
        aj_wei: AjusteModelo,
        aparte_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        partes = []
        for nombre_conj, df in (("train", train_df), ("test", test_df), ("aparte", aparte_df)):
            if df is None or df.empty:
                continue
            s = df["s_mean"].to_numpy(dtype=float)
            v = df["v"].to_numpy(dtype=float)
            pred_lin = aj_lin.predecir(s)
            pred_wei = aj_wei.predecir(s)
            partes.append(pd.DataFrame({
                "experimento": df["experimento"].to_numpy(),
                "conjunto": nombre_conj,
                "id_peaton": df["id_peaton"].to_numpy(),
                "frame": df["frame"].to_numpy(),
                "tiempo_s": df["tiempo_s"].to_numpy(dtype=float),
                "s_mean": s,
                "v_observada": v,
                "v_pred_lineal": pred_lin,
                "residuo_lineal": v - pred_lin,
                "v_pred_weidmann": pred_wei,
                "residuo_weidmann": v - pred_wei,
            }))
        if not partes:
            return pd.DataFrame(columns=COLUMNAS_PREDICCIONES)
        return pd.concat(partes, ignore_index=True)[COLUMNAS_PREDICCIONES]

    def _imprimir_resumen_global(self, estrategia: str, exps_test: list[str], exps_aparte: list[str]) -> None:
        detalle_exp = f" (test={exps_test})" if exps_test else ""
        if exps_aparte:
            detalle_exp += f" (aparte={exps_aparte})"
        print(f"  Modelado global [{estrategia}{detalle_exp}]:")
        for modelo in ("lineal", "weidmann"):
            filas = self.metricas[
                (self.metricas["alcance"] == "global")
                & (self.metricas["estrategia_validacion"] == estrategia)
                & (self.metricas["modelo"] == modelo)
            ].set_index("conjunto")
            if "train" not in filas.index or "test" not in filas.index:
                continue
            tr, te = filas.loc["train"], filas.loc["test"]
            linea = (
                f"    {modelo:8s} | train (n={int(tr['n'])}): RMSE={tr['rmse']:.4f}, R²={tr['r2']:.4f} | "
                f"test (n={int(te['n'])}): RMSE={te['rmse']:.4f}, R²={te['r2']:.4f}"
            )
            if "aparte" in filas.index:
                ap = filas.loc["aparte"]
                linea += f" | aparte (n={int(ap['n'])}): RMSE={ap['rmse']:.4f}, R²={ap['r2']:.4f}"
            print(linea)

    def _exportar_salidas(self, experimentos: list[Experimento], contexto: ContextoPipeline) -> None:
        if contexto.ruta_salida is None:
            return
        salida = Path(contexto.ruta_salida)
        salida.mkdir(parents=True, exist_ok=True)
        self.parametros.to_csv(salida / ARCHIVO_PARAMETROS, index=False, float_format="%.6f")
        self.metricas.to_csv(salida / ARCHIVO_METRICAS, index=False, float_format="%.6f")
        self.resumen_residuos.to_csv(salida / ARCHIVO_RESIDUOS_RESUMEN, index=False, float_format="%.6f")
        print(f"  {ARCHIVO_PARAMETROS}, {ARCHIVO_METRICAS}, {ARCHIVO_RESIDUOS_RESUMEN} guardados en {salida}")

        if self.exportar_predicciones:
            con_pred = [
                exp for exp in experimentos
                if exp.predicciones_modelado is not None and not exp.predicciones_modelado.empty
            ]
            if con_pred:
                carpeta = salida / CARPETA_MODELADO
                carpeta.mkdir(parents=True, exist_ok=True)
                # los CSV de predicciones son muy pesados: se escriben en procesos
                guardar_csvs([
                    (
                        exp.predicciones_modelado,
                        carpeta / f"predicciones_{exp.nombre}.csv",
                        {"index": False, "float_format": "%.6f"},
                    )
                    for exp in con_pred
                ])
                print(f"  {CARPETA_MODELADO}/: {len(con_pred)} archivos de predicciones/residuos exportados")