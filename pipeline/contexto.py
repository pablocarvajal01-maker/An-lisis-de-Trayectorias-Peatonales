"""Configuración de una ejecución del pipeline."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any


FPS_EXPERIMENTOS = 16.0
VENTANA_SUAVIZADO_DEFECTO = 16
K_VECINOS_DEFECTO = 10
FORMATO_FIGURAS_DEFECTO = "png"
FORMATOS_FIGURAS_VALIDOS = ("png", "svg")
RESOLUCION_GRILLA_DEFECTO = 0.5
# ESTRATEGIA_VALIDACION_DEFECTO = "bloques_temporales"
ESTRATEGIA_VALIDACION_DEFECTO = "experimentos"
ESTRATEGIAS_VALIDACION_VALIDAS = ("bloques_temporales", "experimentos")
PROPORCION_ENTRENAMIENTO_DEFECTO = 0.8


@dataclass
class ContextoPipeline:
    """Contiene únicamente las opciones de ejecución del programa."""

    ruta_entrada: Path | None
    ruta_salida: Path | None
    fps: float = FPS_EXPERIMENTOS
    ventana_suavizado: int = VENTANA_SUAVIZADO_DEFECTO
    k_vecinos: int = K_VECINOS_DEFECTO
    formato_figuras: str = FORMATO_FIGURAS_DEFECTO
    resolucion_grilla: float = RESOLUCION_GRILLA_DEFECTO
    estrategia_validacion: str = ESTRATEGIA_VALIDACION_DEFECTO
    proporcion_entrenamiento: float = PROPORCION_ENTRENAMIENTO_DEFECTO

    def __post_init__(self) -> None:
        if isinstance(self.ruta_entrada, str):
            self.ruta_entrada = Path(self.ruta_entrada)
        if isinstance(self.ruta_salida, str):
            self.ruta_salida = Path(self.ruta_salida)

        if (
            isinstance(self.fps, bool)
            or not isinstance(self.fps, (int, float))
            or not math.isfinite(self.fps)
            or self.fps <= 0
        ):
            raise ValueError(f"fps debe ser un número finito positivo, llegó: {self.fps!r}")
        self.fps = float(self.fps)

        if (
            isinstance(self.ventana_suavizado, bool)
            or not isinstance(self.ventana_suavizado, int)
            or self.ventana_suavizado < 1
        ):
            raise ValueError(
                f"ventana_suavizado debe ser un entero >= 1, llegó: {self.ventana_suavizado!r}"
            )

        if (
            isinstance(self.k_vecinos, bool)
            or not isinstance(self.k_vecinos, int)
            or self.k_vecinos < 1
        ):
            raise ValueError(f"k_vecinos debe ser un entero >= 1, llegó: {self.k_vecinos!r}")

        if not isinstance(self.formato_figuras, str):
            raise ValueError(f"formato_figuras debe ser texto, llegó: {self.formato_figuras!r}")
        self.formato_figuras = self.formato_figuras.lower()
        if self.formato_figuras not in FORMATOS_FIGURAS_VALIDOS:
            raise ValueError(
                f"formato_figuras debe ser uno de {FORMATOS_FIGURAS_VALIDOS}, llegó: {self.formato_figuras!r}"
            )

        if (
            isinstance(self.resolucion_grilla, bool)
            or not isinstance(self.resolucion_grilla, (int, float))
            or not math.isfinite(self.resolucion_grilla)
            or self.resolucion_grilla <= 0
        ):
            raise ValueError(
                f"resolucion_grilla debe ser un número finito positivo, llegó: {self.resolucion_grilla!r}"
            )
        self.resolucion_grilla = float(self.resolucion_grilla)

        if self.estrategia_validacion not in ESTRATEGIAS_VALIDACION_VALIDAS:
            raise ValueError(
                f"estrategia_validacion debe ser una de {ESTRATEGIAS_VALIDACION_VALIDAS}, "
                f"llegó: {self.estrategia_validacion!r}"
            )

        if (
            isinstance(self.proporcion_entrenamiento, bool)
            or not isinstance(self.proporcion_entrenamiento, (int, float))
            or not math.isfinite(self.proporcion_entrenamiento)
            or not (0.0 < self.proporcion_entrenamiento < 1.0)
        ):
            raise ValueError(
                "proporcion_entrenamiento debe estar en el intervalo abierto (0, 1), "
                f"llegó: {self.proporcion_entrenamiento!r}"
            )
        self.proporcion_entrenamiento = float(self.proporcion_entrenamiento)

    def a_dict(self) -> dict[str, Any]:
        """Serializa la configuración de la ejecución para reproducibilidad."""
        return {
            "fecha_ejecucion_utc": datetime.now(timezone.utc).isoformat(),
            "ruta_entrada": str(self.ruta_entrada) if self.ruta_entrada is not None else None,
            "ruta_salida": str(self.ruta_salida) if self.ruta_salida is not None else None,
            "fps": self.fps,
            "ventana_suavizado": self.ventana_suavizado,
            "k_vecinos": self.k_vecinos,
            "formato_figuras": self.formato_figuras,
            "resolucion_grilla": self.resolucion_grilla,
            "estrategia_validacion": self.estrategia_validacion,
            "proporcion_entrenamiento": self.proporcion_entrenamiento,
        }

    def guardar_json(self, ruta: Path | None = None) -> Path:
        """Guarda la configuración de la ejecución en un archivo JSON."""
        if ruta is None:
            if self.ruta_salida is None:
                raise ValueError("No se puede guardar la configuración sin ruta_salida definida.")
            ruta = self.ruta_salida / "configuracion.json"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta, "w", encoding="utf-8") as archivo:
            json.dump(self.a_dict(), archivo, indent=2, ensure_ascii=False)
            archivo.write("\n")
        return ruta
