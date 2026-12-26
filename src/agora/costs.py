"""Modelo de costes de transacción.

Precio de ejecución de una orden de ``q`` acciones al precio de apertura ``P``::

    P * (1 + lado * (slippage + impact_coef * sigma * sqrt(q / ADV)))

``sigma`` y ``ADV`` son la volatilidad y el volumen medio diarios de las 20 barras
ANTERIORES a la orden, así que el coste no usa información futura.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Costs:
    slippage_bps: float = 5.0          # deslizamiento por lado
    commission_bps: float = 0.5        # comisión sobre el nominal
    commission_per_share: float = 0.0
    commission_min: float = 0.0        # mínimo por orden
    impact_coef: float = 0.5           # ley de la raíz cuadrada; 0 lo desactiva
    borrow_bps_year: float = 50.0      # préstamo de títulos para cortos

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} debe ser finito y >= 0 (recibido {value})")
        if self.slippage_bps >= 10_000:
            raise ValueError("slippage_bps debe ser menor que 10000")

    @classmethod
    def vibe_us(cls) -> "Costs":
        """Costes por defecto de Vibe-Trading en EE. UU.: solo 5 pb de deslizamiento."""
        return cls(5.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @classmethod
    def zero(cls) -> "Costs":
        return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def vector(self) -> np.ndarray:
        return np.array([
            self.slippage_bps / 1e4, self.commission_bps / 1e4, self.commission_per_share,
            self.commission_min, self.impact_coef, self.borrow_bps_year / 1e4,
        ])
