# Agora

Simula, compara y valida estrategias de inversión. Paquete independiente que reproduce las reglas de ejecución de Vibe-Trading para acciones de EE. UU. con un núcleo compilado, y añade teoría de juegos y validación fuera de muestra.

## Instalar y probar

Requiere Python 3.11 o posterior.

```bash
pip install -e ".[dev]"
agora run                       # usa datos SIMULADOS si no indica --data
pytest
```

La primera ejecución compila el núcleo y tarda más; después queda en caché.

## Uso

```bash
agora run      --data precios/ --strategy sma_cross --param fast=10 --param slow=50 --optimizer risk_parity
agora compare  --data precios/ --strategies sma_cross,momentum,breakout
agora validate --data precios/ --strategy sma_cross --grid fast=10,20 --grid slow=60,120
agora execute  --shares 100000,50000,50000 --periods 10
```

Los tres primeros escriben `informe.html` y `resultado.json` en `resultados/` (cámbielo con `--out`); `run` y `validate` añaden CSV de capital, cierres y ejecuciones.

**Datos.** Una carpeta con un CSV por activo, o un CSV único con columna `symbol`. Columnas: `date, open, high, low, close, volume` (obligatorias `date`, `open` y `close`). Use precios ajustados por dividendos y divisiones: Agora no los corrige.

**Estrategia propia.** Copie `examples/mi_estrategia.py` y pase su ruta en `--strategy`. Cargar el archivo ejecuta su código.

## Carpetas

```
src/agora/
  kernel.py       núcleo compilado: simulación, medias móviles, optimización
  engine.py       objetivos, simulación individual y en paralelo
  costs.py        comisión, deslizamiento, impacto y préstamo de títulos
  data.py         lectura y control de datos; mercado simulado
  optimize.py     volatilidad inversa, paridad de riesgo, máx. Sharpe, mín. varianza, máx. diversificación
  strategies.py   estrategias incluidas y carga de las propias
  validation.py   detección de fugas, walk-forward, Sharpe deflactado, PBO, bootstrap
  report.py, cli.py, metrics.py
  games/
    regret.py     AdaHedge: reparto entre estrategias con arrepentimiento acotado
    minimax.py    cartera contra el peor escenario (programa lineal, CVaR)
    execution.py  ejecución en equilibrio de Nash entre varios operadores
    shapley.py    aportación de cada estrategia
tests/            64 pruebas
benchmarks/       comparación con Vibe-Trading
examples/         plantilla de estrategia
```

## Comparación con Vibe-Trading

Mismos precios sintéticos, señales y reglas, en la misma máquina de 2 núcleos (`benchmarks/results.json`):

| Barras × activos | Modo | Optimizador | Huecos | Vibe-Trading | Agora | Mejora | Diferencia |
|---|---|---|---|---|---|---|---|
| 1250 × 20 | hold | — | no | 2.90 s | 0.028 s | 102× | 4e-16 |
| 1250 × 20 | rebalance | — | no | 6.36 s | 0.034 s | 185× | 4e-16 |
| 1250 × 20 | hold | — | sí | 2.48 s | 0.036 s | 69× | 4e-16 |
| 1250 × 20 | rebalance | — | sí | 5.85 s | 0.043 s | 136× | 4e-16 |
| 2500 × 50 | hold | — | no | 12.05 s | 0.107 s | 112× | 9e-16 |
| 2500 × 50 | rebalance | — | no | 32.15 s | 0.142 s | 226× | 7e-16 |
| 750 × 20 | rebalance | risk_parity | no | 10.28 s | 0.027 s | 386× | 1e-03 |
| 750 × 20 | rebalance | max_sharpe | no | 9.51 s | 0.032 s | 295× | 1e-06 |

La última columna es la mayor diferencia relativa entre ambas curvas de capital. Sin optimizador coinciden salvo redondeo. Con paridad de riesgo difieren porque el solucionador original (SLSQP) falla en algunas fechas y recurre a una aproximación; el de Agora iguala las contribuciones de riesgo con un error máximo de 2,5e-8 en esa prueba.

Los tiempos del original incluyen sus informes y escritura en disco; los de Agora, lectura de tablas, señales, simulación y métricas, sin contar la compilación inicial. Para repetirla: `python benchmarks/vs_vibe.py RUTA/Vibe-Trading-main/agent`.

## Diferencias deliberadas

- Los cambios de peso **sí se ejecutan**. El modo por defecto del original solo abre, cierra o gira; aquí es `--hold`.
- `--band 0.1` ignora ajustes menores del 10 % del tamaño objetivo, para no pagar costes por ruido.
- Costes por defecto más realistas: 5 pb de deslizamiento, 0,5 pb de comisión, impacto de raíz cuadrada y 50 pb anuales por cortos. Son supuestos: ajústelos a su bróker. `Costs.vibe_us()` usa los del original.
- Se rechaza una estrategia si sus señales pasadas cambian al borrar el futuro.

## Qué garantiza cada juego, y qué no

- **AdaHedge**: la suma de rendimientos no queda por debajo de la mejor estrategia elegida a posteriori en más de la cota mostrada. La cota suele ser amplia, no incluye el coste de cambiar de estrategia y, si todas pierden, la mezcla también pierde.
- **Minimax**: óptimo frente a los escenarios observados, no frente a crisis que no están en los datos.
- **Nash**: supone que conoce el tamaño de los demás y los parámetros de impacto. Los valores por defecto son ilustrativos; calíbrelos.
- **Shapley**: describe el pasado, no predice.

## Límites

- Solo acciones con reglas de EE. UU. y barras diarias (anualiza con 252). Sin chat, web, brókers, descarga de datos ni órdenes reales.
- Un activo que deja de cotizar se valora a su último precio. Si quebró, incluya ese precio en los datos.
- Use un universo de activos sin sesgo de supervivencia; Agora no puede detectarlo.
- El Sharpe deflactado y el PBO solo cuentan las variantes que probó dentro de Agora.

Resultados simulados: no predicen rendimientos futuros ni son asesoría financiera.

## Referencias

De Rooij et al. (2014), AdaHedge · Rockafellar y Uryasev (2000), CVaR · Almgren y Chriss (2000), ejecución óptima · Shapley (1953) · Bailey y López de Prado (2014), Sharpe deflactado · Bailey et al. (2017), PBO · Politis y Romano (1994), bootstrap estacionario.

Licencia MIT.
