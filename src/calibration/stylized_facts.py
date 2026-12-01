"""Statistical tests for the four stylised facts of asset returns.

1. Heavy tails: excess kurtosis above a threshold and normality rejected by
   Jarque-Bera. The Hill tail index is reported for reference (empirical equity
   returns typically give 2-5, the "inverse cubic law").
2. Volatility clustering: absolute returns are positively autocorrelated (mean
   ACF over the first lags above a threshold) and Ljung-Box rejects
   independence of |r|.
3. Near-zero linear autocorrelation: the raw-return ACF is small in absolute
   value at lag 1 and on average over the first lags. This is a practical
   (effect-size) criterion: with thousands of bars, tiny microstructure effects
   become statistically significant without being economically meaningful.
4. Volume-volatility link: Spearman rank correlation between bar volume and
   |r| is positive and significant.

Each test returns a ``FactResult`` with its metrics, the criterion, and
pass/fail. Thresholds live in ``FactThresholds`` (configurable from YAML).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats


@dataclass
class FactThresholds:
    max_lag: int = 10
    alpha: float = 0.01
    min_excess_kurtosis: float = 1.0
    hill_tail_fraction: float = 0.05
    max_abs_acf_lag1: float = 0.1
    max_mean_abs_acf: float = 0.1
    min_mean_abs_return_acf: float = 0.05
    min_volume_volatility_corr: float = 0.1


@dataclass
class FactResult:
    name: str
    passed: bool
    criterion: str
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ primitives
def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample autocorrelation at lags 1..max_lag (biased estimator, as in statsmodels)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n <= max_lag + 1:
        raise ValueError(f"need more than {max_lag + 1} observations, got {n}")
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom == 0.0:
        return np.zeros(max_lag)
    return np.array([np.dot(xc[:-k], xc[k:]) / denom for k in range(1, max_lag + 1)])


def ljung_box(x: np.ndarray, max_lag: int) -> tuple[float, float]:
    """Ljung-Box Q statistic and p-value for lags 1..max_lag."""
    n = len(x)
    rho = acf(x, max_lag)
    lags = np.arange(1, max_lag + 1)
    q = n * (n + 2) * float(np.sum(rho**2 / (n - lags)))
    return q, float(stats.chi2.sf(q, df=max_lag))


def hill_tail_index(x: np.ndarray, tail_fraction: float = 0.05) -> float:
    """Hill estimator of the tail index of |x| using the top ``tail_fraction`` observations."""
    a = np.sort(np.abs(np.asarray(x, dtype=float)))[::-1]
    a = a[a > 0]
    k = max(int(len(a) * tail_fraction), 2)
    if len(a) <= k:
        return float("nan")
    logs = np.log(a[:k]) - np.log(a[k])
    mean = float(np.mean(logs))
    return float("inf") if mean == 0 else 1.0 / mean


# ----------------------------------------------------------------------- facts
def check_heavy_tails(returns: np.ndarray, th: FactThresholds) -> FactResult:
    r = np.asarray(returns, dtype=float)
    kurt = float(stats.kurtosis(r, fisher=True))
    jb = stats.jarque_bera(r)
    hill = hill_tail_index(r, th.hill_tail_fraction)
    passed = kurt > th.min_excess_kurtosis and jb.pvalue < th.alpha
    return FactResult(
        name="heavy_tails",
        passed=bool(passed),
        criterion=f"excess kurtosis > {th.min_excess_kurtosis} and Jarque-Bera p < {th.alpha}",
        metrics={
            "excess_kurtosis": kurt,
            "skewness": float(stats.skew(r)),
            "jarque_bera_stat": float(jb.statistic),
            "jarque_bera_p": float(jb.pvalue),
            "hill_tail_index": hill,
            "n": float(len(r)),
        },
    )


def check_volatility_clustering(returns: np.ndarray, th: FactThresholds) -> FactResult:
    a = np.abs(np.asarray(returns, dtype=float))
    rho = acf(a, th.max_lag)
    q, p = ljung_box(a, th.max_lag)
    band = 1.96 / np.sqrt(len(a))
    mean_rho = float(rho.mean())
    passed = mean_rho > th.min_mean_abs_return_acf and p < th.alpha
    metrics = {
        "mean_acf_abs_returns": mean_rho,
        "acf_abs_lag1": float(rho[0]),
        "ljung_box_q_abs": q,
        "ljung_box_p_abs": p,
        "frac_lags_above_band": float(np.mean(rho > band)),
        "conf_band_95": float(band),
    }
    return FactResult(
        name="volatility_clustering",
        passed=bool(passed),
        criterion=(
            f"mean ACF(|r|, lags 1..{th.max_lag}) > {th.min_mean_abs_return_acf} "
            f"and Ljung-Box(|r|) p < {th.alpha}"
        ),
        metrics=metrics,
    )


def check_linear_autocorrelation(returns: np.ndarray, th: FactThresholds) -> FactResult:
    r = np.asarray(returns, dtype=float)
    rho = acf(r, th.max_lag)
    q, p = ljung_box(r, th.max_lag)
    band = 1.96 / np.sqrt(len(r))
    mean_abs = float(np.mean(np.abs(rho)))
    passed = abs(rho[0]) < th.max_abs_acf_lag1 and mean_abs < th.max_mean_abs_acf
    return FactResult(
        name="no_linear_autocorrelation",
        passed=bool(passed),
        criterion=(
            f"|ACF(r, 1)| < {th.max_abs_acf_lag1} and mean |ACF(r, 1..{th.max_lag})| "
            f"< {th.max_mean_abs_acf}"
        ),
        metrics={
            "acf_lag1": float(rho[0]),
            "mean_abs_acf": mean_abs,
            "max_abs_acf": float(np.max(np.abs(rho))),
            "ljung_box_q": q,
            "ljung_box_p": p,
            "frac_lags_outside_band": float(np.mean(np.abs(rho) > band)),
            "conf_band_95": float(band),
        },
    )


def check_volume_volatility(volume: np.ndarray, returns: np.ndarray, th: FactThresholds) -> FactResult:
    v = np.asarray(volume, dtype=float)
    a = np.abs(np.asarray(returns, dtype=float))
    if len(v) != len(a):
        raise ValueError("volume and returns must have equal length")
    sp = stats.spearmanr(v, a)
    pe = stats.pearsonr(v, a)
    passed = sp.statistic > th.min_volume_volatility_corr and sp.pvalue < th.alpha
    return FactResult(
        name="volume_volatility_correlation",
        passed=bool(passed),
        criterion=f"Spearman rho(volume, |r|) > {th.min_volume_volatility_corr} and p < {th.alpha}",
        metrics={
            "spearman_rho": float(sp.statistic),
            "spearman_p": float(sp.pvalue),
            "pearson_r": float(pe.statistic),
            "pearson_p": float(pe.pvalue),
        },
    )


def evaluate_stylized_facts(
    returns: np.ndarray, volume: np.ndarray, th: FactThresholds | None = None
) -> list[FactResult]:
    """Run all four tests on a bar series of log returns and volumes."""
    th = th or FactThresholds()
    return [
        check_heavy_tails(returns, th),
        check_volatility_clustering(returns, th),
        check_linear_autocorrelation(returns, th),
        check_volume_volatility(volume, returns, th),
    ]
