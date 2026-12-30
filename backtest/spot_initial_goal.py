"""Experimental initial SELL goals for isolated Treasury replays."""
from bisect import bisect_right
import math


def initial_goal(policy: str, market: dict, fallback: float) -> float:
    """Use only the closed daily observation available at the SELL signal."""
    if policy == "C":
        rv = market.get("rv")
        if rv is None or not math.isfinite(rv) or rv < 0:
            return fallback
        return min(10.0, max(3.0, 1.5 * rv))
    if policy == "D":
        rank = market.get("rv_rank")
        if rank is None or not 0 <= rank <= 100:
            return fallback
        return (3., 4., 5., 7., 10.)[bisect_right((20, 40, 60, 80), rank)]
    raise ValueError(f"Unknown initial goal policy: {policy}")
