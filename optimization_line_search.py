"""Backtracking rules for choosing an optimization step."""

from math import isfinite


def armijo_backtracking(evaluate, objective, slope, *, initial_scale=1.0,
                        contraction=0.5, sufficient_decrease=1e-4, max_trials=8):
    """Return the accepted scale, trial count, last objective and acceptance flag.

    evaluate(scale) computes the objective along the search direction.
    slope is the directional derivative at scale zero.
    """
    if not isfinite(initial_scale) or initial_scale <= 0:
        raise ValueError("initial_scale must be positive and finite.")
    if not 0 < contraction < 1 or not 0 < sufficient_decrease < 1:
        raise ValueError("Armijo constants must lie strictly between zero and one.")
    if not isinstance(max_trials, int) or max_trials < 1:
        raise ValueError("max_trials must be a positive integer.")

    objective = float(objective)
    if slope == 0:
        return 0.0, 0, objective, True
    scale = float(initial_scale)
    for trial in range(1, max_trials + 1):
        value = evaluate(scale)
        if value <= objective + sufficient_decrease * scale * slope:
            return scale, trial, value, True
        scale *= contraction
    return 0.0, max_trials, value, False
