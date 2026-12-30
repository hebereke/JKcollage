import math


def _optimality_gap_percent(objective, objective_bound):
    if objective is None or objective_bound is None:
        return None
    objective = float(objective)
    objective_bound = float(objective_bound)
    if not math.isfinite(objective) or not math.isfinite(objective_bound):
        return None
    difference = abs(objective - objective_bound)
    if abs(objective) < 1e-12:
        return 0.0 if difference < 1e-9 else None
    return difference / abs(objective) * 100.0


