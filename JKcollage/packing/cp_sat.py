import math

from ._solver_utils import _optimality_gap_percent
from .maxrects import MaxRects_method


def CP_SAT_method(pics, W, time_limit=0.0, return_info=False):
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError('time limit must be a finite, non-negative number of seconds')
    if not pics:
        if not return_info:
            return pics, 0
        return pics, 0, {
            'solver_status': 'Optimal',
            'time_limit_reached': False,
            'objective': 0.0,
            'objective_bound': 0.0,
            'optimality_gap_percent': 0.0,
            'fallback_method': None,
            'status_detail': 'EMPTY_INPUT',
        }
    from ortools.sat.python import cp_model

    pics, initial_height = MaxRects_method(pics, W)
    widths = [picture.w for picture in pics]
    heights = [picture.h for picture in pics]
    initial_x = [picture.x for picture in pics]
    initial_y = [picture.y for picture in pics]
    model = cp_model.CpModel()
    height = model.NewIntVar(0, initial_height, 'height')
    x_vars = []
    y_vars = []
    x_ends = []
    y_ends = []
    x_intervals = []
    y_intervals = []

    for i, (image_width, image_height) in enumerate(zip(widths, heights)):
        x = model.NewIntVar(0, W - image_width, 'x{}'.format(i))
        y = model.NewIntVar(0, initial_height - image_height, 'y{}'.format(i))
        x_end = model.NewIntVar(image_width, W, 'x_end{}'.format(i))
        y_end = model.NewIntVar(image_height, initial_height, 'y_end{}'.format(i))
        model.Add(x_end == x + image_width)
        model.Add(y_end == y + image_height)
        model.Add(y_end <= height)
        x_vars.append(x)
        y_vars.append(y)
        x_ends.append(x_end)
        y_ends.append(y_end)
        x_intervals.append(
            model.NewIntervalVar(x, image_width, x_end, 'x_interval{}'.format(i))
        )
        y_intervals.append(
            model.NewIntervalVar(y, image_height, y_end, 'y_interval{}'.format(i))
        )
        model.AddHint(x, initial_x[i])
        model.AddHint(y, initial_y[i])
        model.AddHint(x_end, initial_x[i] + image_width)
        model.AddHint(y_end, initial_y[i] + image_height)

    model.AddNoOverlap2D(x_intervals, y_intervals)
    model.Minimize(height)
    model.AddHint(height, initial_height)

    solver = cp_model.CpSolver()
    if time_limit > 0:
        solver.parameters.max_time_in_seconds = time_limit
    status = solver.Solve(model)
    status_detail = solver.StatusName(status)
    time_limit_reached = (
        time_limit > 0 and solver.WallTime() >= time_limit
    )
    if status == cp_model.OPTIMAL:
        solver_status = 'Optimal'
    elif status == cp_model.FEASIBLE:
        solver_status = 'Feasible'
    elif status == cp_model.INFEASIBLE:
        solver_status = 'Infeasible'
    else:
        solver_status = 'Unknown'

    def make_solver_info(fallback_method=None):
        has_incumbent = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
        objective = solver.ObjectiveValue() if has_incumbent else None
        objective_bound = (
            solver.BestObjectiveBound()
            if has_incumbent
            else None
        )
        return {
            'solver_status': solver_status,
            'time_limit_reached': time_limit_reached,
            'objective': objective,
            'objective_bound': objective_bound,
            'optimality_gap_percent': _optimality_gap_percent(
                objective,
                objective_bound,
            ),
            'fallback_method': fallback_method,
            'status_detail': status_detail,
        }

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if time_limit > 0:
            warning = (
                'Warning: CP-SAT ended with status {}; '
                'using the MaxRects layout.'
            ).format(status_detail)
            if time_limit_reached:
                warning = warning.replace(
                    '; using',
                    ' after reaching the time limit; using',
                )
            print(warning)
            if return_info:
                return pics, initial_height, make_solver_info('MaxRects')
            return pics, initial_height
        raise RuntimeError(
            'CP-SAT did not find a feasible packing (status: {}).'.format(
                status_detail
            )
        )
    if status != cp_model.OPTIMAL:
        print(
            'Warning: CP-SAT stopped before proving optimality; '
            'using its best feasible solution.'
        )
    for i, picture in enumerate(pics):
        picture.x = solver.Value(x_vars[i])
        picture.y = solver.Value(y_vars[i])
    packed_height = solver.Value(height)
    if return_info:
        return pics, packed_height, make_solver_info()
    return pics, packed_height


