import math
import os
import tempfile

from pulp import COIN_CMD, LpBinary, LpMinimize, LpProblem, LpSolveStatus, value

from ._solver_utils import _optimality_gap_percent
from .shelf import shelf_pack


def _initialize_warm_start(
    x, y, u, v, widths, heights, initial_x, initial_y
):
    count = len(widths)
    for i in range(count):
        x[i].setInitialValue(initial_x[i])
        y[i].setInitialValue(initial_y[i])
        for j in range(count):
            u[i][j].setInitialValue(0)
            v[i][j].setInitialValue(0)

    for i in range(count):
        for j in range(i + 1, count):
            if initial_x[i] + widths[i] <= initial_x[j]:
                u[i][j].setInitialValue(1)
            elif initial_x[j] + widths[j] <= initial_x[i]:
                u[j][i].setInitialValue(1)
            elif initial_y[i] + heights[i] <= initial_y[j]:
                v[i][j].setInitialValue(1)
            else:
                v[j][i].setInitialValue(1)


def PuLP_method(pics, W, time_limit=0.0, return_info=False):
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError('time limit must be a finite, non-negative number of seconds')
    N = len(pics)
    print('Building PuLP model for {} pictures...'.format(N), flush=True)
    w = [p.w for p in pics]
    h = [p.h for p in pics]
    initial_x, initial_y, height_upper_bound = shelf_pack(w, h, W)

    m = LpProblem(sense = LpMinimize)
    x = [
        m.add_variable('x{:03d}'.format(i), lowBound = 0)
        for i in range(N)
    ]
    y = [
        m.add_variable('y{:03d}'.format(i), lowBound = 0)
        for i in range(N)
    ]
    u = [
        [
            m.add_variable('u{:03d}{:03d}'.format(i, j), cat = LpBinary)
            for j in range(N)
        ]
        for i in range(N)
    ]
    v = [
        [
            m.add_variable('v{:03d}{:03d}'.format(i, j), cat = LpBinary)
            for j in range(N)
        ]
        for i in range(N)
    ]
    print('PuLP variables created; adding packing constraints...', flush=True)
    H = m.add_variable('H', cat = 'Integer', upBound = height_upper_bound)
    H.setInitialValue(height_upper_bound)
    m += H
    progress_interval = max(1, N // 10)
    _initialize_warm_start(
        x, y, u, v, w, h, initial_x, initial_y
    )
    for i in range(N):
        for j in range(N):
            m += x[i] + w[i] <= x[j] + W * (1-u[i][j])
            m += y[i] + h[i] <= y[j] + height_upper_bound * (1-v[i][j])
            if i < j:
                m += u[i][j] + u[j][i] + v[i][j] + v[j][i] >= 1
        if (i + 1) % progress_interval == 0 or i + 1 == N:
            print('Added constraints for {}/{} pictures'.format(i + 1, N), flush=True)
    for i in range(N):
        m += x[i] <= W-w[i]
        m += y[i] <= H-h[i]
    print('Starting PuLP solver...', flush=True)
    with tempfile.TemporaryDirectory(prefix='JKcollage-pulp-') as solver_dir:
        m.name = os.path.join(solver_dir, 'model')
        solver_time_limit = time_limit if time_limit > 0 else None
        solve_stats = m.solve(
            solver=COIN_CMD(
                warmStart=True,
                keepFiles=True,
                timeLimit=solver_time_limit,
            )
        )
    if not solve_stats.has_solution:
        raise RuntimeError(
            'PuLP did not find a feasible packing (solver status: {}).'.format(
                solve_stats.status_str
            )
        )
    optimality_proven = solve_stats.status == LpSolveStatus.Optimal
    if (
        not optimality_proven
        and solve_stats.objective is not None
        and solve_stats.best_bound is not None
    ):
        optimality_proven = abs(solve_stats.objective - solve_stats.best_bound) < 1e-7
    if not optimality_proven:
        print(
            'Warning: PuLP stopped with status {}; using its best feasible solution.'.format(
                solve_stats.status_str
            )
        )
    for i in range(N):
        pics[i].x = int(round(value(x[i])))
        pics[i].y = int(round(value(y[i])))
    packed_height = int(round(value(H)))
    if not return_info:
        return pics, packed_height

    status_text = str(solve_stats.status_str or '')
    time_limit_reached = 'time' in status_text.lower()
    solver_info = {
        'solver_status': 'Optimal' if optimality_proven else 'Feasible',
        'time_limit_reached': time_limit_reached,
        'objective': solve_stats.objective,
        'objective_bound': solve_stats.best_bound,
        'optimality_gap_percent': _optimality_gap_percent(
            solve_stats.objective,
            solve_stats.best_bound,
        ),
        'fallback_method': None,
        'status_detail': status_text,
    }
    return pics, packed_height, solver_info


