import os
import math
import time
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import glob
import random
import statistics
import tempfile
from fractions import Fraction
from pulp import *
from pulp import LpSolveStatus

class JK(PIL.Image.Image):
    def __init__(self, p):
        self.w = p.width
        self.h = p.height
        self.x = 0.0
        self.y = 0.0
        self.p = p
        self.orig_w = self.w
        self.orig_h = self.h
        self.orig_p = self.p
        self.type()
    def type(self, tol=0.1):
        if (2*self.w - self.h) < tol*self.h:
            self.type = 1
        elif (2*self.h - self.w) < tol*self.w:
            self.type = 2
        else:
            self.type = 3
    def area(self):
        return self.w * self.h
    def resize(self):
        self.p = self.p.resize((self.w, self.h), PIL.Image.LANCZOS)
        return True

def calculate_preferred_sizes(
    pics, W, area_tol=0.0, keep_aspect=False, reserved_area=0.0
):
    if type(W) is not int or W <= 0:
        raise ValueError('collage width must be a positive integer')
    if not pics:
        raise ValueError('at least one source image is required')
    expect_area = W ** 2 - reserved_area
    if expect_area < 0:
        raise ValueError('reserved area exceeds the target area; increase --width')
    num = 3 * [0]
    for p in pics:
        num[p.type-1] += 1
    desired_width = math.sqrt(expect_area / (2 * (num[0] + num[1] + 2 * num[2])))
    unit_width = math.floor(math.sqrt(1-area_tol) * desired_width)
    preferred_sizes = []
    for p in pics:
        if p.type == 1:
            ratio = unit_width / p.w
            if keep_aspect:
                preferred_sizes.append(
                    (unit_width, math.floor(ratio * p.h))
                )
            else:
                preferred_sizes.append((unit_width, 2 * unit_width))
        elif p.type == 2:
            ratio = unit_width / p.h
            if keep_aspect:
                preferred_sizes.append(
                    (math.floor(ratio * p.w), unit_width)
                )
            else:
                preferred_sizes.append((2 * unit_width, unit_width))
        elif p.type == 3:
            ratio = 2 * unit_width / max(p.w, p.h)
            if keep_aspect:
                preferred_sizes.append(
                    (
                        math.floor(ratio * p.w),
                        math.floor(ratio * p.h),
                    )
                )
            else:
                preferred_sizes.append((2 * unit_width, 2 * unit_width))
    if any(w < 1 or h < 1 for w, h in preferred_sizes):
        raise ValueError(
            'preferred image sizes round to zero; increase --width or lower --area_tol'
        )
    return preferred_sizes, unit_width


def norm(
    pics,
    W,
    area_tol=0.0,
    keep_aspect=False,
    reserved_area=0.0,
    resize=True,
):
    preferred_sizes, unit_width = calculate_preferred_sizes(
        pics, W, area_tol, keep_aspect, reserved_area
    )
    for p, (width, height) in zip(pics, preferred_sizes):
        p.w = width
        p.h = height
        if resize:
            p.resize()
    return unit_width

def shelf_pack(widths, heights, W):
    height_upper_bound = 0
    row_width = 0
    row_height = 0
    x, y = [], []
    for image_width, image_height in zip(widths, heights):
        if image_width > W:
            raise ValueError('image width exceeds the collage width')
        if row_width + image_width > W:
            height_upper_bound += row_height
            row_width = 0
            row_height = 0
        x.append(row_width)
        y.append(height_upper_bound)
        row_width += image_width
        row_height = max(row_height, image_height)
    height_upper_bound += row_height
    return x, y, height_upper_bound


def _grid_plan(columns, squares, portraits, landscapes):
    """Find the first feasible height and the tiles needed along its edges."""
    area = 4 * squares + 2 * (portraits + landscapes)
    across = columns // 2
    lower_bound = (area + columns - 1) // columns
    # Even a single stack uses at most two rows per tile.
    for rows in range(lower_bound, 2 * (squares + portraits + landscapes) + 1):
        down = rows // 2
        right = min(portraits, down) if columns % 2 else 0
        bottom = min(landscapes, across) if rows % 2 else 0
        vertical = portraits - right
        horizontal = landscapes - bottom
        # Each interior 2x2 block holds a square or two parallel dominoes.
        blocks = squares + (vertical + 1) // 2 + (horizontal + 1) // 2
        if blocks <= across * down:
            return rows, right, bottom, False

        # An odd-by-odd board can pair the two leftover dominoes with
        # one from each edge in a 3x3 corner, leaving its center empty.
        if (
            columns % 2 and rows % 2 and vertical % 2 and horizontal % 2
            and blocks == across * down + 1
        ):
            return rows, right - 1, bottom - 1, True
    raise ValueError('Grid tiles do not fit the collage width')


def _grid_pack_tiles(groups, columns, unit, left, top):
    squares, portraits, landscapes = groups
    rows, right, bottom, corner = _grid_plan(
        columns, len(squares), len(portraits), len(landscapes)
    )

    def place(picture, x, y):
        picture.x = left + x * unit
        picture.y = top + y * unit

    vertical = iter(portraits)
    horizontal = iter(landscapes)
    for j in range(right):
        place(next(vertical), columns - 1, 2 * j)
    for i in range(bottom):
        place(next(horizontal), 2 * i, rows - 1)
    if corner:
        x, y = columns - 3, rows - 3
        place(next(horizontal), x, y)
        place(next(vertical), x + 2, y)
        place(next(horizontal), x + 1, y + 2)
        place(next(vertical), x, y + 1)

    # Fill from the top left. The corner, when used, occupies the last block.
    across = columns // 2
    block = 0
    for picture in squares:
        place(picture, 2 * (block % across), 2 * (block // across))
        block += 1
    for pictures, dx, dy in ((vertical, 1, 0), (horizontal, 0, 1)):
        for picture in pictures:
            x, y = 2 * (block % across), 2 * (block // across)
            place(picture, x, y)
            other = next(pictures, None)
            if other is not None:
                place(other, x + dx, y + dy)
            block += 1
    return rows * unit


def Grid_method(pics, W, title_pic=None):
    """Place fixed-size jackets on a grid, with an optional centered header."""
    if type(W) is not int or W <= 0:
        raise ValueError('Grid requires a positive integer collage width')
    if not pics:
        raise ValueError('Grid requires at least one source image')
    output = list(pics)
    if title_pic is not None:
        output.append(title_pic)
    for picture in output:
        if any(type(d) is not int or d <= 0 for d in (picture.w, picture.h)):
            raise ValueError('Grid requires positive integer image dimensions')
        if picture.w > W:
            raise ValueError('image width exceeds the collage width')

    top = 0
    if title_pic is not None:
        title_pic.x = (W - title_pic.w) // 2
        title_pic.y = 0
        top = title_pic.h

    sizes = {(p.w, p.h) for p in pics}
    unit = min(min(w, h) for w, h in sizes)
    shapes = [(2 * unit, 2 * unit), (unit, 2 * unit), (2 * unit, unit)]
    if len(sizes) > 1 and sizes.issubset(shapes):
        columns = W // unit
        groups = [[p for p in pics if (p.w, p.h) == shape] for shape in shapes]
        height = _grid_pack_tiles(groups, columns, unit, (W % unit) // 2, top)
    else:
        # Identical jackets fit exactly. Arbitrary ratios keep their pixel
        # dimensions and are centered inside a common bounding cell.
        cell_w = max(w for w, h in sizes)
        cell_h = max(h for w, h in sizes)
        columns = W // cell_w
        left = (W - min(columns, len(pics)) * cell_w) // 2
        for i, picture in enumerate(pics):
            row, col = divmod(i, columns)
            picture.x = left + col * cell_w + (cell_w - picture.w) // 2
            picture.y = top + row * cell_h + (cell_h - picture.h) // 2
        height = ((len(pics) + columns - 1) // columns) * cell_h
    return output, top + height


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
    for i in range(N):
        x[i].setInitialValue(initial_x[i])
        y[i].setInitialValue(initial_y[i])
        for j in range(N):
            u[i][j].setInitialValue(0)
            v[i][j].setInitialValue(0)
            if i < j:
                if initial_x[i] + w[i] <= initial_x[j]:
                    u[i][j].setInitialValue(1)
                elif initial_x[j] + w[j] <= initial_x[i]:
                    u[j][i].setInitialValue(1)
                elif initial_y[i] + h[i] <= initial_y[j]:
                    v[i][j].setInitialValue(1)
                else:
                    v[j][i].setInitialValue(1)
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


def _split_free_rectangles(free_rectangles, used):
    used_x, used_y, used_w, used_h = used
    used_right = used_x + used_w
    used_bottom = used_y + used_h
    split_rectangles = []

    for free_x, free_y, free_w, free_h in free_rectangles:
        free_right = free_x + free_w
        free_bottom = free_y + free_h
        if (
            used_x >= free_right
            or used_right <= free_x
            or used_y >= free_bottom
            or used_bottom <= free_y
        ):
            split_rectangles.append((free_x, free_y, free_w, free_h))
            continue

        if used_x < free_right and used_right > free_x:
            if free_y < used_y < free_bottom:
                split_rectangles.append(
                    (free_x, free_y, free_w, used_y - free_y)
                )
            if used_bottom < free_bottom:
                split_rectangles.append(
                    (free_x, used_bottom, free_w, free_bottom - used_bottom)
                )
        if used_y < free_bottom and used_bottom > free_y:
            if free_x < used_x < free_right:
                split_rectangles.append(
                    (free_x, free_y, used_x - free_x, free_h)
                )
            if used_right < free_right:
                split_rectangles.append(
                    (used_right, free_y, free_right - used_right, free_h)
                )

    unique_rectangles = []
    seen = set()
    for rectangle in split_rectangles:
        if rectangle not in seen:
            seen.add(rectangle)
            unique_rectangles.append(rectangle)

    contained = set()
    for i, rectangle in enumerate(unique_rectangles):
        x, y, width, height = rectangle
        for j, other in enumerate(unique_rectangles):
            if i == j:
                continue
            other_x, other_y, other_width, other_height = other
            if (
                x >= other_x
                and y >= other_y
                and x + width <= other_x + other_width
                and y + height <= other_y + other_height
            ):
                contained.add(i)
                break
    return [
        rectangle
        for i, rectangle in enumerate(unique_rectangles)
        if i not in contained
    ]


def _maxrects_pack(widths, heights, W, order, height_bound):
    if not widths:
        return [], 0

    free_rectangles = [(0, 0, W, height_bound)]
    positions = [None] * len(widths)
    for i in order:
        image_width = widths[i]
        image_height = heights[i]
        candidates = []
        for free_x, free_y, free_width, free_height in free_rectangles:
            if image_width <= free_width and image_height <= free_height:
                leftover_width = free_width - image_width
                leftover_height = free_height - image_height
                score = (
                    min(leftover_width, leftover_height),
                    max(leftover_width, leftover_height),
                    free_y,
                    free_x,
                )
                candidates.append((score, (free_x, free_y)))
        if not candidates:
            return None

        _, position = min(candidates)
        positions[i] = position
        used = (position[0], position[1], image_width, image_height)
        free_rectangles = _split_free_rectangles(free_rectangles, used)

    packed_height = max(
        positions[i][1] + heights[i] for i in range(len(widths))
    )
    return positions, packed_height


def MaxRects_method(pics, W):
    if type(W) is not int or W <= 0:
        raise ValueError('MaxRects requires a positive integer collage width')
    widths = [picture.w for picture in pics]
    heights = [picture.h for picture in pics]
    shelf_x, shelf_y, shelf_height = shelf_pack(widths, heights, W)
    if not pics:
        return pics, 0
    indices = list(range(len(pics)))
    orderings = [
        indices,
        sorted(indices, key=lambda i: (-widths[i] * heights[i], i)),
        sorted(
            indices,
            key=lambda i: (-max(widths[i], heights[i]), -min(widths[i], heights[i]), i),
        ),
        sorted(indices, key=lambda i: (-heights[i], -widths[i], i)),
        sorted(indices, key=lambda i: (-widths[i], -heights[i], i)),
    ]

    def score(positions, height):
        return height, max(x + w for (x, _), w in zip(positions, widths))

    best_positions = list(zip(shelf_x, shelf_y))
    best_score = score(best_positions, shelf_height)
    unique_orders = list(dict.fromkeys(tuple(order) for order in orderings))
    for order in unique_orders:
        result = _maxrects_pack(widths, heights, W, order, shelf_height)
        if result is not None:
            candidate_score = score(*result)
            if candidate_score < best_score:
                best_positions, best_score = result[0], candidate_score

    # Try sorted shelves last so ties preserve the original MaxRects layout.
    narrow_first = sorted(indices, key=lambda i: (-heights[i], widths[i]))
    if tuple(narrow_first) not in unique_orders:
        unique_orders.append(tuple(narrow_first))
    for order in unique_orders[1:]:  # Input order was packed above.
        xs, ys, height = shelf_pack(
            [widths[i] for i in order], [heights[i] for i in order], W
        )
        if height > best_score[0]:
            continue
        positions = [None] * len(pics)
        for i, x, y in zip(order, xs, ys):
            positions[i] = (x, y)
        candidate_score = score(positions, height)
        if candidate_score < best_score:
            best_positions, best_score = positions, candidate_score

    for picture, (x, y) in zip(pics, best_positions):
        picture.x = x
        picture.y = y
    return pics, best_score[0]


def CP_SAT_method(pics, W, time_limit=0.0, return_info=False):
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError('time limit must be a finite, non-negative number of seconds')
    from ortools.sat.python import cp_model

    if not pics:
        return pics, 0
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


CP_SAT_FLEX_SCALE_PRECISION = 1000000000
CP_SAT_FLEX_OBJECTIVE_WEIGHTS = {
    'unused': Fraction(70, 100),
    'size': Fraction(10, 100),
    'variation': Fraction(20, 100),
}
CP_SAT_FLEX_MAX_INTEGER = (1 << 63) - 1


class _FlexRectangle:
    def __init__(self, width, height):
        self.x = 0
        self.y = 0
        self.w = width
        self.h = height


def _flex_round_fraction(value, multiplier):
    numerator = value * multiplier.numerator
    denominator = multiplier.denominator
    return (2 * numerator + denominator) // (2 * denominator)


def _flex_scale_value(area, preferred_area):
    scaled_area = area * CP_SAT_FLEX_SCALE_PRECISION ** 2
    floor_value = math.isqrt(scaled_area // preferred_area)
    if (
        4 * scaled_area
        >= preferred_area * (2 * floor_value + 1) ** 2
    ):
        floor_value += 1
    return floor_value


def _flex_size_candidates(
    picture, preferred_size, width, size_tol, keep_aspect=False
):
    if not math.isfinite(size_tol) or not 0.0 <= size_tol < 1.0:
        raise ValueError('--size_tol must be in the range [0, 1)')
    preferred_width, preferred_height = preferred_size
    if preferred_width <= 0 or preferred_height <= 0:
        raise ValueError('preferred image dimensions must be positive')

    tolerance = Fraction(str(size_tol))
    denominator = tolerance.denominator
    numerator = tolerance.numerator
    minimum_width = (
        (denominator - numerator) * preferred_width + denominator - 1
    ) // denominator
    maximum_width = (
        (denominator + numerator) * preferred_width
    ) // denominator
    minimum_height = (
        (denominator - numerator) * preferred_height + denominator - 1
    ) // denominator
    maximum_height = (
        (denominator + numerator) * preferred_height
    ) // denominator

    if keep_aspect:
        aspect_width = picture.orig_w
        aspect_height = picture.orig_h
    else:
        aspect_width = preferred_width
        aspect_height = preferred_height

    scales = (
        Fraction(1) - tolerance,
        Fraction(1) - tolerance / 2,
        Fraction(1),
        Fraction(1) + tolerance / 2,
        Fraction(1) + tolerance,
    )
    candidates = []
    seen = set()
    for scale in scales:
        candidate_width = max(
            1, _flex_round_fraction(preferred_width, scale)
        )
        candidate_height = max(
            1, _flex_round_fraction(preferred_height, scale)
        )
        if (
            candidate_width < minimum_width
            or candidate_width > maximum_width
            or candidate_height < minimum_height
            or candidate_height > maximum_height
            or candidate_width > width
        ):
            continue
        if (
            (candidate_width, candidate_height)
            != (preferred_width, preferred_height)
            and abs(
                candidate_width * aspect_height
                - candidate_height * aspect_width
            ) > aspect_width + aspect_height
        ):
            continue
        dimensions = (candidate_width, candidate_height)
        if dimensions in seen:
            continue
        seen.add(dimensions)
        area = candidate_width * candidate_height
        candidates.append(
            (
                candidate_width,
                candidate_height,
                area,
                _flex_scale_value(
                    area, preferred_width * preferred_height
                ),
            )
        )

    if (
        preferred_width <= width
        and (preferred_width, preferred_height) not in seen
    ):
        area = preferred_width * preferred_height
        candidates.append(
            (
                preferred_width,
                preferred_height,
                area,
                CP_SAT_FLEX_SCALE_PRECISION,
            )
        )
    if not candidates:
        raise ValueError(
            'no CP-SAT-Flex size candidate fits the collage width within '
            '--size_tol'
        )
    return candidates


def _flex_objective_coefficients(
    image_count, reference_area, size_tol, candidate_scales
):
    if image_count <= 0 or reference_area <= 0:
        raise ValueError('CP-SAT-Flex requires positive image and area totals')
    tolerance = Fraction(str(size_tol))
    if tolerance < 0 or tolerance >= 1:
        raise ValueError('--size_tol must be in the range [0, 1)')

    coefficients = {
        'unused': CP_SAT_FLEX_OBJECTIVE_WEIGHTS['unused'] / reference_area,
        'size': Fraction(0),
        'variation': Fraction(0),
    }
    scales_vary = tolerance > 0 and any(
        scale != CP_SAT_FLEX_SCALE_PRECISION
        for scale in candidate_scales
    )
    if scales_vary:
        scale_denominator = (
            image_count * CP_SAT_FLEX_SCALE_PRECISION * tolerance
        )
        coefficients['size'] = (
            CP_SAT_FLEX_OBJECTIVE_WEIGHTS['size'] / scale_denominator
        )
        coefficients['variation'] = (
            CP_SAT_FLEX_OBJECTIVE_WEIGHTS['variation']
            / (2 * scale_denominator)
        )

    denominator_scale = 1
    for coefficient in coefficients.values():
        if coefficient:
            denominator_scale = (
                denominator_scale * coefficient.denominator
                // math.gcd(
                    denominator_scale, coefficient.denominator
                )
            )
    integer_coefficients = {
        name: (
            coefficient.numerator
            * (denominator_scale // coefficient.denominator)
            if coefficient
            else 0
        )
        for name, coefficient in coefficients.items()
    }
    coefficient_gcd = 0
    for coefficient in integer_coefficients.values():
        coefficient_gcd = math.gcd(coefficient_gcd, coefficient)
    if coefficient_gcd <= 0:
        raise ValueError('CP-SAT-Flex objective coefficients are invalid')
    integer_coefficients = {
        name: coefficient // coefficient_gcd
        for name, coefficient in integer_coefficients.items()
    }
    for name, coefficient in coefficients.items():
        if coefficient and integer_coefficients[name] <= 0:
            raise OverflowError(
                'CP-SAT-Flex objective scaling produced a zero coefficient'
            )
    return {
        'integer': integer_coefficients,
        'scale_factor': denominator_scale // coefficient_gcd,
        'fraction': coefficients,
        'uses_size_terms': scales_vary,
    }


def _flex_objective_components(
    image_rectangles,
    preferred_sizes,
    width,
    height,
    title_rectangle=None,
):
    if len(image_rectangles) != len(preferred_sizes):
        raise ValueError('preferred sizes do not match the images')
    image_area = sum(
        rectangle[2] * rectangle[3]
        for rectangle in image_rectangles
    )
    title_area = (
        title_rectangle[2] * title_rectangle[3]
        if title_rectangle is not None
        else 0
    )
    unused_area = width * height - image_area - title_area
    if unused_area < 0:
        raise ValueError('occupied layout area exceeds the canvas area')

    scales = [
        _flex_scale_value(
            rectangle[2] * rectangle[3],
            preferred[0] * preferred[1],
        )
        for rectangle, preferred in zip(
            image_rectangles, preferred_sizes
        )
    ]
    scale_deviation = sum(
        abs(scale - CP_SAT_FLEX_SCALE_PRECISION) for scale in scales
    )
    median_scale = sorted(scales)[(len(scales) - 1) // 2]
    scale_variation = sum(
        abs(scale - median_scale) for scale in scales
    )
    return {
        'unused_area': unused_area,
        'scale_deviation': scale_deviation,
        'scale_variation': scale_variation,
        'scales': scales,
    }


def _flex_objective_score(components, objective_coefficients):
    coefficients = objective_coefficients['integer']
    return (
        coefficients['unused'] * components['unused_area']
        + coefficients['size'] * components['scale_deviation']
        + coefficients['variation'] * components['scale_variation']
    )


def _derive_flex_height_upper_bound(
    width,
    maximum_occupied_area,
    initial_objective,
    unused_coefficient,
    initial_height,
):
    if width <= 0 or unused_coefficient <= 0:
        raise ValueError('invalid inputs for CP-SAT-Flex height bound')
    maximum_unused_area = initial_objective // unused_coefficient
    height_upper_bound = (
        maximum_unused_area + maximum_occupied_area
    ) // width
    if height_upper_bound < initial_height:
        raise ValueError(
            'derived CP-SAT-Flex height bound excludes its initial layout'
        )
    return height_upper_bound


def _select_flex_solution_source(
    solver_status, solver_objective, heuristic_objective
):
    if solver_objective is None:
        return 'Heuristic fallback because no solver solution was found'
    if solver_status.upper() == 'OPTIMAL':
        return 'CP-SAT optimal solution'
    if solver_objective <= heuristic_objective:
        return 'CP-SAT feasible solution'
    return 'Heuristic solution retained because it scored better'


def CP_SAT_Flex_method(
    pics,
    W,
    area_tol=0.0,
    size_tol=0.10,
    keep_aspect=False,
    title_pic=None,
    time_limit=0.0,
    return_info=False,
    resample=True,
):
    if type(W) is not int or W <= 0:
        raise ValueError('CP-SAT-Flex requires a positive integer width')
    if not math.isfinite(area_tol) or not 0.0 <= area_tol < 1.0:
        raise ValueError('area tolerance must be in the range [0, 1)')
    if not math.isfinite(size_tol) or not 0.0 <= size_tol < 1.0:
        raise ValueError('--size_tol must be in the range [0, 1)')
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError('time limit must be finite and non-negative')
    if not pics:
        raise ValueError('CP-SAT-Flex requires at least one source image')

    title_area = 0
    title_dimensions = None
    if title_pic is not None:
        title_dimensions = (title_pic.orig_w, title_pic.orig_h)
        if min(title_dimensions) <= 0:
            raise ValueError('title dimensions must be positive')
        if title_dimensions[0] > W:
            raise ValueError('title box width exceeds the collage width')
        title_area = title_dimensions[0] * title_dimensions[1]

    preferred_sizes, _ = calculate_preferred_sizes(
        pics,
        W,
        area_tol=area_tol,
        keep_aspect=keep_aspect,
        reserved_area=title_area,
    )
    if any(picture.orig_w <= 0 or picture.orig_h <= 0 for picture in pics):
        raise ValueError('source image dimensions must be positive')

    candidates_by_image = [
        _flex_size_candidates(
            picture,
            preferred_size,
            W,
            size_tol,
            keep_aspect=keep_aspect,
        )
        for picture, preferred_size in zip(pics, preferred_sizes)
    ]
    all_scales = [
        candidate[3]
        for image_candidates in candidates_by_image
        for candidate in image_candidates
    ]
    reference_area = sum(
        image_width * image_height
        for image_width, image_height in preferred_sizes
    ) + title_area
    objective_coefficients = _flex_objective_coefficients(
        len(pics), reference_area, size_tol, all_scales
    )

    seed_sizes = []
    for preferred_size, image_candidates in zip(
        preferred_sizes, candidates_by_image
    ):
        preferred_candidate = next(
            (
                candidate for candidate in image_candidates
                if candidate[:2] == preferred_size
            ),
            None,
        )
        if preferred_candidate is None:
            preferred_candidate = min(
                image_candidates,
                key=lambda candidate: (
                    abs(
                        candidate[3]
                        - CP_SAT_FLEX_SCALE_PRECISION
                    ),
                    candidate[3],
                ),
            )
        seed_sizes.append(preferred_candidate)

    seed_rectangles = [
        _FlexRectangle(candidate[0], candidate[1])
        for candidate in seed_sizes
    ]
    seed_title = None
    if title_pic is not None:
        seed_title = _FlexRectangle(*title_dimensions)
        seed_rectangles.append(seed_title)
    seed_rectangles, seed_height = MaxRects_method(seed_rectangles, W)
    seed_image_rectangles = [
        (rectangle.x, rectangle.y, rectangle.w, rectangle.h)
        for rectangle in seed_rectangles[:len(pics)]
    ]
    seed_title_rectangle = (
        (
            seed_title.x,
            seed_title.y,
            seed_title.w,
            seed_title.h,
        )
        if seed_title is not None
        else None
    )
    seed_components = _flex_objective_components(
        seed_image_rectangles,
        preferred_sizes,
        W,
        seed_height,
        seed_title_rectangle,
    )
    seed_objective = _flex_objective_score(
        seed_components, objective_coefficients
    )
    maximum_occupied_area = sum(
        max(candidate[2] for candidate in image_candidates)
        for image_candidates in candidates_by_image
    ) + title_area
    coefficients = objective_coefficients['integer']
    height_upper_bound = _derive_flex_height_upper_bound(
        W,
        maximum_occupied_area,
        seed_objective,
        coefficients['unused'],
        seed_height,
    )
    if (
        height_upper_bound <= 0
        or W * height_upper_bound > CP_SAT_FLEX_MAX_INTEGER
        or maximum_occupied_area > CP_SAT_FLEX_MAX_INTEGER
    ):
        raise OverflowError(
            'CP-SAT-Flex geometry exceeds the safe integer range'
        )

    maximum_scale_deviation = sum(
        max(
            abs(
                candidate[3]
                - CP_SAT_FLEX_SCALE_PRECISION
            )
            for candidate in image_candidates
        )
        for image_candidates in candidates_by_image
    )
    minimum_scale = min(all_scales)
    maximum_scale = max(all_scales)
    maximum_scale_variation = (
        len(pics) * (maximum_scale - minimum_scale)
    )
    maximum_objective = (
        coefficients['unused'] * W * height_upper_bound
        + coefficients['size'] * maximum_scale_deviation
        + coefficients['variation'] * maximum_scale_variation
    )
    if maximum_objective > CP_SAT_FLEX_MAX_INTEGER:
        raise OverflowError(
            'CP-SAT-Flex objective exceeds the safe integer range'
        )

    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    x_vars = []
    y_vars = []
    width_vars = []
    image_height_vars = []
    area_vars = []
    scale_vars = []
    x_ends = []
    y_ends = []
    x_intervals = []
    y_intervals = []
    choices_by_image = []
    size_deviation_vars = []
    variation_vars = []

    for index, image_candidates in enumerate(candidates_by_image):
        choices = [
            model.NewBoolVar('size_{}_{}'.format(index, candidate_index))
            for candidate_index in range(len(image_candidates))
        ]
        model.AddExactlyOne(choices)
        choices_by_image.append(choices)

        width_var = model.NewIntVar(
            min(candidate[0] for candidate in image_candidates),
            max(candidate[0] for candidate in image_candidates),
            'width_{}'.format(index),
        )
        image_height_var = model.NewIntVar(
            min(candidate[1] for candidate in image_candidates),
            max(candidate[1] for candidate in image_candidates),
            'image_height_{}'.format(index),
        )
        area_var = model.NewIntVar(
            min(candidate[2] for candidate in image_candidates),
            max(candidate[2] for candidate in image_candidates),
            'area_{}'.format(index),
        )
        scale_var = model.NewIntVar(
            min(candidate[3] for candidate in image_candidates),
            max(candidate[3] for candidate in image_candidates),
            'scale_{}'.format(index),
        )
        model.Add(
            width_var
            == sum(
                candidate[0] * choice
                for candidate, choice in zip(image_candidates, choices)
            )
        )
        model.Add(
            image_height_var
            == sum(
                candidate[1] * choice
                for candidate, choice in zip(image_candidates, choices)
            )
        )
        model.Add(
            area_var
            == sum(
                candidate[2] * choice
                for candidate, choice in zip(image_candidates, choices)
            )
        )
        model.Add(
            scale_var
            == sum(
                candidate[3] * choice
                for candidate, choice in zip(image_candidates, choices)
            )
        )

        x = model.NewIntVar(0, W - 1, 'x_{}'.format(index))
        y = model.NewIntVar(
            0, height_upper_bound - 1, 'y_{}'.format(index)
        )
        x_end = model.NewIntVar(1, W, 'x_end_{}'.format(index))
        y_end = model.NewIntVar(
            1, height_upper_bound, 'y_end_{}'.format(index)
        )
        model.Add(x_end == x + width_var)
        model.Add(y_end == y + image_height_var)
        model.Add(x_end <= W)
        x_interval = model.NewIntervalVar(
            x, width_var, x_end, 'x_interval_{}'.format(index)
        )
        y_interval = model.NewIntervalVar(
            y, image_height_var, y_end, 'y_interval_{}'.format(index)
        )
        x_vars.append(x)
        y_vars.append(y)
        width_vars.append(width_var)
        image_height_vars.append(image_height_var)
        area_vars.append(area_var)
        scale_vars.append(scale_var)
        x_ends.append(x_end)
        y_ends.append(y_end)
        x_intervals.append(x_interval)
        y_intervals.append(y_interval)

        maximum_deviation = max(
            abs(
                candidate[3]
                - CP_SAT_FLEX_SCALE_PRECISION
            )
            for candidate in image_candidates
        )
        size_deviation = model.NewIntVar(
            0, maximum_deviation, 'size_deviation_{}'.format(index)
        )
        model.AddAbsEquality(
            size_deviation,
            scale_var - CP_SAT_FLEX_SCALE_PRECISION,
        )
        size_deviation_vars.append(size_deviation)

    title_x = None
    title_y = None
    if title_pic is not None:
        title_width, title_height = title_dimensions
        title_x = model.NewIntVar(
            0, W - title_width, 'title_x'
        )
        title_y = model.NewIntVar(
            0, height_upper_bound - title_height, 'title_y'
        )
        title_x_end = model.NewIntVar(
            title_width, W, 'title_x_end'
        )
        title_y_end = model.NewIntVar(
            title_height, height_upper_bound, 'title_y_end'
        )
        model.Add(title_x_end == title_x + title_width)
        model.Add(title_y_end == title_y + title_height)
        title_x_interval = model.NewIntervalVar(
            title_x, title_width, title_x_end, 'title_x_interval'
        )
        title_y_interval = model.NewIntervalVar(
            title_y, title_height, title_y_end, 'title_y_interval'
        )
        x_vars.append(title_x)
        y_vars.append(title_y)
        x_ends.append(title_x_end)
        y_ends.append(title_y_end)
        x_intervals.append(title_x_interval)
        y_intervals.append(title_y_interval)

    model.AddNoOverlap2D(x_intervals, y_intervals)
    canvas_height = model.NewIntVar(
        1, height_upper_bound, 'canvas_height'
    )
    model.AddMaxEquality(canvas_height, y_ends)
    unused_area = model.NewIntVar(
        0, W * height_upper_bound, 'unused_area'
    )
    model.Add(
        unused_area
        == W * canvas_height - sum(area_vars) - title_area
    )

    reference_scale = model.NewIntVar(
        minimum_scale, maximum_scale, 'reference_scale'
    )
    at_or_below_median = []
    at_or_above_median = []
    for index, scale_var in enumerate(scale_vars):
        scale_is_below = model.NewBoolVar(
            'scale_at_or_below_median_{}'.format(index)
        )
        scale_is_above = model.NewBoolVar(
            'scale_at_or_above_median_{}'.format(index)
        )
        model.Add(
            scale_var <= reference_scale
        ).OnlyEnforceIf(scale_is_below)
        model.Add(
            scale_var >= reference_scale + 1
        ).OnlyEnforceIf(scale_is_below.Not())
        model.Add(
            scale_var >= reference_scale
        ).OnlyEnforceIf(scale_is_above)
        model.Add(
            scale_var <= reference_scale - 1
        ).OnlyEnforceIf(scale_is_above.Not())
        at_or_below_median.append(scale_is_below)
        at_or_above_median.append(scale_is_above)
        variation = model.NewIntVar(
            0,
            maximum_scale - minimum_scale,
            'scale_variation_{}'.format(index),
        )
        model.AddAbsEquality(
            variation, scale_var - reference_scale
        )
        variation_vars.append(variation)
    median_count = (len(pics) + 1) // 2
    model.Add(sum(at_or_below_median) >= median_count)
    model.Add(sum(at_or_above_median) >= median_count)

    objective = (
        coefficients['unused'] * unused_area
        + coefficients['size'] * sum(size_deviation_vars)
        + coefficients['variation'] * sum(variation_vars)
    )
    model.Minimize(objective)

    seed_candidate_indices = [
        next(
            candidate_index
            for candidate_index, candidate in enumerate(image_candidates)
            if candidate[:2] == seed_size[:2]
        )
        for image_candidates, seed_size in zip(
            candidates_by_image, seed_sizes
        )
    ]
    seed_median_scale = sorted(seed_components['scales'])[
        (len(seed_components['scales']) - 1) // 2
    ]
    for index, candidate_index in enumerate(seed_candidate_indices):
        model.AddHint(choices_by_image[index][candidate_index], 1)
        for other_index, choice in enumerate(choices_by_image[index]):
            if other_index != candidate_index:
                model.AddHint(choice, 0)
        model.AddHint(x_vars[index], seed_image_rectangles[index][0])
        model.AddHint(y_vars[index], seed_image_rectangles[index][1])
        model.AddHint(
            width_vars[index], seed_image_rectangles[index][2]
        )
        model.AddHint(
            image_height_vars[index], seed_image_rectangles[index][3]
        )
        model.AddHint(
            x_ends[index],
            seed_image_rectangles[index][0]
            + seed_image_rectangles[index][2],
        )
        model.AddHint(
            y_ends[index],
            seed_image_rectangles[index][1]
            + seed_image_rectangles[index][3],
        )
        model.AddHint(
            area_vars[index],
            seed_image_rectangles[index][2]
            * seed_image_rectangles[index][3],
        )
        model.AddHint(scale_vars[index], seed_sizes[index][3])
        model.AddHint(
            size_deviation_vars[index],
            abs(
                seed_sizes[index][3]
                - CP_SAT_FLEX_SCALE_PRECISION
            ),
        )
        model.AddHint(
            variation_vars[index],
            abs(seed_sizes[index][3] - seed_median_scale),
        )
        model.AddHint(
            at_or_below_median[index],
            int(seed_sizes[index][3] <= seed_median_scale),
        )
        model.AddHint(
            at_or_above_median[index],
            int(seed_sizes[index][3] >= seed_median_scale),
        )
    model.AddHint(canvas_height, seed_height)
    model.AddHint(reference_scale, seed_median_scale)
    model.AddHint(unused_area, seed_components['unused_area'])
    if title_pic is not None:
        title_index = len(pics)
        model.AddHint(title_x, seed_title_rectangle[0])
        model.AddHint(title_y, seed_title_rectangle[1])
        model.AddHint(
            x_ends[title_index],
            seed_title_rectangle[0] + title_dimensions[0],
        )
        model.AddHint(
            y_ends[title_index],
            seed_title_rectangle[1] + title_dimensions[1],
        )

    validation_error = model.Validate()
    if validation_error:
        raise ValueError(
            'invalid CP-SAT-Flex model: {}'.format(validation_error)
        )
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

    solver_rectangles = None
    solver_title_rectangle = None
    solver_objective = None
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        solver_rectangles = [
            (
                solver.Value(x_vars[index]),
                solver.Value(y_vars[index]),
                solver.Value(width_vars[index]),
                solver.Value(image_height_vars[index]),
            )
            for index in range(len(pics))
        ]
        if title_pic is not None:
            solver_title_rectangle = (
                solver.Value(title_x),
                solver.Value(title_y),
                title_dimensions[0],
                title_dimensions[1],
            )
        solver_height = max(
            rectangle[1] + rectangle[3]
            for rectangle in solver_rectangles
            + (
                [solver_title_rectangle]
                if solver_title_rectangle is not None
                else []
            )
        )
        if solver_height != solver.Value(canvas_height):
            raise RuntimeError(
                'CP-SAT-Flex returned a non-tight canvas height'
            )
        solver_components = _flex_objective_components(
            solver_rectangles,
            preferred_sizes,
            W,
            solver_height,
            solver_title_rectangle,
        )
        solver_objective = _flex_objective_score(
            solver_components, objective_coefficients
        )
        if solver_objective != solver.Value(objective):
            raise RuntimeError(
                'CP-SAT-Flex objective does not match the selected layout'
            )
        if (
            status == cp_model.OPTIMAL
            and solver_objective > seed_objective
        ):
            raise RuntimeError(
                'CP-SAT-Flex optimal solution is worse than its feasible hint'
            )

    solution_source = _select_flex_solution_source(
        solver_status, solver_objective, seed_objective
    )
    if solution_source in (
        'CP-SAT optimal solution',
        'CP-SAT feasible solution',
    ):
        selected_rectangles = solver_rectangles
        selected_title_rectangle = solver_title_rectangle
    else:
        selected_rectangles = seed_image_rectangles
        selected_title_rectangle = seed_title_rectangle
    selected_height = max(
        rectangle[1] + rectangle[3]
        for rectangle in selected_rectangles
        + (
            [selected_title_rectangle]
            if selected_title_rectangle is not None
            else []
        )
    )
    selected_components = _flex_objective_components(
        selected_rectangles,
        preferred_sizes,
        W,
        selected_height,
        selected_title_rectangle,
    )
    selected_score = _flex_objective_score(
        selected_components, objective_coefficients
    )
    if selected_score > seed_objective:
        raise RuntimeError(
            'CP-SAT-Flex selected a layout worse than its heuristic'
        )

    for picture, rectangle in zip(pics, selected_rectangles):
        picture.x, picture.y, picture.w, picture.h = rectangle
        if resample:
            picture.p = picture.orig_p.resize(
                (picture.w, picture.h),
                PIL.Image.LANCZOS,
            )
    output_pics = list(pics)
    if title_pic is not None:
        (
            title_pic.x,
            title_pic.y,
            title_pic.w,
            title_pic.h,
        ) = selected_title_rectangle
        title_pic.p = title_pic.orig_p
        output_pics.append(title_pic)

    selected_by_solver = solution_source in (
        'CP-SAT optimal solution',
        'CP-SAT feasible solution',
    )
    has_solver_solution = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    objective_scale_factor = objective_coefficients['scale_factor']
    solver_objective_value = (
        solver.Value(objective) / objective_scale_factor
        if has_solver_solution
        else None
    )
    objective_bound = None
    if has_solver_solution:
        objective_bound = (
            solver_objective_value
            if status == cp_model.OPTIMAL
            else solver.BestObjectiveBound() / objective_scale_factor
        )
    solver_info = {
        'solver_status': solver_status,
        'time_limit_reached': time_limit_reached,
        'objective': solver_objective_value,
        'objective_bound': objective_bound,
        'optimality_gap_percent': _optimality_gap_percent(
            solver_objective_value, objective_bound
        ),
        'fallback_method': None if selected_by_solver else 'MaxRects',
        'solution_source': solution_source,
        'status_detail': status_detail,
        'height_upper_bound': height_upper_bound,
        'selected_objective': (
            selected_score / objective_scale_factor
        ),
    }
    validate_layout_geometry(output_pics, W, selected_height)
    if not has_solver_solution:
        print(
            'Warning: CP-SAT-Flex ended with status {}; '
            'using the MaxRects heuristic layout.'.format(status_detail)
        )
    elif not selected_by_solver:
        print(
            'Warning: CP-SAT-Flex incumbent scored worse than the '
            'MaxRects heuristic; retaining the heuristic layout.'
        )
    if return_info:
        return output_pics, selected_height, solver_info
    return output_pics, selected_height


class _BricNode:
    __slots__ = ('index', 'left', 'right', 'horizontal', 'ratio')

    def __init__(
        self, ratio, index=None, left=None, right=None, horizontal=None
    ):
        self.index = index
        self.left = left
        self.right = right
        self.horizontal = horizontal
        self.ratio = ratio


def _bric_leaf(index, ratio):
    return _BricNode(ratio, index=index)


def _bric_merge(left, right, horizontal):
    if horizontal:
        ratio = left.ratio + right.ratio
    else:
        ratio = 1.0 / (1.0 / left.ratio + 1.0 / right.ratio)
    return _BricNode(
        ratio,
        left=left,
        right=right,
        horizontal=horizontal,
    )


def _bric_tree_key(node):
    if node.index is not None:
        return (0, node.index)
    return (
        1,
        0 if node.horizontal else 1,
        _bric_tree_key(node.left),
        _bric_tree_key(node.right),
    )


def _bric_replace(node, path, replacement):
    if not path:
        return replacement
    if path[0] == 0:
        return _bric_merge(
            _bric_replace(node.left, path[1:], replacement),
            node.right,
            node.horizontal,
        )
    return _bric_merge(
        node.left,
        _bric_replace(node.right, path[1:], replacement),
        node.horizontal,
    )


def _bric_neighbors(root, path=(), node=None):
    if node is None:
        node = root
    if node.index is not None:
        return
    yield _bric_replace(
        root,
        path,
        _bric_merge(node.left, node.right, not node.horizontal),
    )
    yield _bric_replace(
        root,
        path,
        _bric_merge(node.right, node.left, node.horizontal),
    )

    if node.left.index is None:
        for horizontal in (False, True):
            inner = _bric_merge(
                node.left.right, node.right, horizontal
            )
            yield _bric_replace(
                root,
                path,
                _bric_merge(node.left.left, inner, node.horizontal),
            )
    if node.right.index is None:
        for horizontal in (False, True):
            inner = _bric_merge(
                node.left, node.right.left, horizontal
            )
            yield _bric_replace(
                root,
                path,
                _bric_merge(inner, node.right.right, node.horizontal),
            )

    yield from _bric_neighbors(root, path + (0,), node.left)
    yield from _bric_neighbors(root, path + (1,), node.right)


def _bric_build_tree(order, ratios, rng):
    if len(order) == 1:
        index = order[0]
        return _bric_leaf(index, ratios[index])
    middle = len(order) // 2
    left = _bric_build_tree(order[:middle], ratios, rng)
    right = _bric_build_tree(order[middle:], ratios, rng)
    return _bric_merge(left, right, bool(rng.getrandbits(1)))


def _bric_leaf_paths(node, path=()):
    if node.index is not None:
        yield path
        return
    yield from _bric_leaf_paths(node.left, path + (0,))
    yield from _bric_leaf_paths(node.right, path + (1,))


def _bric_node_at(root, path):
    node = root
    for direction in path:
        node = node.left if direction == 0 else node.right
    return node


def _bric_build_incremental_tree(order, ratios, rng):
    root = _bric_leaf(order[0], ratios[order[0]])
    for index in order[1:]:
        paths = list(_bric_leaf_paths(root))
        path = paths[rng.randrange(len(paths))]
        existing = _bric_node_at(root, path)
        new_leaf = _bric_leaf(index, ratios[index])
        if rng.getrandbits(1):
            left, right = existing, new_leaf
        else:
            left, right = new_leaf, existing
        root = _bric_replace(
            root,
            path,
            _bric_merge(left, right, bool(rng.getrandbits(1))),
        )
    return root


def _bric_join(nodes, horizontal):
    """Join a nonempty row or column without building a deep chain."""
    if len(nodes) == 1:
        return nodes[0]
    middle = len(nodes) // 2
    return _bric_merge(
        _bric_join(nodes[:middle], horizontal),
        _bric_join(nodes[middle:], horizontal),
        horizontal,
    )


def _bric_grid_trees(preferred, width):
    """Group similar heights into rows and similar widths into columns."""
    area = sum(w * h for w, h, _ in preferred)
    for horizontal, span in ((True, width), (False, area / width)):
        axis = 0 if horizontal else 1
        order = sorted(
            range(len(preferred)),
            key=lambda i: (-preferred[i][1 - axis], -preferred[i][axis]),
        )
        lengths = [preferred[i][axis] for i in order]
        total = sum(lengths)
        estimate = min(len(order), max(1, total / span))
        for count in range(math.floor(estimate), math.ceil(estimate) + 1):
            groups = []
            start = 0
            remaining = total
            for left in range(count, 0, -1):
                # Aim for equal spans, reserving one image per later group.
                target = remaining / left
                end = start + 1
                length = lengths[start]
                limit = len(order) - (left - 1)
                while end < limit:
                    next_length = length + lengths[end]
                    if left > 1 and abs(next_length - target) > abs(length - target):
                        break
                    length = next_length
                    end += 1
                leaves = [_bric_leaf(i, preferred[i][2]) for i in order[start:end]]
                groups.append(_bric_join(leaves, horizontal))
                remaining -= length
                start = end
            yield _bric_join(groups, not horizontal)


def _bric_orientation_trees(preferred, width, height):
    """Pack portraits in rows and landscapes in columns at a common scale."""
    portraits = [i for i, (w, h, _) in enumerate(preferred) if w <= h]
    landscapes = [i for i, (w, h, _) in enumerate(preferred) if w > h]
    if not portraits or not landscapes:
        return

    portrait_area = sum(preferred[i][0] * preferred[i][1] for i in portraits)
    landscape_area = sum(preferred[i][0] * preferred[i][1] for i in landscapes)
    area = portrait_area + landscape_area
    scale = math.sqrt(width * height / area)

    def block(indices, horizontal, span):
        axis = 0 if horizontal else 1
        length = sum(preferred[i][axis] for i in indices) * scale
        count = min(len(indices), max(1, round(length / span)))
        # Put the longest items in the shorter groups.
        order = sorted(indices, key=lambda i: -preferred[i][axis])
        groups = []
        size, remainder = divmod(len(order), count)
        start = 0
        for k in range(count):
            end = start + size + (k >= count - remainder)
            leaves = [_bric_leaf(i, preferred[i][2]) for i in order[start:end]]
            groups.append(_bric_join(leaves, horizontal))
            start = end
        return _bric_join(groups, not horizontal)

    for side_by_side in (True, False):
        row_width = width * portrait_area / area if side_by_side else width
        column_height = height if side_by_side else height * landscape_area / area
        yield _bric_merge(
            block(portraits, True, row_width),
            block(landscapes, False, column_height),
            side_by_side,
        )


def _bric_layout(root, width):
    height = int(math.floor(width / root.ratio + 0.5))
    if height < 1:
        return None

    rectangles = {}

    def place(node, x, y, rect_width, rect_height):
        if rect_width < 1 or rect_height < 1:
            return False
        if node.index is not None:
            rectangles[node.index] = (x, y, rect_width, rect_height)
            return True

        if node.horizontal:
            left_width = int(
                math.floor(
                    rect_width * node.left.ratio / node.ratio + 0.5
                )
            )
            if left_width < 1 or left_width >= rect_width:
                return False
            return (
                place(
                    node.left,
                    x,
                    y,
                    left_width,
                    rect_height,
                )
                and place(
                    node.right,
                    x + left_width,
                    y,
                    rect_width - left_width,
                    rect_height,
                )
            )

        top_height = int(
            math.floor(
                rect_height * node.ratio / node.left.ratio + 0.5
            )
        )
        if top_height < 1 or top_height >= rect_height:
            return False
        return (
            place(
                node.left,
                x,
                y,
                rect_width,
                top_height,
            )
            and place(
                node.right,
                x,
                y + top_height,
                rect_width,
                rect_height - top_height,
            )
        )

    if not place(root, 0, 0, width, height):
        return None
    return height, rectangles


def _bric_max_scale_error(log_scales):
    """Penalize the worst relative outlier, independent of the overall scale."""
    center = statistics.median(log_scales)
    return max(max(log_scales) - center, center - min(log_scales)) ** 2


def _bric_score(root, width, preferred, title_area, title_height, target_height):
    layout = _bric_layout(root, width)
    if layout is None:
        return None
    photo_height, rectangles = layout
    if len(rectangles) != len(preferred):
        return None

    preferred_areas = [
        preferred_width * preferred_height
        for preferred_width, preferred_height, _ in preferred
    ]
    total_preferred_area = sum(preferred_areas)
    actual_areas = [
        rectangles[index][2] * rectangles[index][3]
        for index in range(len(preferred))
    ]
    total_actual_area = sum(actual_areas)
    if total_preferred_area <= 0 or total_actual_area <= 0:
        return None

    relative_area_error = 0.0
    log_scales = []
    scale_extreme_error = 0.0
    aspect_rounding_error = 0.0
    for index, (preferred_width, preferred_height, _) in enumerate(preferred):
        rect_width, rect_height = rectangles[index][2:]
        scale_x = rect_width / preferred_width
        scale_y = rect_height / preferred_height
        log_scale_x = math.log(scale_x)
        log_scale_y = math.log(scale_y)
        log_scale = (log_scale_x + log_scale_y) / 2.0
        log_scales.append(log_scale)

        preferred_share = preferred_areas[index] / total_preferred_area
        actual_share = actual_areas[index] / total_actual_area
        relative_area_error += math.log(actual_share / preferred_share) ** 2
        scale_extreme_error += max(
            0.0,
            abs(log_scale) - math.log(2.0),
        ) ** 2
        aspect_rounding_error += (log_scale_x - log_scale_y) ** 2

    count = len(preferred)
    relative_area_error /= count
    scale_extreme_error /= count
    aspect_rounding_error /= count
    mean_log_scale = sum(log_scales) / count
    global_scale_error = (
        1.25 * max(0.0, -mean_log_scale)
        + max(0.0, mean_log_scale)
    ) ** 2

    canvas_height = title_height + photo_height
    # At fixed width, reciprocal aspect-ratio deviations cost the same.
    canvas_error = math.log(canvas_height / target_height) ** 2
    canvas_area = width * canvas_height
    unused_area = max(
        0.0,
        (canvas_area - title_area - total_actual_area) / canvas_area,
    )
    score = (
        0.40 * relative_area_error
        + 0.30 * global_scale_error
        + 0.30 * canvas_error
        + 0.20 * _bric_max_scale_error(log_scales)
        + 0.20 * scale_extreme_error
        + 0.05 * unused_area
        + 0.05 * aspect_rounding_error
    )
    return score, photo_height, rectangles


def _bric_rank(root, width, preferred, title_area, title_height, target_height):
    score_result = _bric_score(
        root, width, preferred, title_area, title_height, target_height
    )
    if score_result is None:
        return None, None
    score, height, rectangles = score_result
    return (score, height, _bric_tree_key(root)), rectangles


def _bric_improve(root, width, preferred, title_area, title_height, target_height):
    rank, rectangles = _bric_rank(
        root, width, preferred, title_area, title_height, target_height
    )
    if rank is None:
        return root, None, None

    for _ in range(2):
        best_root = root
        best_rank = rank
        best_rectangles = rectangles
        for candidate in _bric_neighbors(root):
            candidate_rank, candidate_rectangles = _bric_rank(
                candidate,
                width,
                preferred,
                title_area,
                title_height,
                target_height,
            )
            if candidate_rank is not None and candidate_rank < best_rank:
                best_root = candidate
                best_rank = candidate_rank
                best_rectangles = candidate_rectangles
        if best_root is root:
            break
        root = best_root
        rank = best_rank
        rectangles = best_rectangles
    return root, rank, rectangles


def _bric_initial_trees(orders, ratios, preferred, width, photo_height):
    yield from _bric_grid_trees(preferred, width)
    yield from _bric_orientation_trees(preferred, width, photo_height)
    for order_index, order in enumerate(orders):
        yield _bric_build_tree(order, ratios, random.Random(9127 + order_index))
        if order_index >= 4:
            yield _bric_build_incremental_tree(
                order, ratios, random.Random(19211 + order_index)
            )


def _bric_strips(node, horizontal):
    """Flatten parallel cuts so adjacent strips can be shuffled together."""
    if node.index is not None or node.horizontal != horizontal:
        yield node
    else:
        yield from _bric_strips(node.left, horizontal)
        yield from _bric_strips(node.right, horizontal)


def _bric_cross_cut(strips, horizontal, rng):
    # Split each strip at a nearby boundary, so the two halves can be
    # shuffled independently without significantly changing image scales.
    fraction = rng.uniform(0.3, 0.7)
    first, second, splits = [], [], []
    for strip in strips:
        cells = list(_bric_strips(strip, not horizontal))
        rng.shuffle(cells)
        cut = max(1, min(len(cells) - 1, round(len(cells) * fraction)))
        part = _bric_join(cells[:cut], not horizontal)
        splits.append(strip.ratio / part.ratio if horizontal else part.ratio / strip.ratio)
        first.append(part)
        second.append(_bric_join(cells[cut:], not horizontal))
    if max(splits) - min(splits) > 0.05:
        return None
    return _bric_join(first, horizontal), _bric_join(second, horizontal)


def _bric_rearrange(root, rng):
    if root.index is not None:
        return root

    horizontal = root.horizontal
    strips = list(_bric_strips(root, horizontal))
    rng.shuffle(strips)
    parts = None
    if all(strip.index is None for strip in strips):
        parts = _bric_cross_cut(strips, horizontal, rng)
    if parts is not None:
        left, right = parts
        horizontal = not horizontal
    else:
        cut = rng.randrange(1, len(strips))
        left = _bric_join(strips[:cut], horizontal)
        right = _bric_join(strips[cut:], horizontal)
    return _bric_merge(
        _bric_rearrange(left, rng), _bric_rearrange(right, rng), horizontal
    )


def _bric_alignment(rectangles, width, height):
    """Penalize internal edges that line up over much of the photo region."""
    vertical, horizontal = {}, {}
    for x, y, w, h in rectangles.values():
        if x:
            vertical[x] = vertical.get(x, 0) + h
        if y:
            horizontal[y] = horizontal.get(y, 0) + w
    return (
        sum((length / height) ** 2 for length in vertical.values())
        + sum((length / width) ** 2 for length in horizontal.values())
    )


def _bric_shuffle_layout(root, width, height, rectangles, seed):
    rng = random.Random(seed)
    best = height, rectangles
    best_alignment = _bric_alignment(rectangles, width, height)
    for _ in range(32):
        layout = _bric_layout(_bric_rearrange(root, rng), width)
        if layout is None:
            continue
        new_height, candidate = layout
        if abs(new_height - height) > height * 0.03:
            continue
        if any(
            abs(candidate[i][axis] - rect[axis]) > rect[axis] * 0.08
            for i, rect in rectangles.items() for axis in (2, 3)
        ):
            continue
        alignment = _bric_alignment(candidate, width, new_height)
        if alignment <= best_alignment:
            best_alignment = alignment
            best = layout
    return best


def BRIC_method(
    pics,
    W,
    area_tol=0.0,
    keep_aspect=False,
    title_pic=None,
    resample=True,
    *,
    shuffle=False,
    seed=None,
):
    if type(W) is not int or W <= 0:
        raise ValueError('BRIC requires a positive integer collage width')
    if not math.isfinite(area_tol) or not 0.0 <= area_tol < 1.0:
        raise ValueError('area tolerance must be in the range [0, 1)')
    if not pics:
        raise ValueError('BRIC requires at least one source image')

    for picture in pics:
        if picture.orig_w <= 0 or picture.orig_h <= 0:
            raise ValueError('source image dimensions must be positive')

    title_area = 0
    title_height = 0
    if title_pic is not None:
        title_width = title_pic.orig_w
        title_height = title_pic.orig_h
        if title_width <= 0 or title_height <= 0:
            raise ValueError('title dimensions must be positive')
        if title_width > W:
            raise ValueError('title box width exceeds the collage width')
        title_area = title_width * title_height

    preferred_pixels, unit_width = calculate_preferred_sizes(
        pics,
        W,
        area_tol=area_tol,
        keep_aspect=keep_aspect,
        reserved_area=title_area,
    )

    preferred = []
    for picture, (pixel_width, pixel_height) in zip(pics, preferred_pixels):
        original_width = picture.orig_w
        original_height = picture.orig_h
        if original_width <= 0 or original_height <= 0:
            raise ValueError('source image dimensions must be positive')
        if keep_aspect:
            if picture.type == 1:
                preferred_scale = unit_width / original_width
            elif picture.type == 2:
                preferred_scale = unit_width / original_height
            else:
                preferred_scale = (
                    2 * unit_width / max(original_width, original_height)
                )
            preferred_width = original_width * preferred_scale
            preferred_height = original_height * preferred_scale
            ratio = original_width / original_height
        else:
            preferred_width = pixel_width
            preferred_height = pixel_height
            ratio = preferred_width / preferred_height
        if preferred_width <= 0 or preferred_height <= 0 or ratio <= 0:
            raise ValueError(
                'BRIC preferred image dimensions must be positive'
            )
        preferred.append((preferred_width, preferred_height, ratio))

    ratios = [spec[2] for spec in preferred]
    orders = [
        list(range(len(pics))),
        sorted(
            range(len(pics)),
            key=lambda index: (
                -preferred[index][0] * preferred[index][1],
                index,
            ),
        ),
        sorted(
            range(len(pics)),
            key=lambda index: (ratios[index], index),
        ),
        sorted(
            range(len(pics)),
            key=lambda index: (-ratios[index], index),
        ),
    ]
    for offset in range(4):
        order = list(range(len(pics)))
        random.Random(73129 + offset).shuffle(order)
        orders.append(order)

    # Use the nominal area before pixel rounding, including the fixed title.
    target_height = ((W ** 2 - title_area) * (1 - area_tol) + title_area) / W
    best_rank = None
    best_rectangles = None
    photo_height = max(1, target_height - title_height)
    for root in _bric_initial_trees(orders, ratios, preferred, W, photo_height):
        improved_root, rank, rectangles = _bric_improve(
            root, W, preferred, title_area, title_height, target_height
        )
        if rank is not None and (best_rank is None or rank < best_rank):
            best_root = improved_root
            best_rank = rank
            best_rectangles = rectangles
            if rank[0] == 0:
                break  # All score terms are nonnegative.

    if best_rectangles is None:
        raise ValueError(
            'BRIC could not produce a positive-pixel layout at this width'
        )

    photo_height = best_rank[1]
    if shuffle:
        photo_height, best_rectangles = _bric_shuffle_layout(
            best_root, W, photo_height, best_rectangles, seed
        )

    for index, picture in enumerate(pics):
        x, y, image_width, image_height = best_rectangles[index]
        picture.x = int(x)
        picture.y = int(y + title_height)
        picture.w = int(image_width)
        picture.h = int(image_height)
        if resample:
            picture.p = picture.orig_p.resize(
                (picture.w, picture.h),
                PIL.Image.LANCZOS,
            )

    output_pics = list(pics)
    if title_pic is not None:
        title_pic.x = (W - title_pic.orig_w) // 2
        title_pic.y = 0
        title_pic.w = title_pic.orig_w
        title_pic.h = title_pic.orig_h
        title_pic.p = title_pic.orig_p
        output_pics.append(title_pic)
    return output_pics, photo_height + title_height


def _resize_layout_images(pics):
    for picture in pics:
        picture.p = picture.orig_p.resize(
            (picture.w, picture.h),
            PIL.Image.LANCZOS,
        )


## BL base solver
def bl_candidates(i, x, y, w, h):
    cand = [(0 ,0)]
    for j in range(i):
        for k in range(j):
            cand += [(x[j] + w[j], y[k] + h[k])]
            cand += [(x[k] + w[k], y[j] + h[j])]
    for j in range(i):
        cand += [(0, y[j] + h[j])]
        cand += [(x[j] + w[j], 0)]
    return cand

def is_feas (i, p, x, y, w, h, W):
    if (p[0] < 0) or (W < p[0] + w[i]):
        return False
    for j in range(i):
        if max(p[0], x[j]) < min(p[0] + w[i], x[j] + w[j]):
            if max(p[1], y[j]) < min(p[1] + h[i], y[j] + h[j]):
                return False
    return True

def BL_method(pics,W):
    w = [p.w for p in pics]
    h = [p.h for p in pics]
    x, y = [], []
    for i in range(len(w)):
        blfp = []
        cand = bl_candidates(i, x, y, w, h)
        for p in cand:
            if is_feas (i, p, x, y, w, h, W):
                blfp += [p]
        min_p = min(blfp, key = lambda v:(v[1], v[0]))
        x += [min_p [0]]
        y += [min_p [1]]
    H = 0
    for i in range(len(pics)):
        pics[i].x = x[i]
        pics[i].y = y[i]
        H = max(H, pics[i].y + pics[i].h)
    return pics, H

def validate_layout_geometry(pics, width, height):
    if not isinstance(width, int) or width <= 0:
        raise ValueError('canvas width must be a positive integer')
    if not isinstance(height, int) or height <= 0:
        raise ValueError('canvas height must be a positive integer')
    if len({id(picture) for picture in pics}) != len(pics):
        raise ValueError('layout contains a duplicated image')

    for picture in pics:
        values = (picture.x, picture.y, picture.w, picture.h)
        if any(not isinstance(value, int) for value in values):
            raise ValueError('layout coordinates and dimensions must be integers')
        if picture.w <= 0 or picture.h <= 0:
            raise ValueError('layout image dimensions must be positive')
        if picture.x < 0 or picture.y < 0:
            raise ValueError('layout image coordinates must be non-negative')
        if picture.x + picture.w > width or picture.y + picture.h > height:
            raise ValueError('layout image extends outside the canvas')

    for index, first in enumerate(pics):
        for second in pics[index + 1:]:
            if (
                first.x < second.x + second.w
                and second.x < first.x + first.w
                and first.y < second.y + second.h
                and second.y < first.y + first.h
            ):
                raise ValueError('layout contains overlapping images')


def calculate_layout_statistics(
    image_pics,
    layout_pics,
    preferred_sizes,
    width,
    height,
    method,
    elapsed_seconds,
    title_pic=None,
    solver_info=None,
):
    expected_pics = list(image_pics)
    if title_pic is not None:
        expected_pics.append(title_pic)
    if (
        len(layout_pics) != len(expected_pics)
        or {id(picture) for picture in layout_pics}
        != {id(picture) for picture in expected_pics}
    ):
        raise ValueError('layout does not contain each input image exactly once')
    validate_layout_geometry(layout_pics, width, height)
    if len(preferred_sizes) != len(image_pics):
        raise ValueError('preferred sizes do not match the CD jacket images')
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError('layout calculation time must be finite and non-negative')

    relative_scales = []
    image_area = 0
    for picture, (preferred_width, preferred_height) in zip(
        image_pics, preferred_sizes
    ):
        if preferred_width <= 0 or preferred_height <= 0:
            raise ValueError('preferred image dimensions must be positive')
        image_area += picture.w * picture.h
        preferred_area = preferred_width * preferred_height
        relative_scales.append(
            math.sqrt(picture.w * picture.h / preferred_area)
        )

    title_area = (
        title_pic.w * title_pic.h
        if title_pic is not None
        else 0
    )
    canvas_area = width * height
    occupied_area = image_area + title_area
    wasted_area = canvas_area - occupied_area
    if wasted_area < 0:
        raise ValueError('occupied layout area exceeds the canvas area')

    if relative_scales:
        mean_scale = sum(relative_scales) / len(relative_scales)
        variance = sum(
            (scale - mean_scale) ** 2 for scale in relative_scales
        ) / len(relative_scales)
        scale_variation = (
            math.sqrt(variance) / mean_scale * 100.0
            if mean_scale > 0
            else 0.0
        )
        minimum_scale = min(relative_scales)
        maximum_scale = max(relative_scales)
    else:
        scale_variation = 0.0
        minimum_scale = None
        maximum_scale = None

    return {
        'method': method,
        'image_count': len(image_pics),
        'canvas_width': width,
        'canvas_height': height,
        'canvas_area': canvas_area,
        'image_area': image_area,
        'title_area': title_area,
        'occupied_area': occupied_area,
        'packing_efficiency_percent': occupied_area / canvas_area * 100.0,
        'wasted_area': wasted_area,
        'waste_ratio_percent': wasted_area / canvas_area * 100.0,
        'scale_variation_percent': scale_variation,
        'minimum_relative_scale': minimum_scale,
        'maximum_relative_scale': maximum_scale,
        'elapsed_seconds': elapsed_seconds,
        'solver_info': dict(solver_info) if solver_info is not None else None,
    }


def format_layout_statistics(stats):
    lines = [
        'Layout statistics',
        'Packing method: {}'.format(stats['method']),
        'Number of CD jacket images: {}'.format(stats['image_count']),
        'Canvas: {} x {} px'.format(
            stats['canvas_width'],
            stats['canvas_height'],
        ),
        'Canvas area: {} px^2'.format(stats['canvas_area']),
        'CD jacket image area: {} px^2'.format(stats['image_area']),
        'Title area: {} px^2'.format(stats['title_area']),
        'Total occupied area: {} px^2'.format(stats['occupied_area']),
        'Packing efficiency: {:.2f}%'.format(
            stats['packing_efficiency_percent']
        ),
        'Wasted area: {} px^2'.format(stats['wasted_area']),
        'Waste ratio: {:.2f}%'.format(stats['waste_ratio_percent']),
        'Relative image scale variation: {:.2f}%'.format(
            stats['scale_variation_percent']
        ),
    ]
    minimum_scale = stats['minimum_relative_scale']
    maximum_scale = stats['maximum_relative_scale']
    lines.extend([
        'Minimum relative image scale: {}'.format(
            'N/A' if minimum_scale is None else '{:.4f}x'.format(minimum_scale)
        ),
        'Maximum relative image scale: {}'.format(
            'N/A' if maximum_scale is None else '{:.4f}x'.format(maximum_scale)
        ),
        'Layout calculation elapsed time: {:.6f} seconds'.format(
            stats['elapsed_seconds']
        ),
    ])

    solver_info = stats['solver_info']
    if solver_info is not None:
        if solver_info.get('solution_source') is not None:
            lines.append(
                'Selected solution source: {}'.format(
                    solver_info['solution_source']
                )
            )
        solver_status = solver_info['solver_status']
        if solver_info.get('time_limit_reached'):
            solver_status += ' (time limit reached)'
        lines.append('Solver status: {}'.format(solver_status))
        if solver_info.get('objective_bound') is not None:
            lines.append(
                'Objective bound: {}'.format(
                    solver_info['objective_bound']
                )
            )
        if solver_info.get('optimality_gap_percent') is not None:
            lines.append(
                'Optimality gap: {:.2f}%'.format(
                    solver_info['optimality_gap_percent']
                )
            )
        if solver_info.get('fallback_method') is not None:
            lines.append(
                'Actual fallback method: {}'.format(
                    solver_info['fallback_method']
                )
            )
    return '\n'.join(lines)


def draw_result(pics, H, W, output, *,\
    bg, display_result, frame_only, frame_width, font_size, font_name):
    im = PIL.Image.new('RGB', (W, H), bg)
    draw = PIL.ImageDraw.Draw(im)
    font = PIL.ImageFont.truetype(font_name, font_size)
    for i in range(len(pics)):
        p = pics[i]
        x1 = p.x
        y1 = p.y
        x2 = p.x + p.w
        y2 = p.y + p.h
        if frame_only:
            if p.type == 1:
                fc = 'blue'
            elif p.type == 2:
                fc = 'yellow'
            else:
                fc = 'red'
            title = '{}'.format(i)
            text_box_width = len(title) * font_size
            draw.rectangle((x1, y1, x2, y2), \
                fill = fc, outline = 'black', width=frame_width)
            draw.text((x1 + font_size/2.0, y1 + font_size/2.0), title, \
                fill = 'black', font = font, align = 'center')
        else:
            im.paste(p.p, (p.x, p.y))
    im.save(output)
    if display_result:
        im.show()


def frame_label_font_size(unit_width):
    return max(1, min(24, int(math.floor(0.6 * unit_width))))


def title(text, font, size):
    font = PIL.ImageFont.truetype(font, size)
    # text box width and height
    im0 = PIL.Image.new('RGB', (0, 0), 'white')
    draw0 = PIL.ImageDraw.Draw(im0)
    text_left, text_top, text_right, text_bottom = draw0.textbbox((0, 0), text, font = font)
    text_width = text_right - text_left
    text_height = text_bottom - text_top
    # title box
    box_width = int(math.floor(1.5 * text_width))
    box_height = int(math.floor(1.5 * text_height))
    im = PIL.Image.new('RGB', (box_width, box_height), 'white')
    draw = PIL.ImageDraw.Draw(im)
    draw.rectangle((0, 0, box_width, box_height), \
        fill = 'white', outline = 'black', width=2)
    text_position = (
        (box_width - text_width) / 2.0 - text_left,
        (box_height - text_height) / 2.0 - text_top,
    )
    draw.text(text_position,\
        text = text, fill = 'black', font = font)
    return im

def validate_title_width(title_image, width):
    if title_image.width > width:
        raise ValueError(
            'title box width ({} px) exceeds collage width ({} px); '
            'lower --title_size or increase --width'.format(title_image.width, width)
        )

def find_image_files(folders, recursive=False):
    image_files = []
    for folder in folders:
        pattern = os.path.join(folder, '**', '*.jpg') if recursive else os.path.join(folder, '*.jpg')
        image_files.extend(glob.glob(pattern, recursive=recursive))
    return image_files

def _layout_error(parser, pictures, error):
    # Validation can fail before Pillow reads and releases the JPEG files.
    for picture in pictures:
        picture.orig_p.close()
    parser.error(str(error))


def main():
    import runpy
    runpy.run_path(__file__, run_name='__main__')

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(prog = 'JKcollage',
        description='Create CD jacket collage image',
        formatter_class = argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--width', '-w', dest = 'width',\
        help = 'image width', type = int, default = 500, metavar = 'NUM')
    parser.add_argument('--area_tol',\
        help = 'area tolerance', type = float, default = 0.0, metavar = 'NUM')
    parser.add_argument('--image_num',\
        help = 'number of images to be used', type = int, default = None, metavar = 'NUM')
    parser.add_argument('--output',\
        help = 'output image path', default = 'JKcollage.jpg', metavar = 'FILE')
    parser.add_argument('--recursive', '-r',\
        help = 'search CD jacket recursively', action = 'store_true')
    parser.add_argument('--keep_aspect',\
        help = 'keep original image aspect ratio', action = 'store_true')
    parser.add_argument('--method',\
        help = 'specify packing method',
        choices = (
            'PuLP', 'BL', 'Grid', 'MaxRects', 'CP-SAT', 'CP-SAT-Flex', 'BRIC'
        ),
        default = 'BL')
    parser.add_argument('--bric_shuffle', action='store_true',
        help='try a fresh BRIC shuffle on each run unless --seed is given')
    parser.add_argument('--seed', type=int,
        help='reproduce a shuffled BRIC layout with the same ordered inputs')
    parser.add_argument('--time_limit',\
        help = 'maximum solver time in seconds; 0 means no limit',
        type = float, default = 0.0, metavar = 'SECONDS')
    parser.add_argument('--size_tol',\
        help = 'maximum per-dimension variation for CP-SAT-Flex',
        type = float, default = 0.10, metavar = 'TOL')
    parser.add_argument('--stats',\
        help = 'report layout statistics', action = 'store_true')
    parser.add_argument('--frame_only',\
        help = 'output frame only', action = 'store_true')
    parser.add_argument('--frame_width',\
        help = 'width of frame', type = int, default = 0)
    parser.add_argument('--display_result',\
        help = 'display result', action = 'store_true')
    parser.add_argument('--background_color',\
        help = 'background color', default = 'white')
    parser.add_argument('--title',\
        help = 'add title', action = 'store_true')
    parser.add_argument('--title_text',\
        help = 'title text', default = 'JKcollage')
    parser.add_argument('--title_size',\
        help = 'title font size', type = int, default = 12)
    parser.add_argument('--title_font',\
        help = 'title font', default = 'C:\\Windows\\Fonts\\scriptbl.ttf')
    parser.add_argument('folders',\
        help = 'number of images to be used', nargs = '+')
    args = parser.parse_args()
    if args.width <= 0:
        parser.error('--width must be a positive integer')
    if args.bric_shuffle and args.method != 'BRIC':
        parser.error('--bric_shuffle requires --method BRIC')
    if args.seed is not None and not args.bric_shuffle:
        parser.error('--seed requires --bric_shuffle')
    if not 0.0 <= args.area_tol < 1.0:
        parser.error('--area_tol must be in the range [0, 1)')
    if not math.isfinite(args.time_limit) or args.time_limit < 0:
        parser.error('--time_limit must be a finite, non-negative number of seconds')
    if (
        args.method == 'CP-SAT-Flex'
        and (
            not math.isfinite(args.size_tol)
            or not 0.0 <= args.size_tol < 1.0
        )
    ):
        parser.error('--size_tol must be in the range [0, 1)')
    pics = []
    for image_path in find_image_files(args.folders, args.recursive):
        pics.append(JK(PIL.Image.open(image_path)))
    if args.image_num is not None:
        if args.method in ('BRIC', 'Grid'):
            if args.image_num < 1:
                parser.error('--image_num must be positive for ' + args.method)
            if args.image_num > len(pics):
                parser.error(
                    '--image_num exceeds the number of discovered images'
                )
            pics = pics[:args.image_num]
        else:
            pics = [pics[i] for i in range(args.image_num)]
    if args.title:
        title_im = title(args.title_text, args.title_font, args.title_size)
        try:
            validate_title_width(title_im, args.width)
        except ValueError as error:
            _layout_error(parser, pics, error)
        title_area = title_im.width * title_im.height
    else:
        title_area = 0.0
    image_pics = list(pics)
    title_pic = None
    solver_info = None
    preferred_sizes = None
    if args.method == 'Grid':
        if not pics:
            parser.error('Grid requires at least one source image')
        title_pic = JK(title_im) if args.title else None
        started_at = time.perf_counter() if args.stats else None
        try:
            unit_width = norm(
                pics, args.width, area_tol=args.area_tol,
                keep_aspect=args.keep_aspect, reserved_area=title_area, resize=False,
            )
            pics, height = Grid_method(pics, args.width, title_pic=title_pic)
        except ValueError as error:
            _layout_error(parser, image_pics, error)
        if args.stats:
            elapsed_seconds = time.perf_counter() - started_at
            preferred_sizes = [(p.w, p.h) for p in image_pics]
        else:
            _resize_layout_images(image_pics)
    elif args.method == 'BRIC':
        title_pic = JK(title_im) if args.title else None
        try:
            if not pics:
                raise ValueError('BRIC requires at least one source image')
            if args.stats:
                preferred_sizes, unit_width = calculate_preferred_sizes(
                    pics,
                    args.width,
                    area_tol=args.area_tol,
                    keep_aspect=args.keep_aspect,
                    reserved_area=title_area,
                )
            else:
                _, unit_width = calculate_preferred_sizes(
                    pics,
                    args.width,
                    area_tol=args.area_tol,
                    keep_aspect=args.keep_aspect,
                    reserved_area=title_area,
                )
            started_at = time.perf_counter() if args.stats else None
            pics, height = BRIC_method(
                pics,
                args.width,
                area_tol=args.area_tol,
                keep_aspect=args.keep_aspect,
                title_pic=title_pic,
                resample=not args.stats,
                shuffle=args.bric_shuffle,
                seed=args.seed,
            )
            if args.stats:
                elapsed_seconds = time.perf_counter() - started_at
        except ValueError as error:
            _layout_error(parser, image_pics, error)
    elif args.method == 'CP-SAT-Flex':
        title_pic = JK(title_im) if args.title else None
        try:
            preferred_sizes, unit_width = calculate_preferred_sizes(
                pics,
                args.width,
                area_tol=args.area_tol,
                keep_aspect=args.keep_aspect,
                reserved_area=title_area,
            )
            started_at = time.perf_counter() if args.stats else None
            if args.stats:
                pics, height, solver_info = CP_SAT_Flex_method(
                    pics,
                    args.width,
                    area_tol=args.area_tol,
                    size_tol=args.size_tol,
                    keep_aspect=args.keep_aspect,
                    title_pic=title_pic,
                    time_limit=args.time_limit,
                    return_info=True,
                    resample=False,
                )
            else:
                pics, height = CP_SAT_Flex_method(
                    pics,
                    args.width,
                    area_tol=args.area_tol,
                    size_tol=args.size_tol,
                    keep_aspect=args.keep_aspect,
                    title_pic=title_pic,
                    time_limit=args.time_limit,
                )
            if args.stats:
                elapsed_seconds = time.perf_counter() - started_at
        except ValueError as error:
            _layout_error(parser, image_pics, error)
    else:
        started_at = time.perf_counter() if args.stats else None
        try:
            unit_width = norm(
                pics,
                args.width,
                area_tol=args.area_tol,
                keep_aspect=args.keep_aspect,
                reserved_area=title_area,
                resize=not args.stats,
            )
        except ValueError as error:
            _layout_error(parser, image_pics, error)
        if args.stats:
            preferred_sizes = [(p.w, p.h) for p in image_pics]
        if args.title:
            title_pic = JK(title_im)
            title_order = random.choice([i for i in range(len(pics))])
            orig_pics = pics
            pics = []
            for i in range(len(orig_pics)):
                if i == title_order:
                    pics.append(title_pic)
                pics.append(orig_pics[i])
        if args.method == 'PuLP':
            if args.stats:
                pics, height, solver_info = PuLP_method(
                    pics,
                    args.width,
                    time_limit=args.time_limit,
                    return_info=True,
                )
            else:
                pics, height = PuLP_method(
                    pics, args.width, time_limit=args.time_limit
                )
        elif args.method == 'CP-SAT':
            if args.stats:
                pics, height, solver_info = CP_SAT_method(
                    pics,
                    args.width,
                    time_limit=args.time_limit,
                    return_info=True,
                )
            else:
                pics, height = CP_SAT_method(
                    pics, args.width, time_limit=args.time_limit
                )
        elif args.method == 'MaxRects':
            pics, height = MaxRects_method(pics, args.width)
        elif args.method == 'BL':
            pics, height = BL_method(pics, args.width)
        if args.stats:
            elapsed_seconds = time.perf_counter() - started_at
    if args.stats:
        stats = calculate_layout_statistics(
            image_pics,
            pics,
            preferred_sizes,
            args.width,
            height,
            args.method,
            elapsed_seconds,
            title_pic=title_pic,
            solver_info=solver_info,
        )
        print(format_layout_statistics(stats))
        _resize_layout_images(image_pics)
    font_size = frame_label_font_size(unit_width)
    draw_result(pics, height, args.width, args.output,\
        display_result = args.display_result,\
        bg = args.background_color,\
        font_size = font_size,\
        font_name = args.title_font,\
        frame_width = args.frame_width,\
        frame_only = args.frame_only)