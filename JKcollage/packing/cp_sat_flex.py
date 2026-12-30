import math
from fractions import Fraction

import PIL.Image

from ..models import calculate_preferred_sizes
from ._solver_utils import _optimality_gap_percent
from ..geometry import validate_layout_geometry
from .maxrects import MaxRects_method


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


