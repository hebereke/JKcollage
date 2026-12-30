import math
import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from JKcollage import (
    CP_SAT_FLEX_SCALE_PRECISION,
    CP_SAT_Flex_method,
    CP_SAT_method,
    JK,
    PuLP_method,
    calculate_layout_statistics,
    calculate_preferred_sizes,
    format_layout_statistics,
    validate_layout_geometry,
)
from JKcollage.packing import cp_sat, cp_sat_flex, pulp_solver


class TestPuLPMethod(unittest.TestCase):
    def test_shelf_layout_has_a_complete_feasible_warm_start(self):
        cases = [
            ('reverse horizontal reproduction', [(6, 4), (4, 4), (5, 4)], 10),
            ('forward horizontal', [(4, 4), (6, 4)], 10),
            ('vertical', [(10, 4), (10, 5)], 10),
            ('multiple shelf rows', [(6, 3), (4, 3), (5, 3), (5, 3)], 10),
            ('mixed dimensions', [(6, 4), (4, 5), (5, 4), (5, 3), (2, 6)], 10),
            ('single rectangle', [(6, 4)], 10),
        ]
        for name, sizes, width in cases:
            with self.subTest(case=name):
                pictures = [
                    SimpleNamespace(w=w, h=h, x=0, y=0)
                    for w, h in sizes
                ]
                captured = {}

                def capture_solve(problem, solver):
                    variables = {
                        variable.name: variable
                        for variable in problem.variables()
                    }
                    initial_values = {
                        name: variable.varValue
                        for name, variable in variables.items()
                    }
                    count = len(sizes)
                    positions = [
                        (
                            initial_values['x{:03d}'.format(i)],
                            initial_values['y{:03d}'.format(i)],
                        )
                        for i in range(count)
                    ]
                    height = initial_values['H']
                    if name == 'reverse horizontal reproduction':
                        self.assertEqual(
                            positions,
                            [(0, 0), (6, 0), (0, 4)],
                        )
                    for i, (x, y) in enumerate(positions):
                        image_width, image_height = sizes[i]
                        self.assertGreaterEqual(x, 0)
                        self.assertGreaterEqual(y, 0)
                        self.assertLessEqual(x + image_width, width)
                        self.assertLessEqual(y + image_height, height)
                    self.assertEqual(
                        height,
                        max(y + image_height for (_, y), (_, image_height)
                            in zip(positions, sizes)),
                    )
                    for i in range(count):
                        for j in range(i + 1, count):
                            u_ij = initial_values['u{:03d}{:03d}'.format(i, j)]
                            u_ji = initial_values['u{:03d}{:03d}'.format(j, i)]
                            v_ij = initial_values['v{:03d}{:03d}'.format(i, j)]
                            v_ji = initial_values['v{:03d}{:03d}'.format(j, i)]
                            self.assertGreaterEqual(u_ij + u_ji + v_ij + v_ji, 1)
                            x_i, y_i = positions[i]
                            x_j, y_j = positions[j]
                            if u_ij:
                                self.assertLessEqual(x_i + sizes[i][0], x_j)
                            if u_ji:
                                self.assertLessEqual(x_j + sizes[j][0], x_i)
                            if v_ij:
                                self.assertLessEqual(y_i + sizes[i][1], y_j)
                            if v_ji:
                                self.assertLessEqual(y_j + sizes[j][1], y_i)
                    captured.update(initial_values)
                    return SimpleNamespace(
                        has_solution=True,
                        status=pulp_solver.LpSolveStatus.Optimal,
                        objective=height,
                        best_bound=height,
                        status_str='Optimal',
                    )

                with mock.patch.object(
                    pulp_solver.LpProblem,
                    'solve',
                    new=capture_solve,
                ):
                    with mock.patch.object(pulp_solver, 'COIN_CMD'):
                        PuLP_method(pictures, width)

                if name == 'reverse horizontal reproduction':
                    self.assertEqual(captured['u002001'], 1)
                    self.assertEqual(captured['u001002'], 0)
                elif name == 'forward horizontal':
                    self.assertEqual(captured['u000001'], 1)
                elif name == 'vertical':
                    self.assertEqual(captured['v000001'], 1)
                elif name == 'single rectangle':
                    self.assertEqual(captured['u000000'], 0)
                    self.assertEqual(captured['v000000'], 0)

    def test_vertical_packing_can_exceed_container_width(self):
        class Picture:
            def __init__(self):
                self.w = 6
                self.h = 6
                self.x = 0
                self.y = 0

        with mock.patch.object(
            pulp_solver, 'COIN_CMD', wraps=pulp_solver.COIN_CMD
        ) as solver_factory:
            pictures, height = PuLP_method([Picture(), Picture()], 10)

        self.assertEqual(height, 12)
        self.assertEqual({(picture.x, picture.y) for picture in pictures}, {(0, 0), (0, 6)})
        self.assertTrue(
            all(
                isinstance(picture.x, int) and isinstance(picture.y, int)
                for picture in pictures
            )
        )
        solver_factory.assert_called_once_with(
            warmStart=True,
            keepFiles=True,
            timeLimit=None,
        )

    def test_passes_positive_time_limit_to_cbc(self):
        class Picture:
            w = 6
            h = 6
            x = 0
            y = 0

        with mock.patch.object(
            pulp_solver, 'COIN_CMD', wraps=pulp_solver.COIN_CMD
        ) as solver_factory:
            PuLP_method([Picture()], 10, time_limit=2.5)

        solver_factory.assert_called_once_with(
            warmStart=True,
            keepFiles=True,
            timeLimit=2.5,
        )

    def test_rejects_negative_time_limit(self):
        with self.assertRaisesRegex(ValueError, 'finite, non-negative'):
            PuLP_method([], 10, time_limit=-1)

    def test_rejects_an_image_wider_than_the_container(self):
        class Picture:
            w = 11
            h = 6

        with self.assertRaisesRegex(ValueError, 'image width exceeds'):
            PuLP_method([Picture()], 10)


class TestCpSatMethod(unittest.TestCase):
    def test_empty_input_return_shapes_and_solver_info(self):
        with mock.patch.object(
            cp_sat, 'MaxRects_method'
        ) as maxrects:
            with mock.patch(
                'ortools.sat.python.cp_model.CpSolver'
            ) as solver:
                self.assertEqual(CP_SAT_method([], 10), ([], 0))
                pictures, height, info = CP_SAT_method(
                    [], 10, return_info=True
                )

        self.assertEqual(pictures, [])
        self.assertEqual(height, 0)
        self.assertEqual(
            set(info),
            {
                'solver_status',
                'time_limit_reached',
                'objective',
                'objective_bound',
                'optimality_gap_percent',
                'fallback_method',
                'status_detail',
            },
        )
        self.assertEqual(info['solver_status'], 'Optimal')
        self.assertFalse(info['time_limit_reached'])
        self.assertEqual(info['objective'], 0.0)
        self.assertEqual(info['objective_bound'], 0.0)
        self.assertEqual(info['optimality_gap_percent'], 0.0)
        self.assertIsNone(info['fallback_method'])
        self.assertEqual(info['status_detail'], 'EMPTY_INPUT')
        maxrects.assert_not_called()
        solver.assert_not_called()

    def test_empty_input_still_rejects_invalid_time_limits(self):
        for time_limit in (-1, math.inf, math.nan):
            with self.subTest(time_limit=time_limit):
                with self.assertRaisesRegex(ValueError, 'finite, non-negative'):
                    CP_SAT_method(
                        [], 10, time_limit=time_limit, return_info=True
                    )

    def test_solves_a_layout_whose_height_exceeds_its_width(self):
        class Picture:
            def __init__(self):
                self.w = 6
                self.h = 6
                self.x = 0
                self.y = 0

        pictures, height = CP_SAT_method(
            [Picture(), Picture()],
            10,
            time_limit=5,
        )

        self.assertEqual(height, 12)
        self.assertEqual({(p.x, p.y) for p in pictures}, {(0, 0), (0, 6)})


class TestCpSatFlexMethod(unittest.TestCase):
    def make_picture(self, size):
        return JK(Image.new('RGB', size))

    def objective(self, rectangles, preferred, width, height, size_tol,
                  title_rectangle=None, candidate_scales=None):
        title_area = (
            title_rectangle[2] * title_rectangle[3]
            if title_rectangle is not None
            else 0
        )
        scales = candidate_scales or [
            cp_sat_flex._flex_scale_value(
                rectangle[2] * rectangle[3],
                preferred_size[0] * preferred_size[1],
            )
            for rectangle, preferred_size in zip(rectangles, preferred)
        ]
        coefficients = cp_sat_flex._flex_objective_coefficients(
            len(preferred),
            sum(w * h for w, h in preferred) + title_area,
            size_tol,
            scales,
        )
        components = cp_sat_flex._flex_objective_components(
            rectangles,
            preferred,
            width,
            height,
            title_rectangle,
        )
        return (
            cp_sat_flex._flex_objective_score(components, coefficients),
            components,
            coefficients,
        )

    def test_candidate_sizes_respect_bounds_and_preserve_aspect(self):
        picture = self.make_picture((300, 200))
        preferred = (375, 250)

        candidates = cp_sat_flex._flex_size_candidates(
            picture, preferred, 500, 0.10, keep_aspect=True
        )

        self.assertIn((375, 250), [candidate[:2] for candidate in candidates])
        for width, height, _area, _scale in candidates:
            self.assertGreaterEqual(width, 338)
            self.assertLessEqual(width, 412)
            self.assertGreaterEqual(height, 225)
            self.assertLessEqual(height, 275)
            self.assertLessEqual(abs(width * 200 - height * 300), 500)

    def test_size_tol_zero_and_very_small_tolerance(self):
        picture = self.make_picture((100, 100))

        exact = cp_sat_flex._flex_size_candidates(
            picture, (80, 80), 100, 0.0
        )
        tiny = cp_sat_flex._flex_size_candidates(
            picture, (80, 80), 100, 1e-12
        )

        self.assertEqual([candidate[:2] for candidate in exact], [(80, 80)])
        self.assertEqual([candidate[:2] for candidate in tiny], [(80, 80)])
        coefficients = cp_sat_flex._flex_objective_coefficients(
            1,
            6400,
            0.0,
            [exact[0][3]],
        )
        self.assertEqual(coefficients['integer']['size'], 0)
        self.assertEqual(coefficients['integer']['variation'], 0)
        self.assertGreater(coefficients['integer']['unused'], 0)
        tiny_tolerance_coefficients = (
            cp_sat_flex._flex_objective_coefficients(
                2,
                2 * 10**18,
                1e-8,
                [
                    CP_SAT_FLEX_SCALE_PRECISION,
                    CP_SAT_FLEX_SCALE_PRECISION + 10,
                ],
            )
        )
        self.assertGreater(
            tiny_tolerance_coefficients['integer']['size'], 0
        )
        self.assertGreater(
            tiny_tolerance_coefficients['integer']['variation'], 0
        )

    def test_small_resizing_can_substantially_reduce_unused_area(self):
        preferred = [(52, 40), (52, 40)]
        initial = [(0, 0, 52, 40), (0, 40, 52, 40)]
        resized = [(0, 0, 49, 38), (49, 0, 49, 38)]
        candidate_scales = [
            CP_SAT_FLEX_SCALE_PRECISION,
            cp_sat_flex._flex_scale_value(49 * 38, 52 * 40),
        ]

        initial_score, initial_terms, _ = self.objective(
            initial,
            preferred,
            100,
            80,
            0.10,
            candidate_scales=candidate_scales,
        )
        resized_score, resized_terms, _ = self.objective(
            resized,
            preferred,
            100,
            38,
            0.10,
            candidate_scales=candidate_scales,
        )

        self.assertEqual(initial_terms['unused_area'], 3840)
        self.assertEqual(resized_terms['unused_area'], 76)
        self.assertLess(resized_score, initial_score)

    def test_slightly_taller_layout_can_have_better_objective(self):
        preferred = [(300, 300), (1, 1000)]
        initial = [(0, 700, 300, 300), (400, 0, 1, 1000)]
        resized = [(0, 671, 330, 330), (400, 0, 1, 1000)]
        candidate_scales = [
            CP_SAT_FLEX_SCALE_PRECISION,
            cp_sat_flex._flex_scale_value(330 * 330, 300 * 300),
            cp_sat_flex._flex_scale_value(1 * 1100, 1 * 1000),
        ]

        initial_score, initial_terms, _ = self.objective(
            initial,
            preferred,
            1000,
            1000,
            0.10,
            candidate_scales=candidate_scales,
        )
        resized_score, resized_terms, _ = self.objective(
            resized,
            preferred,
            1000,
            1001,
            0.10,
            candidate_scales=candidate_scales,
        )

        self.assertEqual(initial_terms['unused_area'], 909000)
        self.assertEqual(resized_terms['unused_area'], 891100)
        self.assertLess(resized_score, initial_score)

    def test_uniform_resizing_has_zero_relative_scale_variation(self):
        preferred = [(100, 100), (100, 100)]
        resized = [(0, 0, 105, 105), (105, 0, 105, 105)]

        _score, components, _coefficients = self.objective(
            resized, preferred, 210, 105, 0.10
        )

        self.assertEqual(components['scale_variation'], 0)
        self.assertEqual(components['scales'][0], components['scales'][1])

    def test_excessive_scale_variation_is_penalized(self):
        preferred = [(100, 100), (100, 100)]
        uniform = [(0, 0, 100, 100), (100, 0, 100, 100)]
        varied = [(0, 0, 90, 90), (90, 0, 110, 110)]
        scales = [
            CP_SAT_FLEX_SCALE_PRECISION,
            cp_sat_flex._flex_scale_value(90 * 90, 100 * 100),
            cp_sat_flex._flex_scale_value(110 * 110, 100 * 100),
        ]

        _uniform_score, uniform_terms, _ = self.objective(
            uniform, preferred, 200, 100, 0.10,
            candidate_scales=scales,
        )
        varied_score, varied_terms, coefficients = self.objective(
            varied, preferred, 200, 110, 0.10,
            candidate_scales=scales,
        )
        varied_without_dispersion = dict(varied_terms)
        varied_without_dispersion['scale_variation'] = 0

        self.assertEqual(uniform_terms['scale_variation'], 0)
        self.assertGreater(varied_terms['scale_variation'], 0)
        self.assertGreater(
            varied_score,
            cp_sat_flex._flex_objective_score(
                varied_without_dispersion, coefficients
            ),
        )

    def test_fixed_point_coefficients_match_normalized_objective(self):
        preferred = [(100, 100), (100, 100)]
        rectangles = [(0, 0, 95, 95), (95, 0, 100, 100)]
        scales = [
            CP_SAT_FLEX_SCALE_PRECISION,
            cp_sat_flex._flex_scale_value(95 * 95, 100 * 100),
        ]

        score, components, coefficients = self.objective(
            rectangles,
            preferred,
            195,
            100,
            0.10,
            candidate_scales=scales,
        )
        tolerance = Fraction('0.10')
        expected = (
            Fraction(70, 100)
            * Fraction(components['unused_area'], 20000)
            + Fraction(10, 100)
            * Fraction(
                components['scale_deviation'],
                2 * CP_SAT_FLEX_SCALE_PRECISION * tolerance,
            )
            + Fraction(20, 100)
            * Fraction(
                components['scale_variation'],
                4 * CP_SAT_FLEX_SCALE_PRECISION * tolerance,
            )
        )

        self.assertEqual(
            Fraction(score, coefficients['scale_factor']),
            expected,
        )
        self.assertGreater(coefficients['integer']['unused'], 0)
        self.assertGreater(coefficients['integer']['size'], 0)
        self.assertGreater(coefficients['integer']['variation'], 0)

    def test_derived_height_bound_contains_all_better_than_seed_layouts(self):
        bound = cp_sat_flex._derive_flex_height_upper_bound(
            100,
            4000,
            300,
            3,
            20,
        )

        self.assertEqual(bound, 41)
        with self.assertRaisesRegex(ValueError, 'excludes its initial layout'):
            cp_sat_flex._derive_flex_height_upper_bound(
                100, 100, 0, 1, 2
            )

    def test_solution_selection_keeps_the_better_heuristic(self):
        self.assertEqual(
            cp_sat_flex._select_flex_solution_source(
                'Feasible', 110, 100
            ),
            'Heuristic solution retained because it scored better',
        )
        self.assertEqual(
            cp_sat_flex._select_flex_solution_source(
                'Unknown', None, 100
            ),
            'Heuristic fallback because no solver solution was found',
        )
        self.assertEqual(
            cp_sat_flex._select_flex_solution_source(
                'Optimal', 100, 100
            ),
            'CP-SAT optimal solution',
        )

    def test_flex_method_keeps_title_fixed_and_returns_valid_geometry(self):
        pictures = [
            self.make_picture((40, 80)),
            self.make_picture((80, 40)),
            self.make_picture((40, 40)),
        ]
        title_pic = self.make_picture((30, 8))
        original_title_size = title_pic.orig_p.size
        preferred_sizes, _ = calculate_preferred_sizes(
            pictures,
            160,
            reserved_area=original_title_size[0] * original_title_size[1],
        )

        layout, height, info = CP_SAT_Flex_method(
            pictures,
            160,
            title_pic=title_pic,
            time_limit=5,
            return_info=True,
        )

        validate_layout_geometry(layout, 160, height)
        self.assertEqual(title_pic.p.size, original_title_size)
        self.assertEqual(
            (title_pic.w, title_pic.h), original_title_size
        )
        self.assertEqual(
            height,
            max(picture.y + picture.h for picture in layout),
        )
        self.assertIn(
            info['solution_source'],
            (
                'CP-SAT optimal solution',
                'CP-SAT feasible solution',
                'Heuristic solution retained because it scored better',
                'Heuristic fallback because no solver solution was found',
            ),
        )
        stats = calculate_layout_statistics(
            pictures,
            layout,
            preferred_sizes,
            160,
            height,
            'CP-SAT-Flex',
            0.0,
            title_pic=title_pic,
            solver_info=info,
        )
        self.assertEqual(stats['image_count'], len(pictures))
        self.assertEqual(stats['title_area'], 30 * 8)
        self.assertIn(
            info['solution_source'],
            format_layout_statistics(stats),
        )

    def test_no_solver_incumbent_returns_valid_maxrects_fallback(self):
        from ortools.sat.python import cp_model

        class FakeSolver:
            def __init__(self):
                self.parameters = type('Parameters', (), {})()

            def Solve(self, _model):
                return cp_model.UNKNOWN

            def StatusName(self, _status):
                return 'UNKNOWN'

            def WallTime(self):
                return 0.01

        pictures = [self.make_picture((40, 40)), self.make_picture((40, 40))]
        with mock.patch(
            'ortools.sat.python.cp_model.CpSolver',
            return_value=FakeSolver(),
        ):
            layout, height, info = CP_SAT_Flex_method(
                pictures,
                100,
                time_limit=1,
                return_info=True,
            )

        validate_layout_geometry(layout, 100, height)
        self.assertEqual(info['solver_status'], 'Unknown')
        self.assertEqual(info['fallback_method'], 'MaxRects')
        self.assertEqual(
            info['solution_source'],
            'Heuristic fallback because no solver solution was found',
        )

    def test_rejects_invalid_size_tolerance_and_infeasible_width(self):
        picture = self.make_picture((100, 100))
        for size_tol in (-0.1, 1.0, float('inf')):
            with self.subTest(size_tol=size_tol):
                with self.assertRaisesRegex(ValueError, '--size_tol'):
                    CP_SAT_Flex_method(
                        [picture], 100, size_tol=size_tol
                    )

        with self.assertRaises(ValueError):
            CP_SAT_Flex_method(
                [picture],
                1,
                area_tol=0.0,
                size_tol=0.01,
            )
