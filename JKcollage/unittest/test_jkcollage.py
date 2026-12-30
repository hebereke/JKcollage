import contextlib
import io
import importlib.util
import math
import os
from fractions import Fraction
from pathlib import Path
import random
import runpy
import statistics
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from JKcollage.packing.bric import _bric_alignment, _bric_max_scale_error
from JKcollage import cli
from JKcollage import rendering
from JKcollage.packing import cp_sat
from JKcollage.packing import cp_sat_flex
from JKcollage.packing import pulp_solver

source_file = Path(__file__).resolve().parents[1] / 'JKcollage.py'
spec = importlib.util.spec_from_file_location('jkcollage_module', source_file)
if spec is None or spec.loader is None:
    raise ImportError('Could not load JKcollage.py for tests')
jkcollage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jkcollage)

PuLP_method = jkcollage.PuLP_method
MaxRects_method = jkcollage.MaxRects_method
CP_SAT_method = jkcollage.CP_SAT_method
CP_SAT_Flex_method = jkcollage.CP_SAT_Flex_method
BRIC_method = jkcollage.BRIC_method
BL_method = jkcollage.BL_method
Grid_method = jkcollage.Grid_method
calculate_preferred_sizes = jkcollage.calculate_preferred_sizes
find_image_files = jkcollage.find_image_files
norm = jkcollage.norm
title = jkcollage.title
validate_title_width = jkcollage.validate_title_width


class TestFindImageFiles(unittest.TestCase):
    def test_recursive_search_includes_nested_jpg_files(self):
        with tempfile.TemporaryDirectory() as root:
            nested = os.path.join(root, 'nested')
            os.makedirs(nested)
            direct_file = os.path.join(root, 'direct.jpg')
            nested_file = os.path.join(nested, 'nested.jpg')
            open(direct_file, 'w').close()
            open(nested_file, 'w').close()

            direct_matches = find_image_files([root])
            recursive_matches = find_image_files([root], recursive=True)

            self.assertEqual(set(direct_matches), {direct_file})
            self.assertEqual(set(recursive_matches), {direct_file, nested_file})


class TestImageNumValidation(unittest.TestCase):
    METHODS = (
        'BL', 'Grid', 'MaxRects', 'PuLP', 'CP-SAT', 'CP-SAT-Flex', 'BRIC'
    )

    def parse_args(self, method, image_num=None, include_image_num=True):
        parser = cli.build_parser()
        argv = ['--method', method, '--title']
        if include_image_num:
            argv.extend(['--image_num', str(image_num)])
        argv.append('Images')
        return parser, parser.parse_args(argv)

    def test_invalid_image_counts_fail_before_opening_for_every_method(self):
        paths = ['first.jpg', 'second.jpg', 'third.jpg', 'fourth.jpg']
        invalid_counts = (
            (0, '--image_num must be a positive integer'),
            (-1, '--image_num must be a positive integer'),
            (5, '--image_num exceeds the number of discovered images'),
        )
        for method in self.METHODS:
            for image_num, message in invalid_counts:
                with self.subTest(method=method, image_num=image_num):
                    parser, args = self.parse_args(method, image_num)
                    image_open = mock.Mock()
                    stderr = io.StringIO()
                    with mock.patch.object(
                        cli, 'find_image_files', return_value=paths
                    ), mock.patch.object(
                        cli.PIL.Image, 'open', image_open
                    ), contextlib.redirect_stderr(stderr):
                        with self.assertRaises(SystemExit) as caught:
                            cli.run(args, parser)

                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn(message, stderr.getvalue())
                    self.assertNotIn('Traceback', stderr.getvalue())
                    image_open.assert_not_called()

    def test_valid_counts_open_only_selected_paths_in_discovery_order(self):
        paths = ['first.jpg', 'second.jpg', 'third.jpg', 'fourth.jpg']
        selections = (
            (None, False, paths),
            (1, True, paths[:1]),
            (len(paths), True, paths),
        )

        class StopBeforePacking(Exception):
            pass

        for method in self.METHODS:
            for image_num, include_image_num, expected_paths in selections:
                with self.subTest(method=method, image_num=image_num):
                    parser, args = self.parse_args(
                        method, image_num, include_image_num
                    )
                    opened_paths = []

                    def open_image(path):
                        opened_paths.append(path)
                        return cli.PIL.Image.new('RGB', (20, 20))

                    with mock.patch.object(
                        cli, 'find_image_files', return_value=paths
                    ), mock.patch.object(
                        cli.PIL.Image, 'open', side_effect=open_image
                    ), mock.patch.object(
                        cli, 'title', side_effect=StopBeforePacking
                    ):
                        with self.assertRaises(StopBeforePacking):
                            cli.run(args, parser)

                    self.assertEqual(opened_paths, expected_paths)


class TestNorm(unittest.TestCase):
    def test_invalid_area_tolerance_is_rejected_by_direct_calls(self):
        for value in (-0.1, 1.0, 1.1, math.nan, math.inf, -math.inf):
            for method in (calculate_preferred_sizes, norm):
                with self.subTest(area_tol=value, method=method.__name__):
                    picture = SimpleNamespace(w=20, h=20, type=3, resize=mock.Mock())
                    with self.assertRaisesRegex(ValueError, r'area tolerance.*\[0, 1\)'):
                        method([picture], 100, area_tol=value)
                    picture.resize.assert_not_called()
                    self.assertEqual((picture.w, picture.h), (20, 20))

    def test_valid_area_tolerance_boundaries(self):
        picture = SimpleNamespace(w=20, h=20, type=3)
        for value, unit in [(0.0, 512), (1 - 1 / 512**2, 1)]:
            with self.subTest(area_tol=value):
                sizes, actual = calculate_preferred_sizes([picture], 1024, area_tol=value)
                self.assertEqual(actual, unit)
                self.assertEqual(sizes, [(2 * unit, 2 * unit)])

    def test_zero_dimensions_rejected_before_modifying_or_resizing_images(self):
        for width, options in [
            (1, {}),
            (10, {'area_tol': 0.99, 'keep_aspect': True}),
            (10, {'reserved_area': 100}),
        ]:
            for resize in (True, False):
                with self.subTest(width=width, options=options, resize=resize):
                    picture = SimpleNamespace(w=20, h=20, type=3, resize=mock.Mock())
                    with self.assertRaisesRegex(ValueError, 'round to zero.*--width'):
                        norm([picture], width, resize=resize, **options)
                    self.assertEqual((picture.w, picture.h), (20, 20))
                    picture.resize.assert_not_called()

    def test_smallest_positive_unit_is_valid(self):
        picture = SimpleNamespace(w=20, h=20, type=3)
        self.assertEqual(calculate_preferred_sizes([picture], 2), ([(2, 2)], 1))

    def test_cli_reports_tiny_width_without_traceback(self):
        with tempfile.TemporaryDirectory() as root:
            jkcollage.PIL.Image.new('RGB', (10, 10)).save(Path(root) / 'input.jpg')
            for method in ('BL', 'Grid', 'MaxRects', 'PuLP', 'CP-SAT', 'CP-SAT-Flex', 'BRIC'):
                for options in ([], ['--stats']):
                    with self.subTest(method=method, options=options):
                        argv = [str(source_file), '--method', method, '--width', '1',
                                '--output', str(Path(root) / 'out.png'), root] + options
                        stderr = io.StringIO()
                        with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stderr(stderr):
                            with self.assertRaises(SystemExit) as caught:
                                runpy.run_path(str(source_file), run_name='__main__')
                        self.assertEqual(caught.exception.code, 2)
                        self.assertIn('round to zero', stderr.getvalue())

    def test_area_tolerance_scales_the_normalized_size(self):
        class Picture:
            w = 100
            h = 100
            type = 3

            def resize(self):
                pass

        picture = Picture()
        unit_width = norm([picture], 100, area_tol=0.25)

        self.assertEqual(unit_width, 43)
        self.assertEqual((picture.w, picture.h), (86, 86))


class TestTitle(unittest.TestCase):
    def test_title_renders_using_the_font_bounding_box(self):
        font = jkcollage.PIL.ImageFont.load_default()
        with mock.patch.object(
            jkcollage.PIL.ImageFont, 'truetype', return_value=font
        ) as load_font:
            image = title('Namco Arcade Classics', 'unused-font-path', 24)

        load_font.assert_called_once_with('unused-font-path', 24)
        self.assertEqual(image.mode, 'RGB')
        self.assertGreater(image.width, 0)
        self.assertGreater(image.height, 0)

    def test_title_must_fit_the_collage_width(self):
        class TitleImage:
            width = 1302

        with self.assertRaisesRegex(ValueError, '1302 px.*1000 px'):
            validate_title_width(TitleImage(), 1000)

        validate_title_width(TitleImage(), 1302)


class TestDrawResult(unittest.TestCase):
    def test_normal_rendering_does_not_load_a_font_and_preserves_pixels(self):
        first_image = jkcollage.PIL.Image.new('RGB', (2, 2), 'red')
        second_image = jkcollage.PIL.Image.new('RGB', (1, 2), 'blue')
        pictures = [
            SimpleNamespace(x=1, y=1, w=2, h=2, p=first_image),
            SimpleNamespace(x=3, y=0, w=1, h=2, p=second_image),
        ]

        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'collage.png'
            font_name = str(Path(root) / 'missing-font.ttf')
            with mock.patch.object(
                rendering.PIL.ImageFont, 'truetype'
            ) as load_font:
                rendering.draw_result(
                    pictures,
                    4,
                    5,
                    str(output),
                    bg='white',
                    display_result=False,
                    frame_only=False,
                    frame_width=2,
                    font_size=16,
                    font_name=font_name,
                )

            load_font.assert_not_called()
            expected = jkcollage.PIL.Image.new('RGB', (5, 4), 'white')
            expected.paste(first_image, (1, 1))
            expected.paste(second_image, (3, 0))
            with jkcollage.PIL.Image.open(output) as actual:
                self.assertEqual(actual.size, (5, 4))
                self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_frame_rendering_loads_the_selected_font_once(self):
        pictures = [
            SimpleNamespace(x=0, y=0, w=20, h=20, type=1),
            SimpleNamespace(x=20, y=0, w=20, h=20, type=2),
            SimpleNamespace(x=40, y=0, w=20, h=20, type=3),
        ]
        font = jkcollage.PIL.ImageFont.load_default()

        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'frames.png'
            with mock.patch.object(
                rendering.PIL.ImageFont, 'truetype', return_value=font
            ) as load_font:
                rendering.draw_result(
                    pictures,
                    20,
                    60,
                    str(output),
                    bg='white',
                    display_result=False,
                    frame_only=True,
                    frame_width=2,
                    font_size=14,
                    font_name='selected-font.ttf',
                )

        load_font.assert_called_once_with('selected-font.ttf', 14)

    def test_missing_fonts_still_fail_when_required(self):
        picture = SimpleNamespace(
            x=0,
            y=0,
            w=20,
            h=20,
            type=1,
            p=jkcollage.PIL.Image.new('RGB', (20, 20), 'red'),
        )
        with tempfile.TemporaryDirectory() as root:
            missing_font = str(Path(root) / 'missing-font.ttf')
            with self.assertRaises(OSError):
                rendering.draw_result(
                    [picture],
                    20,
                    20,
                    str(Path(root) / 'frames.png'),
                    bg='white',
                    display_result=False,
                    frame_only=True,
                    frame_width=2,
                    font_size=14,
                    font_name=missing_font,
                )
            with self.assertRaises(OSError):
                title('Requires a font', missing_font, 14)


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


class TestGridMethod(unittest.TestCase):
    def pack(self, sizes, width, expected_height, title=None):
        pictures = [SimpleNamespace(w=w, h=h) for w, h in sizes]
        expected = list(pictures)
        if title is not None:
            expected.append(title)
        result, height = Grid_method(pictures, width, title)
        self.assertEqual(height, expected_height)
        self.assertEqual([id(p) for p in result], [id(p) for p in expected])
        self.assertEqual([(p.w, p.h) for p in pictures], sizes)
        jkcollage.validate_layout_geometry(result, width, height)
        return pictures

    def test_identical_squares_use_minimum_rows(self):
        for count, side, height in [(10, 316, 1264), (25, 200, 1000), (50, 140, 1120)]:
            with self.subTest(count=count):
                self.pack([(side, side)] * count, 1000, height)

    def test_mixed_grid_hits_cell_area_bound(self):
        sizes = [(123, 246)] * 7 + [(246, 123)] * 10 + [(246, 246)] * 8
        random.Random(1234).shuffle(sizes)
        self.pack(sizes, 1000, 1107)

    def test_pinwheel_fits_odd_by_odd_corner(self):
        pictures = self.pack([(2, 1), (1, 2)] * 2, 3, 3)
        self.assertTrue(all(p.x + p.w <= 1 or p.x >= 2 or
                            p.y + p.h <= 1 or p.y >= 2 for p in pictures))
        self.pack([(1, 2)] * 3 + [(2, 1)] * 3 + [(2, 2)] * 3, 5, 5)

    def test_area_bound_can_be_infeasible_due_to_orientation(self):
        # One vertical and one horizontal domino cannot tile a 2x2 board.
        self.pack([(1, 2), (2, 1)], 2, 3)
        self.pack([(1, 2)] * 5 + [(2, 1)], 4, 4)

    def test_title_stays_above_tiles_and_is_centered(self):
        title = SimpleNamespace(w=13, h=7)
        pictures = self.pack([(20, 10), (10, 20)] * 2, 31, 37, title)
        self.assertEqual((title.x, title.y, title.w, title.h), (9, 0, 13, 7))
        self.assertTrue(all(p.y >= 7 for p in pictures))

    def test_arbitrary_sizes_are_centered_in_common_cells(self):
        pictures = self.pack([(8, 4), (4, 10), (7, 9)], 18, 20)
        self.assertEqual([(p.x, p.y) for p in pictures], [(1, 3), (11, 0), (1, 10)])

    def test_invalid_dimensions_are_rejected(self):
        for sizes, width in [([], 10), ([(4, 4)], 0), ([(0, 2)], 10), ([(11, 2)], 10)]:
            with self.subTest(sizes=sizes, width=width), self.assertRaises(ValueError):
                Grid_method([SimpleNamespace(w=w, h=h) for w, h in sizes], width)

    def test_grid_cli_with_and_without_statistics(self):
        with tempfile.TemporaryDirectory() as root:
            for index, size in enumerate([(10, 20), (20, 10)] * 2):
                jkcollage.PIL.Image.new('RGB', size, 'blue').save(
                    Path(root) / f'{index}.jpg'
                )
            output = Path(root) / 'grid.png'
            args = [str(source_file), '--method', 'Grid', '--width', '100',
                    '--output', str(output), root]
            font = jkcollage.PIL.ImageFont.load_default()
            images = []
            for options in ([], ['--stats']):
                stdout = io.StringIO()
                with mock.patch.object(sys, 'argv', args + options), \
                        mock.patch.object(jkcollage.PIL.ImageFont, 'truetype', return_value=font), \
                        contextlib.redirect_stdout(stdout):
                    runpy.run_path(str(source_file), run_name='__main__')
                with jkcollage.PIL.Image.open(output) as image:
                    self.assertEqual(image.size, (100, 140))
                    images.append(image.tobytes())
                self.assertEqual('Packing method: Grid' in stdout.getvalue(), bool(options))
            self.assertEqual(images[0], images[1])


class TestMaxRectsMethod(unittest.TestCase):
    def test_requires_positive_integer_width_even_for_empty_input(self):
        for width in (0, -1, 10.0, True, '10', None):
            for pictures in ([], [SimpleNamespace(w=1, h=1)]):
                with self.subTest(width=width, count=len(pictures)):
                    with self.assertRaisesRegex(ValueError, 'positive integer'):
                        MaxRects_method(pictures, width)

    def test_sorted_shelves_reach_nine_rows_for_mixed_jackets(self):
        sizes = [(123, 246)] * 7 + [(246, 123)] * 10 + [(246, 246)] * 8
        random.Random(1234).shuffle(sizes)
        pictures = [SimpleNamespace(w=w, h=h) for w, h in sizes]
        original_order = list(pictures)

        result, height = MaxRects_method(pictures, 1000)

        # 66 cells at eight cells per row require at least nine rows.
        self.assertEqual(height, 9 * 123)
        self.assertEqual([id(p) for p in result], [id(p) for p in original_order])
        self.assertEqual([(p.w, p.h) for p in result], sizes)
        jkcollage.validate_layout_geometry(result, 1000, height)

    def test_narrower_first_breaks_equal_height_ties_on_shelves(self):
        sizes = [(2, 2), (4, 3), (6, 4), (5, 3)]
        pictures = [SimpleNamespace(w=w, h=h) for w, h in sizes]

        result, height = MaxRects_method(pictures, 10)

        self.assertEqual(height, 7)
        jkcollage.validate_layout_geometry(result, 10, height)

    def test_returns_a_non_overlapping_layout_within_width(self):
        class Picture:
            def __init__(self, width, height):
                self.w = width
                self.h = height
                self.x = 0
                self.y = 0

        pictures = [
            Picture(6, 6),
            Picture(4, 4),
            Picture(4, 6),
            Picture(3, 2),
        ]
        pictures, height = MaxRects_method(pictures, 10)

        self.assertTrue(all(p.x >= 0 and p.x + p.w <= 10 for p in pictures))
        self.assertTrue(all(p.y >= 0 and p.y + p.h <= height for p in pictures))
        for i, first in enumerate(pictures):
            for second in pictures[i + 1:]:
                overlaps = (
                    first.x < second.x + second.w
                    and second.x < first.x + first.w
                    and first.y < second.y + second.h
                    and second.y < first.y + first.h
                )
                self.assertFalse(overlaps)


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
        return jkcollage.JK(jkcollage.PIL.Image.new('RGB', size))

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
                    jkcollage.CP_SAT_FLEX_SCALE_PRECISION,
                    jkcollage.CP_SAT_FLEX_SCALE_PRECISION + 10,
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
            jkcollage.CP_SAT_FLEX_SCALE_PRECISION,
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
            jkcollage.CP_SAT_FLEX_SCALE_PRECISION,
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
            jkcollage.CP_SAT_FLEX_SCALE_PRECISION,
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
            jkcollage.CP_SAT_FLEX_SCALE_PRECISION,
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
                2 * jkcollage.CP_SAT_FLEX_SCALE_PRECISION * tolerance,
            )
            + Fraction(20, 100)
            * Fraction(
                components['scale_variation'],
                4 * jkcollage.CP_SAT_FLEX_SCALE_PRECISION * tolerance,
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

        jkcollage.validate_layout_geometry(layout, 160, height)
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
        stats = jkcollage.calculate_layout_statistics(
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
            jkcollage.format_layout_statistics(stats),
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

        jkcollage.validate_layout_geometry(layout, 100, height)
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


class TestBricMethod(unittest.TestCase):
    def make_picture(self, size):
        source = jkcollage.PIL.Image.new('RGB', size, 'blue')
        return jkcollage.JK(source)

    def pack(self, sizes, width, keep_aspect=False, title_pic=None, area_tol=0):
        pictures = [self.make_picture(size) for size in sizes]
        title_area = (
            title_pic.orig_w * title_pic.orig_h
            if title_pic is not None
            else 0
        )
        _, unit_width = calculate_preferred_sizes(
            pictures,
            width,
            area_tol=area_tol,
            keep_aspect=keep_aspect,
            reserved_area=title_area,
        )
        result, height = BRIC_method(
            pictures,
            width,
            area_tol=area_tol,
            keep_aspect=keep_aspect,
            title_pic=title_pic,
        )
        return pictures, result, height, unit_width

    def assert_valid_layout(self, pictures, result, width, height, title_pic=None):
        expected = list(pictures)
        if title_pic is not None:
            expected.append(title_pic)
        self.assertEqual(len(result), len(expected))
        self.assertEqual(
            {id(picture) for picture in result},
            {id(picture) for picture in expected},
        )

        for picture in result:
            self.assertIsInstance(picture.x, int)
            self.assertIsInstance(picture.y, int)
            self.assertIsInstance(picture.w, int)
            self.assertIsInstance(picture.h, int)
            self.assertGreater(picture.w, 0)
            self.assertGreater(picture.h, 0)
            self.assertGreaterEqual(picture.x, 0)
            self.assertGreaterEqual(picture.y, 0)
            self.assertLessEqual(picture.x + picture.w, width)
            self.assertLessEqual(picture.y + picture.h, height)
            self.assertEqual(picture.p.size, (picture.w, picture.h))

        for index, first in enumerate(result):
            for second in result[index + 1:]:
                overlaps = (
                    first.x < second.x + second.w
                    and second.x < first.x + first.w
                    and first.y < second.y + second.h
                    and second.y < first.y + first.h
                )
                self.assertFalse(overlaps)

        photo_height = height - (title_pic.h if title_pic is not None else 0)
        self.assertEqual(
            sum(picture.w * picture.h for picture in pictures),
            width * photo_height,
        )

    def test_single_square_keeps_normalized_shape(self):
        pictures, result, height, unit_width = self.pack([(100, 100)], 997)

        self.assertEqual(height, 997)
        self.assertEqual((pictures[0].w, pictures[0].h), (997, 997))
        self.assertGreater(unit_width, 0)
        self.assert_valid_layout(pictures, result, 997, height)

    def test_single_portrait_keeps_normalized_shape(self):
        pictures, result, height, _ = self.pack([(100, 200)], 997)

        self.assertEqual((pictures[0].w, pictures[0].h), (997, 1994))
        self.assert_valid_layout(pictures, result, 997, height)

    def test_single_landscape_keeps_normalized_shape(self):
        pictures, result, height, _ = self.pack([(200, 100)], 997)

        self.assertEqual((pictures[0].w, pictures[0].h), (997, 499))
        self.assert_valid_layout(pictures, result, 997, height)

    def test_two_square_images_pack_without_gaps_or_overlaps(self):
        pictures, result, height, _ = self.pack([(100, 100)] * 2, 997)

        self.assert_valid_layout(pictures, result, 997, height)

    def test_square_grid_reaches_preferred_sizes(self):
        pictures, result, height, _ = self.pack([(100, 100)] * 25, 1000)

        self.assert_valid_layout(pictures, result, 1000, height)
        self.assertEqual(height, 1000)
        self.assertEqual({(p.w, p.h) for p in pictures}, {(200, 200)})

    def test_incomplete_grids_balance_scale_and_canvas_height(self):
        for count, max_variation in [(10, 14), (50, 5)]:
            with self.subTest(count=count):
                pictures, result, height, unit = self.pack([(100, 100)] * count, 1000)
                self.assert_valid_layout(pictures, result, 1000, height)
                stats = jkcollage.calculate_layout_statistics(
                    pictures, result, [(2 * unit, 2 * unit)] * count,
                    1000, height, 'BRIC', 0,
                )
                self.assertLess(stats['scale_variation_percent'], max_variation)
                self.assertLess(abs(height - 1000), 100)

    def test_mixed_grids_avoid_extreme_canvas_aspect_ratios(self):
        # Previously these produced heights of 480, 457 and 1400 at width 800.
        for portraits, landscapes, squares in [(4, 5, 1), (2, 6, 3), (4, 2, 4)]:
            with self.subTest(portraits=portraits, landscapes=landscapes):
                sizes = (
                    [(100, 200)] * portraits + [(200, 100)] * landscapes
                    + [(100, 100)] * squares
                )
                pictures, result, height, _ = self.pack(sizes, 800)
                self.assert_valid_layout(pictures, result, 800, height)
                self.assertLess(max(height / 800, 800 / height), 1.2)

    def test_canvas_target_respects_area_tolerance(self):
        pictures, result, height, _ = self.pack([(100, 100)] * 8, 800, area_tol=0.5)
        self.assert_valid_layout(pictures, result, 800, height)
        self.assertEqual(height, 400)

    def test_max_scale_error_is_relative_and_not_diluted_by_more_images(self):
        error = _bric_max_scale_error
        self.assertEqual(error([math.log(1.5)] * 4), 0)
        for count in (3, 36):
            for factor in (1.5, 1 / 1.5):
                scales = [math.log(1.2)] * (count - 1) + [math.log(1.2 * factor)]
                self.assertAlmostEqual(error(scales), math.log(1.5) ** 2)

    def test_mixed_ratios_limit_outliers_without_flattening_canvas(self):
        sizes = [(80, 113)] * 24 + [(87, 113)] * 5 + [(113, 80)] * 7
        title_pic = self.make_picture((760, 30))
        pictures, result, height, _ = self.pack(
            sizes, 800, keep_aspect=True, title_pic=title_pic
        )
        self.assert_valid_layout(pictures, result, 800, height, title_pic)
        self.assertLess(abs(height - 800), 80)
        areas = [p.w * p.h for p in pictures]
        self.assertLess(max(areas) / statistics.median(areas), 1.4)

    def test_portrait_heavy_collection_with_title_keeps_canvas_balanced(self):
        # With original ratios, a nearly uniform grid used to be only 462px tall.
        sizes = [(80, 113)] * 29 + [(113, 80)] * 7
        title_pic = self.make_picture((760, 30))
        pictures, result, height, _ = self.pack(
            sizes, 800, keep_aspect=True, title_pic=title_pic
        )

        self.assert_valid_layout(pictures, result, 800, height, title_pic)
        self.assertLess(max(height / 800, 800 / height), 1.2)
        for picture, (w, h) in zip(pictures, sizes):
            self.assertAlmostEqual((picture.w / picture.h) / (w / h), 1, delta=0.02)

    def test_mixed_columns_can_use_every_preferred_size(self):
        sizes = [(100, 200)] * 6 + [(200, 100)] * 4 + [(100, 100)] * 4
        pictures, result, height, unit = self.pack(sizes, 996)

        self.assert_valid_layout(pictures, result, 996, height)
        self.assertEqual(height, 996)
        self.assertEqual(
            [(p.w, p.h) for p in pictures],
            [(unit, 2 * unit)] * 6 + [(2 * unit, unit)] * 4
            + [(2 * unit, 2 * unit)] * 4,
        )

    def test_odd_number_of_mixed_images_is_fully_packed(self):
        sizes = [(100, 200), (200, 100), (100, 100), (120, 240), (240, 120)]
        pictures, result, height, _ = self.pack(sizes, 997)

        self.assert_valid_layout(pictures, result, 997, height)

    def test_keep_aspect_preserves_original_ratio_to_pixel_rounding(self):
        pictures, result, height, _ = self.pack(
            [(137, 211)], 997, keep_aspect=True
        )
        picture = pictures[0]
        expected_ratio = picture.orig_w / picture.orig_h

        self.assertLessEqual(
            abs(picture.w - expected_ratio * picture.h),
            expected_ratio / 2.0 + 1e-9,
        )
        self.assertEqual(picture.orig_p.size, (137, 211))
        self.assert_valid_layout(pictures, result, 997, height)

    def test_mixed_normalized_shapes_remain_close_to_their_targets(self):
        pictures, result, height, _ = self.pack(
            [(100, 200), (200, 100), (100, 100)], 997
        )

        for picture, (target_width, target_height) in zip(
            pictures, ((1, 2), (2, 1), (1, 1))
        ):
            self.assertLessEqual(
                abs(picture.w * target_height - picture.h * target_width),
                2,
            )
        self.assert_valid_layout(pictures, result, 997, height)

    def test_fixed_title_is_centered_and_not_resized(self):
        pictures = [self.make_picture((100, 200)), self.make_picture((200, 100))]
        title_pic = self.make_picture((31, 7))
        title_size = title_pic.orig_p.size

        result, height = BRIC_method(
            pictures,
            97,
            title_pic=title_pic,
        )

        self.assertEqual(title_pic.p.size, title_size)
        self.assertEqual((title_pic.w, title_pic.h), title_size)
        self.assertEqual(title_pic.x, (97 - title_size[0]) // 2)
        self.assertEqual(title_pic.y, 0)
        self.assertTrue(all(picture.y >= title_size[1] for picture in pictures))
        self.assert_valid_layout(
            pictures, result, 97, height, title_pic=title_pic
        )

    def test_small_width_produces_positive_integer_rectangles(self):
        pictures, result, height, _ = self.pack(
            [(100, 200), (200, 100), (100, 100)], 11
        )

        self.assert_valid_layout(pictures, result, 11, height)

    def test_area_tolerance_changes_preferred_scale_without_resampling_source(self):
        pictures = [self.make_picture((100, 100))]
        original = pictures[0].orig_p

        _, unit_width = calculate_preferred_sizes(
            pictures,
            100,
            area_tol=0.36,
        )
        result, _ = BRIC_method(
            pictures,
            100,
            area_tol=0.36,
        )

        self.assertLess(unit_width, 50)
        self.assertIs(pictures[0].orig_p, original)
        self.assertEqual(original.size, (100, 100))
        self.assertIs(result[0], pictures[0])

    def test_shuffle_staggers_edges_and_limits_size_changes(self):
        sizes = [(80, 113)] * 24 + [(87, 113)] * 5 + [(113, 80)] * 7

        def layout(seed=None):
            pictures = [self.make_picture(size) for size in sizes]
            title_pic = self.make_picture((760, 30))
            result, height = BRIC_method(
                pictures, 800, keep_aspect=True, title_pic=title_pic,
                shuffle=seed is not None, seed=seed,
            )
            self.assert_valid_layout(pictures, result, 800, height, title_pic)
            self.assertEqual((title_pic.x, title_pic.y), (20, 0))
            return height - title_pic.h, {
                i: (p.x, p.y - title_pic.h, p.w, p.h)
                for i, p in enumerate(pictures)
            }

        old_height, original = layout()
        height, shuffled = layout(1)
        self.assertEqual((height, shuffled), layout(1))
        self.assertNotEqual(shuffled, layout(2)[1])
        self.assertLess(
            _bric_alignment(shuffled, 800, height),
            _bric_alignment(original, 800, old_height),
        )
        self.assertLessEqual(abs(height - old_height), old_height * 0.03)
        for i, rect in original.items():
            for axis in (2, 3):
                self.assertLessEqual(abs(shuffled[i][axis] - rect[axis]), rect[axis] * 0.08)

    def test_identical_ordered_inputs_have_deterministic_layouts(self):
        sizes = [(100, 200), (200, 100), (100, 100), (120, 240), (240, 120)]
        first, _, first_height, _ = self.pack(sizes, 997)
        second, _, second_height, _ = self.pack(sizes, 997)

        self.assertEqual(first_height, second_height)
        self.assertEqual(
            [(p.x, p.y, p.w, p.h) for p in first],
            [(p.x, p.y, p.w, p.h) for p in second],
        )

    def test_rejects_invalid_width_empty_images_and_oversized_title(self):
        with self.assertRaisesRegex(ValueError, 'positive integer'):
            BRIC_method([self.make_picture((10, 10))], 0)
        with self.assertRaisesRegex(ValueError, 'at least one'):
            BRIC_method([], 10)
        with self.assertRaisesRegex(ValueError, 'exceeds the collage width'):
            BRIC_method(
                [self.make_picture((10, 10))],
                10,
                title_pic=self.make_picture((11, 2)),
            )

    def test_rejects_nonpositive_source_dimensions(self):
        picture = self.make_picture((10, 10))
        picture.orig_w = 0

        with self.assertRaisesRegex(ValueError, 'source image dimensions'):
            BRIC_method([picture], 100)

    def test_invalid_area_tolerance_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'range \\[0, 1\\)'):
            BRIC_method(
                [self.make_picture((10, 10))],
                100,
                area_tol=1.0,
            )

    def test_frame_label_font_size_is_at_least_one_pixel(self):
        self.assertEqual(jkcollage.frame_label_font_size(1), 1)


class TestBLMethod(unittest.TestCase):
    def test_existing_bottom_left_method_keeps_images_in_bounds(self):
        class Picture:
            def __init__(self, width, height):
                self.w = width
                self.h = height
                self.x = 0
                self.y = 0

        pictures = [Picture(6, 6), Picture(4, 4), Picture(4, 6)]
        pictures, height = BL_method(pictures, 10)

        self.assertTrue(all(p.x >= 0 and p.x + p.w <= 10 for p in pictures))
        self.assertTrue(all(p.y >= 0 and p.y + p.h <= height for p in pictures))


class TestLayoutStatistics(unittest.TestCase):
    class Picture:
        def __init__(self, x, y, width, height):
            self.x = x
            self.y = y
            self.w = width
            self.h = height

    def calculate(self, pictures, preferred, width, height, **kwargs):
        return jkcollage.calculate_layout_statistics(
            pictures,
            kwargs.pop('layout_pics', pictures),
            preferred,
            width,
            height,
            kwargs.pop('method', 'BL'),
            kwargs.pop('elapsed_seconds', 0.01),
            **kwargs
        )

    def make_solver_pictures(self):
        return [
            jkcollage.JK(jkcollage.PIL.Image.new('RGB', (40, 40))),
            jkcollage.JK(jkcollage.PIL.Image.new('RGB', (40, 40))),
        ]

    def run_method(self, method, stats_enabled):
        pictures = self.make_solver_pictures()
        width = 80
        preferred, _ = calculate_preferred_sizes(pictures, width)
        solver_info = None
        if method == 'BRIC':
            layout, height = BRIC_method(
                pictures,
                width,
                resample=not stats_enabled,
            )
        else:
            norm(pictures, width, resize=not stats_enabled)
            if method == 'BL':
                layout, height = BL_method(pictures, width)
            elif method == 'Grid':
                layout, height = Grid_method(pictures, width)
            elif method == 'MaxRects':
                layout, height = MaxRects_method(pictures, width)
            elif method == 'CP-SAT':
                if stats_enabled:
                    layout, height, solver_info = CP_SAT_method(
                        pictures,
                        width,
                        return_info=True,
                    )
                else:
                    layout, height = CP_SAT_method(pictures, width)
            elif method == 'CP-SAT-Flex':
                if stats_enabled:
                    layout, height, solver_info = CP_SAT_Flex_method(
                        pictures,
                        width,
                        time_limit=5,
                        return_info=True,
                        resample=False,
                    )
                else:
                    layout, height = CP_SAT_Flex_method(
                        pictures,
                        width,
                        time_limit=5,
                    )
            else:
                if stats_enabled:
                    layout, height, solver_info = PuLP_method(
                        pictures,
                        width,
                        return_info=True,
                    )
                else:
                    layout, height = PuLP_method(pictures, width)

        if stats_enabled:
            result = self.calculate(
                pictures,
                preferred,
                width,
                height,
                layout_pics=layout,
                method=method,
                solver_info=solver_info,
            )
            jkcollage._resize_layout_images(pictures)
        else:
            result = None
        return (
            [(picture.x, picture.y, picture.w, picture.h) for picture in layout],
            result,
        )

    def test_full_occupancy_reports_one_hundred_percent(self):
        picture = self.Picture(0, 0, 10, 10)

        stats = self.calculate([picture], [(10, 10)], 10, 10)

        self.assertEqual(stats['packing_efficiency_percent'], 100.0)
        self.assertEqual(stats['wasted_area'], 0)
        self.assertEqual(stats['scale_variation_percent'], 0.0)

    def test_partial_occupancy_reports_area_and_waste(self):
        picture = self.Picture(0, 0, 5, 10)

        stats = self.calculate([picture], [(5, 10)], 10, 10)

        self.assertEqual(stats['image_area'], 50)
        self.assertEqual(stats['occupied_area'], 50)
        self.assertEqual(stats['packing_efficiency_percent'], 50.0)
        self.assertEqual(stats['wasted_area'], 50)
        self.assertEqual(stats['waste_ratio_percent'], 50.0)

    def test_title_area_is_counted_but_excluded_from_image_scales(self):
        image = self.Picture(0, 2, 10, 8)
        title_pic = self.Picture(0, 0, 10, 2)

        stats = self.calculate(
            [image],
            [(10, 8)],
            10,
            10,
            layout_pics=[image, title_pic],
            title_pic=title_pic,
        )

        self.assertEqual(stats['image_count'], 1)
        self.assertEqual(stats['image_area'], 80)
        self.assertEqual(stats['title_area'], 20)
        self.assertEqual(stats['occupied_area'], 100)
        self.assertEqual(stats['scale_variation_percent'], 0.0)

    def test_identical_relative_scales_have_zero_variation(self):
        pictures = [
            self.Picture(0, 0, 5, 5),
            self.Picture(5, 0, 10, 10),
        ]

        stats = self.calculate(
            pictures,
            [(10, 10), (20, 20)],
            15,
            10,
        )

        self.assertEqual(stats['scale_variation_percent'], 0.0)
        self.assertEqual(stats['minimum_relative_scale'], 0.5)
        self.assertEqual(stats['maximum_relative_scale'], 0.5)

    def test_different_relative_scales_use_population_coefficient(self):
        pictures = [
            self.Picture(0, 0, 5, 5),
            self.Picture(5, 0, 10, 10),
        ]

        stats = self.calculate(
            pictures,
            [(10, 10), (10, 10)],
            15,
            10,
        )

        self.assertAlmostEqual(stats['scale_variation_percent'], 100 / 3)
        self.assertEqual(stats['minimum_relative_scale'], 0.5)
        self.assertEqual(stats['maximum_relative_scale'], 1.0)

    def test_mixed_classifications_use_their_own_preferred_areas(self):
        pictures = [
            jkcollage.JK(jkcollage.PIL.Image.new('RGB', (20, 40))),
            jkcollage.JK(jkcollage.PIL.Image.new('RGB', (40, 20))),
            jkcollage.JK(jkcollage.PIL.Image.new('RGB', (30, 30))),
        ]
        preferred, _ = calculate_preferred_sizes(pictures, 120)
        x = 0
        for picture, (width, height) in zip(pictures, preferred):
            picture.x = x
            picture.y = 0
            picture.w = width
            picture.h = height
            x += width

        stats = self.calculate(
            pictures,
            preferred,
            x,
            max(height for _, height in preferred),
        )

        self.assertEqual(stats['scale_variation_percent'], 0.0)
        self.assertEqual(stats['minimum_relative_scale'], 1.0)
        self.assertEqual(stats['maximum_relative_scale'], 1.0)

    def test_invalid_canvas_and_overlapping_or_out_of_bounds_images_fail(self):
        picture = self.Picture(0, 0, 5, 5)
        with self.assertRaisesRegex(ValueError, 'canvas width'):
            self.calculate([picture], [(5, 5)], 0, 5)
        with self.assertRaisesRegex(ValueError, 'canvas height'):
            self.calculate([picture], [(5, 5)], 5, 0)

        overlapping = [picture, self.Picture(4, 0, 5, 5)]
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            self.calculate(overlapping, [(5, 5), (5, 5)], 10, 5)

        outside = self.Picture(6, 0, 5, 5)
        with self.assertRaisesRegex(ValueError, 'outside the canvas'):
            self.calculate([outside], [(5, 5)], 10, 5)

    def test_missing_or_duplicated_images_are_rejected(self):
        picture = self.Picture(0, 0, 5, 5)
        for layout in ([], [picture, picture]):
            with self.subTest(layout=layout):
                with self.assertRaisesRegex(ValueError, 'exactly once'):
                    self.calculate(
                        [picture],
                        [(5, 5)],
                        5,
                        5,
                        layout_pics=layout,
                    )

    def test_all_supported_methods_produce_reportable_geometry(self):
        methods = (
            'BL', 'Grid', 'MaxRects', 'CP-SAT', 'CP-SAT-Flex', 'PuLP', 'BRIC'
        )
        for method in methods:
            with self.subTest(method=method):
                _, stats = self.run_method(method, stats_enabled=True)
                self.assertEqual(stats['method'], method)
                self.assertEqual(stats['image_count'], 2)
                self.assertGreater(stats['canvas_height'], 0)
                report = jkcollage.format_layout_statistics(stats)
                self.assertIn('Packing method: {}'.format(method), report)
                if method != 'BRIC':
                    self.assertEqual(stats['scale_variation_percent'], 0.0)
                if method in ('CP-SAT', 'PuLP'):
                    self.assertIn(
                        stats['solver_info']['solver_status'],
                        ('Optimal', 'Feasible'),
                    )

    def test_stats_mode_preserves_deterministic_layout(self):
        for method in ('BL', 'Grid', 'MaxRects', 'CP-SAT', 'PuLP', 'BRIC'):
            with self.subTest(method=method):
                without_stats, _ = self.run_method(method, False)
                with_stats, _ = self.run_method(method, True)
                self.assertEqual(with_stats, without_stats)

    def test_cp_sat_fallback_is_reported(self):
        from ortools.sat.python import cp_model

        class FakeSolver:
            def __init__(self):
                self.parameters = type('Parameters', (), {})()

            def Solve(self, _model):
                return cp_model.UNKNOWN

            def StatusName(self, _status):
                return 'UNKNOWN'

            def WallTime(self):
                return 2.0

        pictures = [self.make_solver_pictures()[0]]
        norm(pictures, 80, resize=False)
        with mock.patch(
            'ortools.sat.python.cp_model.CpSolver',
            return_value=FakeSolver(),
        ):
            layout, height, solver_info = CP_SAT_method(
                pictures,
                80,
                time_limit=1,
                return_info=True,
            )

        stats = self.calculate(
            pictures,
            [(80, 80)],
            80,
            height,
            layout_pics=layout,
            method='CP-SAT',
            solver_info=solver_info,
        )
        report = jkcollage.format_layout_statistics(stats)
        self.assertIn('Solver status: Unknown (time limit reached)', report)
        self.assertIn('Actual fallback method: MaxRects', report)

    def test_cli_stats_are_opt_in_and_do_not_change_rendered_layout(self):
        with tempfile.TemporaryDirectory() as root:
            source_dir = Path(root) / 'images'
            source_dir.mkdir()
            for index in range(3):
                jkcollage.PIL.Image.new(
                    'RGB', (30 + index, 30), (index * 50, 20, 10)
                ).save(source_dir / 'image{}.jpg'.format(index))

            font = jkcollage.PIL.ImageFont.load_default()

            def run_cli(output_name, enable_stats):
                output_path = Path(root) / output_name
                argv = [
                    str(source_file),
                    '--method',
                    'BRIC',
                    '--width',
                    '61',
                    '--output',
                    str(output_path),
                    str(source_dir),
                ]
                if enable_stats:
                    argv.append('--stats')
                stdout = io.StringIO()
                with mock.patch.object(sys, 'argv', argv):
                    with mock.patch.object(
                        jkcollage.PIL.ImageFont,
                        'truetype',
                        return_value=font,
                    ):
                        with contextlib.redirect_stdout(stdout):
                            runpy.run_path(
                                str(source_file), run_name='__main__'
                            )
                return output_path, stdout.getvalue()

            output_without_stats, default_output = run_cli(
                'without-stats.png', False
            )
            output_with_stats, stats_output = run_cli('with-stats.png', True)

            self.assertNotIn('Layout statistics', default_output)
            self.assertIn('Layout statistics', stats_output)
            with jkcollage.PIL.Image.open(output_without_stats) as first:
                first_pixels = first.copy()
            with jkcollage.PIL.Image.open(output_with_stats) as second:
                self.assertEqual(first_pixels.size, second.size)
                self.assertEqual(first_pixels.tobytes(), second.tobytes())


if __name__ == '__main__':
    unittest.main()
