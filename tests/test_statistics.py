import contextlib
import io
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageFont

from JKcollage import (
    BL_method,
    BRIC_method,
    CP_SAT_Flex_method,
    CP_SAT_method,
    Grid_method,
    JK,
    MaxRects_method,
    PuLP_method,
    calculate_layout_statistics,
    calculate_preferred_sizes,
    format_layout_statistics,
    norm,
)
from JKcollage.rendering import _resize_layout_images
from tests.support import source_file


class TestLayoutStatistics(unittest.TestCase):
    class Picture:
        def __init__(self, x, y, width, height):
            self.x = x
            self.y = y
            self.w = width
            self.h = height

    def calculate(self, pictures, preferred, width, height, **kwargs):
        return calculate_layout_statistics(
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
            JK(Image.new('RGB', (40, 40))),
            JK(Image.new('RGB', (40, 40))),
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
            _resize_layout_images(pictures)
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
            JK(Image.new('RGB', (20, 40))),
            JK(Image.new('RGB', (40, 20))),
            JK(Image.new('RGB', (30, 30))),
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
                report = format_layout_statistics(stats)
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
        report = format_layout_statistics(stats)
        self.assertIn('Solver status: Unknown (time limit reached)', report)
        self.assertIn('Actual fallback method: MaxRects', report)

    def test_cli_stats_are_opt_in_and_do_not_change_rendered_layout(self):
        with tempfile.TemporaryDirectory() as root:
            source_dir = Path(root) / 'images'
            source_dir.mkdir()
            for index in range(3):
                Image.new(
                    'RGB', (30 + index, 30), (index * 50, 20, 10)
                ).save(source_dir / 'image{}.jpg'.format(index))

            font = ImageFont.load_default()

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
                        ImageFont,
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
            with Image.open(output_without_stats) as first:
                first_pixels = first.copy()
            with Image.open(output_with_stats) as second:
                self.assertEqual(first_pixels.size, second.size)
                self.assertEqual(first_pixels.tobytes(), second.tobytes())
