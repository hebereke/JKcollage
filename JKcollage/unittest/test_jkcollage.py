import contextlib
import io
import importlib.util
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock

source_file = Path(__file__).resolve().parents[1] / 'JKcollage.py'
spec = importlib.util.spec_from_file_location('jkcollage_module', source_file)
if spec is None or spec.loader is None:
    raise ImportError('Could not load JKcollage.py for tests')
jkcollage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jkcollage)

PuLP_method = jkcollage.PuLP_method
MaxRects_method = jkcollage.MaxRects_method
CP_SAT_method = jkcollage.CP_SAT_method
BRIC_method = jkcollage.BRIC_method
BL_method = jkcollage.BL_method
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


class TestNorm(unittest.TestCase):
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
        with mock.patch.object(jkcollage.PIL.ImageFont, 'truetype', return_value=font):
            image = title('Namco Arcade Classics', 'unused-font-path', 24)

        self.assertEqual(image.mode, 'RGB')
        self.assertGreater(image.width, 0)
        self.assertGreater(image.height, 0)

    def test_title_must_fit_the_collage_width(self):
        class TitleImage:
            width = 1302

        with self.assertRaisesRegex(ValueError, '1302 px.*1000 px'):
            validate_title_width(TitleImage(), 1000)

        validate_title_width(TitleImage(), 1302)


class TestPuLPMethod(unittest.TestCase):
    def test_vertical_packing_can_exceed_container_width(self):
        class Picture:
            def __init__(self):
                self.w = 6
                self.h = 6
                self.x = 0
                self.y = 0

        with mock.patch.object(
            jkcollage, 'COIN_CMD', wraps=jkcollage.COIN_CMD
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
            jkcollage, 'COIN_CMD', wraps=jkcollage.COIN_CMD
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


class TestMaxRectsMethod(unittest.TestCase):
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
        for method in ('BL', 'MaxRects', 'CP-SAT', 'PuLP', 'BRIC'):
            with self.subTest(method=method):
                _, stats = self.run_method(method, stats_enabled=True)
                self.assertEqual(stats['method'], method)
                self.assertEqual(stats['image_count'], 2)
                self.assertGreater(stats['canvas_height'], 0)
                if method != 'BRIC':
                    self.assertEqual(stats['scale_variation_percent'], 0.0)
                if method in ('CP-SAT', 'PuLP'):
                    self.assertIn(
                        stats['solver_info']['solver_status'],
                        ('Optimal', 'Feasible'),
                    )

    def test_stats_mode_preserves_deterministic_layout(self):
        for method in ('BL', 'MaxRects', 'CP-SAT', 'PuLP', 'BRIC'):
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
