import contextlib
import io
import math
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from JKcollage import calculate_preferred_sizes, cli, find_image_files, norm
from tests.support import source_file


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
            Image.new('RGB', (10, 10)).save(Path(root) / 'input.jpg')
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
