import importlib.util
import os
from pathlib import Path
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


if __name__ == '__main__':
    unittest.main()
