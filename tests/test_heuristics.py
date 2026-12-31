import contextlib
import io
import math
import random
import runpy
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image, ImageFont

from JKcollage import (
    BL_method,
    BRIC_method,
    Grid_method,
    JK,
    MaxRects_method,
    calculate_layout_statistics,
    calculate_preferred_sizes,
    frame_label_font_size,
    norm,
    validate_layout_geometry,
)
from JKcollage.packing import bric as bric_module
from JKcollage.packing.bric import (
    _BRIC_OBJECTIVE_WEIGHTS,
    _BRIC_SHUFFLE_ATTEMPTS,
    _BRIC_STAGGER_REFINEMENT_ATTEMPTS,
    _bric_alignment,
    _bric_build_tree,
    _bric_max_scale_error,
    _bric_objective_breakdown,
    _bric_preferred_areas,
    _bric_score,
    _bric_seams,
    _bric_shuffle_layout,
)
from tests.support import source_file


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
        validate_layout_geometry(result, width, height)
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

    def test_arbitrary_sizes_center_rows_and_keep_input_order(self):
        # Breaking before the second image saves five pixels over greedy rows.
        pictures = self.pack([(8, 4), (4, 10), (7, 9)], 18, 14)
        self.assertEqual([(p.x, p.y) for p in pictures], [(5, 0), (3, 4), (7, 4)])

    def test_equal_height_keeps_common_cells(self):
        pictures = self.pack([(8, 10), (4, 6), (7, 10)], 18, 20)
        self.assertEqual([(p.x, p.y) for p in pictures], [(1, 0), (11, 2), (1, 10)])

    def test_balanced_row_margins_and_vertical_centering(self):
        pics = self.pack([(6, 8), (3, 4), (3, 8), (6, 8), (2, 8)], 12, 16)
        self.assertEqual([(p.x, p.y) for p in pics],
                         [(1, 0), (7, 2), (0, 8), (3, 8), (9, 8)])

    def test_avoid_extreme_landscape_canvas(self):
        self.pack([(60, 20), (40, 20)], 100, 40)

    def test_mixed_sizes_without_title(self):
        sizes = [(80, 113)] * 24 + [(87, 113)] * 5 + [(113, 80)] * 7
        self.pack(sizes, 800, 419)

    def test_mixed_aspect_ratios_with_title(self):
        sizes = [
            (1608, 2282), (1805, 1280), (1192, 850), (850, 1195),
            (1800, 1274), (1280, 1813), (1280, 1833), (1280, 1797),
            (1280, 1797), (1200, 1696), (1280, 1787), (836, 1200),
            (850, 1099), (1699, 1198), (1280, 1799), (1280, 902),
            (1206, 850), (1280, 1648), (838, 1097), (1280, 1799),
            (2316, 3250), (1280, 1651), (1024, 1441), (1195, 850),
            (1280, 1651), (1280, 1801), (1280, 1803), (1280, 1799),
            (1096, 1419), (1280, 1806), (1280, 1794), (1280, 1800),
            (850, 1210), (850, 1113), (1280, 1808), (1280, 1802),
        ]
        for width, height in [(800, 680), (1000, 850)]:
            title = SimpleNamespace(w=760, h=30)
            preferred, _ = calculate_preferred_sizes(
                [JK(Image.new('1', size)) for size in sizes], width,
                keep_aspect=True, reserved_area=760 * 30,
            )
            pics = self.pack(preferred, width, height, title)
            self.assertEqual((title.x, title.y), ((width - 760) // 2, 0))
            stats = calculate_layout_statistics(
                pics, pics + [title], preferred, width, height, 'Grid', 0, title,
            )
            self.assertEqual(stats['scale_variation_percent'], 0)

    def test_ordered_rows_are_repeatable_and_never_taller(self):
        rng = random.Random(7711)
        for count in (1, 3, 9, 37):
            for mode in ('portrait', 'landscape', 'square', 'mixed'):
                sizes = []
                for _ in range(count):
                    a, b = rng.randint(1, 9), rng.randint(11, 19)
                    shapes = {
                        'portrait': (a, b), 'landscape': (b, a), 'square': (a, a),
                        'mixed': rng.choice([(a, b), (b, a)]),
                    }
                    sizes.append(shapes[mode])
                for width in (max(w for w, h in sizes), 53):
                    cols = width // max(w for w, h in sizes)
                    bound = math.ceil(count / cols) * max(h for w, h in sizes)
                    pics = [SimpleNamespace(w=w, h=h) for w, h in sizes]
                    _, height = Grid_method(pics, width)
                    self.assertLessEqual(height, bound)
                    repeat = self.pack(sizes, width, height)
                    self.assertEqual(pics, repeat)

    def test_invalid_dimensions_are_rejected(self):
        for sizes, width in [([], 10), ([(4, 4)], 0), ([(0, 2)], 10), ([(11, 2)], 10)]:
            with self.subTest(sizes=sizes, width=width), self.assertRaises(ValueError):
                Grid_method([SimpleNamespace(w=w, h=h) for w, h in sizes], width)

    def test_grid_cli_with_and_without_statistics(self):
        self.check_cli([(10, 20), (20, 10)] * 2, [], 140)
        self.check_cli([(10, 16)] * 3 + [(16, 10)], ['--keep_aspect'], 81)

    def check_cli(self, sizes, extra_args, height):
        with tempfile.TemporaryDirectory() as root:
            for index, size in enumerate(sizes):
                Image.new('RGB', size, (index * 50, 0, 200)).save(
                    Path(root) / f'{index}.jpg'
                )
            output = Path(root) / 'grid.png'
            args = [str(source_file), '--method', 'Grid', '--width', '100',
                    '--output', str(output), root] + extra_args
            font = ImageFont.load_default()
            images = []
            for options in ([], ['--stats']):
                stdout = io.StringIO()
                with mock.patch.object(sys, 'argv', args + options), \
                        mock.patch.object(ImageFont, 'truetype', return_value=font), \
                        contextlib.redirect_stdout(stdout):
                    runpy.run_path(str(source_file), run_name='__main__')
                with Image.open(output) as image:
                    self.assertEqual(image.size, (100, height))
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
        validate_layout_geometry(result, 1000, height)

    def test_narrower_first_breaks_equal_height_ties_on_shelves(self):
        sizes = [(2, 2), (4, 3), (6, 4), (5, 3)]
        pictures = [SimpleNamespace(w=w, h=h) for w, h in sizes]

        result, height = MaxRects_method(pictures, 10)

        self.assertEqual(height, 7)
        validate_layout_geometry(result, 10, height)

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


class TestBricMethod(unittest.TestCase):
    def make_picture(self, size):
        source = Image.new('RGB', size, 'blue')
        return JK(source)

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
        self.assertCountEqual(
            [id(picture) for picture in result],
            [id(picture) for picture in expected],
        )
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
                stats = calculate_layout_statistics(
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

    def test_bric_reuse_preserves_source_based_preferred_sizes(self):
        pictures = [
            self.make_picture((137, 211)),
            self.make_picture((211, 137)),
        ]

        preferred_before, _ = calculate_preferred_sizes(
            pictures, 997, keep_aspect=True
        )
        BRIC_method(
            pictures,
            997,
            keep_aspect=True,
            shuffle=True,
            seed=1,
            resample=False,
        )
        preferred_after, _ = calculate_preferred_sizes(
            pictures, 997, keep_aspect=True
        )

        self.assertEqual(preferred_before, [(457, 704), (704, 457)])
        self.assertEqual(preferred_after, preferred_before)
        self.assertEqual(
            [(p.x, p.y, p.w, p.h) for p in pictures],
            [(0, 0, 296, 455), (296, 0, 701, 455)],
        )

    def test_reused_pictures_match_fresh_bric_layouts(self):
        sizes = [(137, 211), (211, 137), (100, 100), (79, 143)]
        modes = (
            (False, False, False),
            (False, True, False),
            (False, True, True),
            (True, False, False),
            (True, True, False),
            (True, True, True),
        )
        for keep_aspect, shuffle, stagger in modes:
            for resample in (False, True):
                with self.subTest(
                    keep_aspect=keep_aspect,
                    shuffle=shuffle,
                    stagger=stagger,
                    resample=resample,
                ):
                    options = {
                        'keep_aspect': keep_aspect,
                        'shuffle': shuffle,
                        'stagger': stagger,
                        'seed': 1 if shuffle else None,
                        'resample': resample,
                    }
                    fresh = [self.make_picture(size) for size in sizes]
                    reused = [self.make_picture(size) for size in sizes]
                    original_bytes = [
                        p.orig_p.tobytes() for p in reused
                    ]
                    preferred_before_norm, _ = calculate_preferred_sizes(
                        reused, 997, keep_aspect=keep_aspect
                    )
                    norm(
                        reused,
                        701,
                        keep_aspect=keep_aspect,
                        resize=True,
                    )

                    fresh_layout, fresh_height = BRIC_method(
                        fresh, 997, **options
                    )
                    reused_layout, reused_height = BRIC_method(
                        reused, 997, **options
                    )

                    self.assertEqual(reused_height, fresh_height)
                    self.assertEqual(
                        [(p.x, p.y, p.w, p.h) for p in reused],
                        [(p.x, p.y, p.w, p.h) for p in fresh],
                    )
                    self.assertEqual(
                        calculate_preferred_sizes(
                            reused, 997, keep_aspect=keep_aspect
                        ),
                        calculate_preferred_sizes(
                            fresh, 997, keep_aspect=keep_aspect
                        ),
                    )
                    self.assertEqual(
                        calculate_preferred_sizes(
                            reused, 997, keep_aspect=keep_aspect
                        )[0],
                        preferred_before_norm,
                    )
                    self.assertEqual(
                        calculate_layout_statistics(
                            reused, reused_layout,
                            calculate_preferred_sizes(
                                reused, 997, keep_aspect=keep_aspect
                            )[0],
                            997, reused_height, 'BRIC', 0,
                        ),
                        calculate_layout_statistics(
                            fresh, fresh_layout,
                            calculate_preferred_sizes(
                                fresh, 997, keep_aspect=keep_aspect
                            )[0],
                            997, fresh_height, 'BRIC', 0,
                        ),
                    )
                    self.assertEqual(
                        [p.orig_p.tobytes() for p in reused],
                        original_bytes,
                    )
                    self.assertEqual(
                        [p.orig_p.size for p in reused], sizes
                    )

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

        def layout(seed=None, stagger=False):
            pictures = [self.make_picture(size) for size in sizes]
            title_pic = self.make_picture((760, 30))
            result, height = BRIC_method(
                pictures, 800, keep_aspect=True, title_pic=title_pic,
                shuffle=seed is not None or stagger, seed=seed, stagger=stagger,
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

        state = random.getstate()
        new_height, refined = layout(1, True)
        self.assertEqual((new_height, refined), layout(1, True))
        self.assertEqual(state, random.getstate())
        self.assertLess(
            _bric_seams(refined, 800, new_height),
            _bric_seams(shuffled, 800, height),
        )
        self.assertLessEqual(abs(new_height - old_height), old_height * 0.03)
        for i, rect in original.items():
            for axis in (2, 3):
                self.assertLessEqual(abs(refined[i][axis] - rect[axis]), rect[axis] * 0.08)

    def test_seams_reward_visible_offsets_at_either_resolution(self):
        def penalty(offset, scale=1):
            rects = [(0, 0, 100, 100), (100, 0, 100, 100),
                     (0, 100, 100 + offset, 100), (100 + offset, 100, 100 - offset, 100)]
            return _bric_seams(
                {i: tuple(v * scale for v in r) for i, r in enumerate(rects)},
                200 * scale, 200 * scale,
            )
        self.assertGreater(penalty(0), penalty(2))
        self.assertGreater(penalty(2), penalty(15))
        self.assertEqual(penalty(2), penalty(2, 5))

    def test_stagger_preserves_aspect_and_perfect_grids(self):
        for sizes in ([(40, 40)] * 16, [(40, 80)], [(40, 81), (87, 40)],
                      [(40, 80 + i) for i in range(9)],
                      [(80 + i, 40) for i in range(9)]):
            pictures = [self.make_picture(size) for size in sizes]
            result, height = BRIC_method(
                pictures, 800, keep_aspect=True, shuffle=True, stagger=True, seed=1,
            )
            self.assert_valid_layout(pictures, result, 800, height)
            for p in pictures:
                self.assertLessEqual(abs(p.w * p.orig_h - p.h * p.orig_w),
                                     2 * max(p.orig_w, p.orig_h))
            if len(sizes) == 16:
                self.assertEqual([(p.x, p.y, p.w, p.h) for p in pictures],
                                 [(x, y, 200, 200) for y in range(0, 800, 200)
                                  for x in range(0, 800, 200)])

    def test_stagger_cli_requires_shuffle_and_stats_preserve_pixels(self):
        from JKcollage.cli import main

        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / 'input'
            folder.mkdir()
            for i in range(10):
                Image.new('RGB', (40, 50 + i), (20 * i, 0, 80)).save(folder / f'{i}.jpg')
            output = Path(root) / 'result.png'
            args = [str(folder), '--method', 'BRIC', '--bric_stagger',
                    '--width', '400', '--output', str(output), '--keep_aspect']
            with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                main(args)
            self.assertIn('--bric_stagger requires', errors.getvalue())
            args.extend(['--bric_shuffle', '--seed', '1'])
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                ImageFont, 'truetype', return_value=ImageFont.load_default()
            ):
                main(args)
                first = output.read_bytes()
                output.unlink()
                main(args + ['--stats'])
                self.assertEqual(first, output.read_bytes())

    def test_identical_ordered_inputs_have_deterministic_layouts(self):
        sizes = [(100, 200), (200, 100), (100, 100), (120, 240), (240, 120)]
        first, _, first_height, _ = self.pack(sizes, 997)
        second, _, second_height, _ = self.pack(sizes, 997)

        self.assertEqual(first_height, second_height)
        self.assertEqual(
            [(p.x, p.y, p.w, p.h) for p in first],
            [(p.x, p.y, p.w, p.h) for p in second],
        )

    def test_objective_breakdown_preserves_existing_score(self):
        preferred = [(100.0, 100.0, 1.0)] * 4
        root = _bric_build_tree(
            [0, 1, 2, 3],
            [1.0] * 4,
            random.Random(123),
        )
        areas, total_area = _bric_preferred_areas(preferred)
        scored = _bric_score(
            root, 200, preferred, 0, 0, 200, areas, total_area
        )
        _, photo_height, rectangles = scored
        breakdown = _bric_objective_breakdown(
            rectangles,
            photo_height,
            200,
            preferred,
            0,
            0,
            200,
            areas,
            total_area,
        )

        self.assertEqual(scored[0], 0.720679520877302)
        self.assertEqual(scored[0], breakdown['score'])
        self.assertEqual(
            set(breakdown['components']),
            set(_BRIC_OBJECTIVE_WEIGHTS),
        )
        self.assertAlmostEqual(
            sum(breakdown['weighted_components'].values()),
            scored[0],
            places=15,
        )
        self.assertEqual(areas, (10000.0,) * 4)
        self.assertEqual(total_area, 40000.0)

    def test_shuffle_search_attempt_phase_boundaries(self):
        root = _bric_build_tree(
            [0, 1, 2, 3], [1.0] * 4, random.Random(5)
        )
        rectangles = {
            0: (0, 0, 1, 1),
            1: (1, 0, 1, 1),
            2: (0, 1, 1, 1),
            3: (1, 1, 1, 1),
        }
        preferred = [(1.0, 1.0)] * 4
        self.assertEqual(_BRIC_SHUFFLE_ATTEMPTS, 32)
        self.assertEqual(_BRIC_STAGGER_REFINEMENT_ATTEMPTS, 64)

        for expected_attempts, stagger_preferred in (
            (_BRIC_SHUFFLE_ATTEMPTS, None),
            (
                _BRIC_SHUFFLE_ATTEMPTS
                + _BRIC_STAGGER_REFINEMENT_ATTEMPTS,
                preferred,
            ),
        ):
            with self.subTest(stagger=stagger_preferred is not None):
                with mock.patch.object(
                    bric_module, '_bric_layout', return_value=None
                ), mock.patch.object(
                    bric_module, '_bric_rearrange', return_value=root
                ) as rearrange:
                    _bric_shuffle_layout(
                        root,
                        2,
                        2,
                        rectangles,
                        1,
                        stagger_preferred,
                    )
                self.assertEqual(rearrange.call_count, expected_attempts)

    def test_seeded_randomized_layouts_are_valid_and_repeatable(self):
        seed = 731_927
        rng = random.Random(seed)
        catalog = [
            (20, 20), (20, 40), (40, 20), (31, 47), (47, 31),
            (7, 53), (53, 7), (137, 211), (211, 137),
        ]
        cases = [
            (
                [(10, 20), (20, 10), (10, 10)],
                11,
                0.0,
                False,
                False,
                False,
                None,
            )
        ]
        for case_index in range(10):
            sizes = [
                rng.choice(catalog)
                for _ in range(rng.randint(2, 8))
            ]
            width = rng.choice((97, 127, 997))
            title_size = (
                (width - 13, 3 + case_index % 5)
                if case_index in (0, 4, 8)
                else None
            )
            shuffle = case_index % 3 != 0
            cases.append(
                (
                    sizes,
                    width,
                    (0.0, 0.1, 0.35, 0.5)[case_index % 4],
                    bool(case_index % 2),
                    shuffle,
                    case_index % 4 == 3 and shuffle,
                    title_size,
                )
            )

        global_random_state = random.getstate()
        for case_index, (
            sizes,
            width,
            area_tol,
            keep_aspect,
            shuffle,
            stagger,
            title_size,
        ) in enumerate(cases):
            with self.subTest(
                seed=seed,
                dimensions=sizes,
                width=width,
                area_tol=area_tol,
                keep_aspect=keep_aspect,
                shuffle=shuffle,
                stagger=stagger,
                title=title_size,
            ):
                options = {
                    'area_tol': area_tol,
                    'keep_aspect': keep_aspect,
                    'shuffle': shuffle,
                    'stagger': stagger,
                    'seed': seed + case_index if shuffle else None,
                }
                runs = []
                for _ in range(2):
                    pictures = [self.make_picture(size) for size in sizes]
                    title_pic = (
                        self.make_picture(title_size)
                        if title_size is not None
                        else None
                    )
                    preferred, _ = calculate_preferred_sizes(
                        pictures,
                        width,
                        area_tol=area_tol,
                        keep_aspect=keep_aspect,
                        reserved_area=(
                            title_size[0] * title_size[1]
                            if title_size is not None else 0
                        ),
                    )
                    result, height = BRIC_method(
                        pictures,
                        width,
                        title_pic=title_pic,
                        **options,
                    )
                    self.assert_valid_layout(
                        pictures, result, width, height, title_pic
                    )
                    if title_pic is not None:
                        self.assertEqual(
                            (title_pic.x, title_pic.y),
                            ((width - title_pic.w) // 2, 0),
                        )
                        self.assertTrue(
                            all(picture.y >= title_pic.h for picture in pictures)
                        )
                    stats = calculate_layout_statistics(
                        pictures,
                        result,
                        preferred,
                        width,
                        height,
                        'BRIC',
                        0,
                        title_pic,
                    )
                    runs.append(
                        (
                            height,
                            [(p.x, p.y, p.w, p.h) for p in pictures],
                            stats,
                        )
                    )
                self.assertEqual(runs[0], runs[1])
        self.assertEqual(random.getstate(), global_random_state)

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
        self.assertEqual(frame_label_font_size(1), 1)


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
