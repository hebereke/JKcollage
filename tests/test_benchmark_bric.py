import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

from benchmarks import benchmark_bric
from benchmarks import compare_bric_search
from JKcollage import BRIC_method, calculate_preferred_sizes
from JKcollage.packing import bric as bric_module


class TestBricBenchmark(unittest.TestCase):
    def test_preferred_dimensions_match_production_for_both_aspect_modes(self):
        sizes = [(137, 211), (211, 137), (100, 100), (100, 80)]
        for keep_aspect in (False, True):
            with self.subTest(keep_aspect=keep_aspect):
                pictures = benchmark_bric._new_pictures(sizes)
                pixel_sizes, unit_width = calculate_preferred_sizes(
                    pictures, 1000, keep_aspect=keep_aspect
                )
                expected = bric_module._bric_preferred(
                    pictures,
                    pixel_sizes,
                    unit_width,
                    keep_aspect,
                )

                self.assertEqual(
                    benchmark_bric._bric_preferences(
                        pictures, 1000, keep_aspect
                    ),
                    expected,
                )
                if not keep_aspect:
                    self.assertEqual(
                        [(w, h) for w, h, _ in expected],
                        pixel_sizes,
                    )
                layout, height = BRIC_method(
                    pictures,
                    1000,
                    keep_aspect=keep_aspect,
                    resample=False,
                )
                self.assertEqual(
                    [id(picture) for picture in layout],
                    [id(picture) for picture in pictures],
                )
                metrics = benchmark_bric._layout_metrics(
                    pictures, height, 1000, keep_aspect
                )
                rectangles = {
                    index: (picture.x, picture.y, picture.w, picture.h)
                    for index, picture in enumerate(pictures)
                }
                self.assertEqual(
                    metrics['alignment_score'],
                    bric_module._bric_alignment(rectangles, 1000, height),
                )
                self.assertEqual(
                    metrics['seam_score'],
                    bric_module._bric_seams(rectangles, 1000, height),
                )
                self.assertEqual(
                    metrics['stagger_score'],
                    bric_module._bric_stagger_score(
                        rectangles, 1000, height, pixel_sizes
                    ),
                )

    def test_timing_excludes_image_creation_and_geometry_validation(self):
        events = []
        clock_values = iter((4.0, 9.0))
        pictures = [SimpleNamespace(x=0, y=0, w=1, h=1)]

        def create_pictures(_sizes):
            events.append('construct')
            return pictures

        def clock():
            events.append('clock')
            return next(clock_values)

        def pack(_pictures, _width, **_options):
            events.append('bric')
            return pictures, 7

        def validate(_layout, _width, _height):
            events.append('validate')

        with mock.patch.object(
            benchmark_bric, '_source_sizes', return_value=[(1, 1)]
        ), mock.patch.object(
            benchmark_bric, '_new_pictures', side_effect=create_pictures
        ), mock.patch.object(
            benchmark_bric.time, 'perf_counter', side_effect=clock
        ), mock.patch.object(
            benchmark_bric, 'BRIC_method', side_effect=pack
        ), mock.patch.object(
            benchmark_bric, 'validate_layout_geometry', side_effect=validate
        ), mock.patch.object(
            benchmark_bric, '_layout_metrics', return_value={}
        ), mock.patch.object(
            benchmark_bric, '_measure_candidates', return_value={}
        ), contextlib.redirect_stdout(io.StringIO()):
            result = benchmark_bric.benchmark_case(
                'identical-squares',
                1,
                1000,
                1,
                1,
                'plain',
                False,
            )

        self.assertEqual(
            events,
            ['construct', 'clock', 'bric', 'clock', 'validate'],
        )
        self.assertEqual(result['median_layout_seconds'], 5.0)
        self.assertFalse(result['keep_aspect'])

    def test_benchmark_matrix_includes_default_and_keep_aspect_cases(self):
        with mock.patch.object(
            benchmark_bric, 'benchmark_case', return_value={}
        ) as benchmark_case, contextlib.redirect_stdout(io.StringIO()):
            benchmark_bric.main(['--sizes', '1', '--repeats', '1'])

        self.assertEqual(benchmark_case.call_count, 18)
        aspect_modes = {
            call.args[6] for call in benchmark_case.call_args_list
        }
        self.assertEqual(aspect_modes, {False, True})

    def test_search_strategies_retain_baseline_and_match_production(self):
        width = 1000
        sizes = compare_bric_search.PHASE_2_FIXTURE
        strategy_by_name = dict(compare_bric_search.STRATEGIES)
        baseline = compare_bric_search._run_search(
            sizes, width, True, strategy_by_name['Baseline']
        )

        production_pictures = benchmark_bric._new_pictures(sizes)
        production_layout, production_height = bric_module.BRIC_method(
            production_pictures,
            width,
            keep_aspect=True,
            resample=False,
        )
        self.assertEqual(
            [id(p) for p in production_layout],
            [id(p) for p in production_pictures],
        )
        self.assertEqual(
            baseline['geometry'],
            [(p.x, p.y, p.w, p.h) for p in production_pictures],
        )
        self.assertEqual(baseline['height'], production_height)

        for name in ('Deep 4', 'Deep 8', 'Selective 3', 'Selective 5'):
            with self.subTest(strategy=name):
                result = compare_bric_search._run_search(
                    sizes, width, True, strategy_by_name[name]
                )
                self.assertLessEqual(
                    result['metrics']['objective_score'],
                    baseline['metrics']['objective_score'],
                )

if __name__ == '__main__':
    unittest.main()
