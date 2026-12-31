import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from unittest import mock

from PIL import __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_bric
from JKcollage import calculate_preferred_sizes
from JKcollage.geometry import validate_layout_geometry
from JKcollage.packing import bric as bric_module


PHASE_2_FIXTURE = [
    (100, 80), (100, 80), (100, 80), (40, 100),
    (100, 80), (40, 100), (100, 100), (100, 50),
    (40, 100), (100, 80), (40, 100), (100, 100),
]

STRATEGIES = (
    ('Baseline', {'initial_passes': 2}),
    ('Deep 4', {'initial_passes': 4}),
    ('Deep 8', {'initial_passes': 8}),
    (
        'Selective 3',
        {
            'initial_passes': 2,
            'refinement_passes': 6,
            'refine_top_k': 3,
        },
    ),
    (
        'Selective 5',
        {
            'initial_passes': 2,
            'refinement_passes': 6,
            'refine_top_k': 5,
        },
    ),
)


def _search_inputs(sizes, width, keep_aspect):
    pictures = benchmark_bric._new_pictures(sizes)
    preferred_pixels, unit_width = calculate_preferred_sizes(
        pictures, width, keep_aspect=keep_aspect
    )
    preferred = bric_module._bric_preferred(
        pictures, preferred_pixels, unit_width, keep_aspect
    )
    ratios, orders = bric_module._bric_orders(preferred)
    preferred_areas, total_preferred_area = (
        bric_module._bric_preferred_areas(preferred)
    )
    return (
        pictures,
        preferred,
        ratios,
        orders,
        preferred_areas,
        total_preferred_area,
    )


def _run_search(sizes, width, keep_aspect, strategy):
    (
        pictures,
        preferred,
        ratios,
        orders,
        preferred_areas,
        total_preferred_area,
    ) = _search_inputs(sizes, width, keep_aspect)
    started = time.perf_counter()
    search_root, rank, rectangles = bric_module._bric_search(
        orders,
        ratios,
        preferred,
        width,
        width,
        0,
        0,
        width,
        preferred_areas,
        total_preferred_area,
        **strategy,
    )
    elapsed = time.perf_counter() - started
    if search_root is None or rectangles is None:
        raise ValueError('BRIC search found no positive-pixel layout')

    height = rank[1]
    for index, picture in enumerate(pictures):
        x, y, image_width, image_height = rectangles[index]
        picture.x = int(x)
        picture.y = int(y)
        picture.w = int(image_width)
        picture.h = int(image_height)
    validate_layout_geometry(pictures, width, height)

    metrics = benchmark_bric._layout_metrics(
        pictures, height, width, keep_aspect
    )
    if metrics['objective_score'] != rank[0]:
        raise AssertionError('reported objective does not match BRIC rank')
    return {
        'elapsed_seconds': elapsed,
        'height': height,
        'geometry': [
            (picture.x, picture.y, picture.w, picture.h)
            for picture in pictures
        ],
        'metrics': metrics,
    }


def _measure_candidates(sizes, width, keep_aspect, strategy):
    count = 0
    original_rank = bric_module._bric_rank

    def count_rank(*args, **kwargs):
        nonlocal count
        count += 1
        return original_rank(*args, **kwargs)

    with mock.patch.object(
        bric_module, '_bric_rank', side_effect=count_rank
    ):
        _run_search(sizes, width, keep_aspect, strategy)
    return count


def _case_records(seed, counts):
    yield 'phase2-12-image-fixture', PHASE_2_FIXTURE, True
    for count in counts:
        for distribution in (
            'identical-squares',
            'mixed-normalized',
            'varied-aspect-ratios',
        ):
            sizes = benchmark_bric._source_sizes(distribution, count, seed)
            for keep_aspect in (False, True):
                name = '{}-{}'.format(distribution, count)
                if not keep_aspect:
                    name += '-default-aspect'
                else:
                    name += '-keep-aspect'
                yield name, sizes, keep_aspect


def compare_case(name, sizes, width, keep_aspect, repeats):
    for strategy_name, strategy in STRATEGIES:
        runs = [
            _run_search(sizes, width, keep_aspect, strategy)
            for _ in range(repeats)
        ]
        geometry = runs[0]['geometry']
        if any(run['geometry'] != geometry for run in runs[1:]):
            raise AssertionError(
                'strategy produced nondeterministic geometry: {}'.format(
                    strategy_name
                )
            )
        metrics = runs[-1]['metrics']
        record = dict(metrics)
        record.update(
            {
                'case': name,
                'image_count': len(sizes),
                'keep_aspect': keep_aspect,
                'strategy': strategy_name,
                'median_search_seconds': statistics.median(
                    run['elapsed_seconds'] for run in runs
                ),
                'candidate_evaluations': _measure_candidates(
                    sizes, width, keep_aspect, strategy
                ),
            }
        )
        yield record


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Experimental deterministic BRIC search comparison'
    )
    parser.add_argument('--counts', default='25,50,100')
    parser.add_argument('--width', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=41291)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args(argv)
    counts = [int(value) for value in args.counts.split(',')]
    if not counts or any(value < 1 for value in counts):
        parser.error('--counts must contain positive image counts')
    if args.width < 1:
        parser.error('--width must be positive')
    if args.repeats < 1:
        parser.error('--repeats must be positive')

    print(
        json.dumps(
            {
                'environment': {
                    'python': platform.python_version(),
                    'platform': platform.platform(),
                    'pillow': pillow_version,
                },
                'width': args.width,
                'seed': args.seed,
                'repeats': args.repeats,
                'timing_scope': (
                    '_bric_search only; excludes preference/setup work, '
                    'Pillow image construction, validation and candidate '
                    'count instrumentation'
                ),
                'strategy_definitions': {
                    'Baseline': 'two improvement passes per initial tree',
                    'Deep 4': 'up to four passes per initial tree',
                    'Deep 8': 'up to eight passes per initial tree',
                    'Selective 3': (
                        'two passes per initial tree, then up to six more '
                        'passes for the best three valid initial trees'
                    ),
                    'Selective 5': (
                        'two passes per initial tree, then up to six more '
                        'passes for the best five valid initial trees'
                    ),
                },
                'candidate_count_definition': (
                    'all _bric_rank calls, including initial tree ranks, '
                    'valid and invalid neighbor candidates, and reranks'
                ),
                'early_termination': (
                    'each local descent stops at convergence; every '
                    'strategy stops globally on a zero objective'
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    for case_name, sizes, keep_aspect in _case_records(args.seed, counts):
        for record in compare_case(
            case_name,
            sizes,
            args.width,
            keep_aspect,
            args.repeats,
        ):
            print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
