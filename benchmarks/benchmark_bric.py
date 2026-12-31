import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from unittest import mock

from PIL import Image, __version__ as pillow_version


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from JKcollage import BRIC_method, JK, calculate_preferred_sizes
from JKcollage.geometry import validate_layout_geometry
from JKcollage.packing import bric as bric_module


def _source_sizes(distribution, count, seed):
    if distribution == 'identical-squares':
        return [(200, 200)] * count
    if distribution == 'mixed-normalized':
        shapes = ((100, 200), (200, 100), (100, 100))
        return [shapes[index % len(shapes)] for index in range(count)]

    rng = random.Random(seed + count)
    choices = [
        (40, 300), (300, 40), (60, 180), (180, 60),
        (80, 120), (120, 80), (137, 211), (211, 137),
    ]
    return [rng.choice(choices) for _ in range(count)]


def _new_pictures(sizes):
    return [JK(Image.new('RGB', size)) for size in sizes]


def _bric_preferences(pictures, width, keep_aspect):
    pixel_sizes, unit_width = calculate_preferred_sizes(
        pictures, width, keep_aspect=keep_aspect
    )
    return bric_module._bric_preferred(
        pictures, pixel_sizes, unit_width, keep_aspect
    )


def _run_once(sizes, width, seed, shuffle, stagger, keep_aspect):
    pictures = _new_pictures(sizes)
    result, height = BRIC_method(
        pictures,
        width,
        keep_aspect=keep_aspect,
        resample=False,
        shuffle=shuffle,
        seed=seed if shuffle else None,
        stagger=stagger,
    )
    validate_layout_geometry(result, width, height)
    return pictures, result, height


def _measure_candidates(sizes, width, seed, shuffle, stagger, keep_aspect):
    counts = {
        'rank_evaluations': 0,
        'shuffle_layout_evaluations': 0,
    }
    original_rank = bric_module._bric_rank
    original_layout = bric_module._bric_layout
    active_rank = 0

    def count_rank(*args, **kwargs):
        nonlocal active_rank
        counts['rank_evaluations'] += 1
        active_rank += 1
        try:
            return original_rank(*args, **kwargs)
        finally:
            active_rank -= 1

    def count_layout(*args, **kwargs):
        if not active_rank:
            counts['shuffle_layout_evaluations'] += 1
        return original_layout(*args, **kwargs)

    with mock.patch.object(
        bric_module, '_bric_rank', side_effect=count_rank
    ), mock.patch.object(
        bric_module, '_bric_layout', side_effect=count_layout
    ):
        _run_once(sizes, width, seed, shuffle, stagger, keep_aspect)
    return counts


def _layout_metrics(pictures, height, width, keep_aspect):
    preferred = _bric_preferences(pictures, width, keep_aspect)
    preferred_pixels, _ = calculate_preferred_sizes(
        pictures, width, keep_aspect=keep_aspect
    )
    rectangles = {
        index: (picture.x, picture.y, picture.w, picture.h)
        for index, picture in enumerate(pictures)
    }
    scales = [
        (rectangles[index][2] * rectangles[index][3] / (w * h)) ** 0.5
        for index, (w, h, _) in enumerate(preferred)
    ]
    mean_scale = statistics.mean(scales)
    scale_cv = statistics.pstdev(scales) / mean_scale
    preferred_areas, total_preferred_area = bric_module._bric_preferred_areas(
        preferred
    )
    breakdown = bric_module._bric_objective_breakdown(
        rectangles,
        height,
        width,
        preferred,
        0,
        0,
        width,
        preferred_areas,
        total_preferred_area,
    )
    alignment_score = bric_module._bric_alignment(
        rectangles, width, height
    )
    seam_score = bric_module._bric_seams(rectangles, width, height)
    stagger_score = bric_module._bric_stagger_score(
        rectangles,
        width,
        height,
        preferred_pixels,
    )
    return {
        'height': height,
        'scale_cv': scale_cv,
        'worst_scale_deviation_percent': max(
            abs(scale - 1) for scale in scales
        ) * 100,
        'objective_score': breakdown['score'],
        'objective_components': breakdown['components'],
        'weighted_objective_components': breakdown['weighted_components'],
        'alignment_score': alignment_score,
        'seam_score': seam_score,
        'stagger_score': stagger_score,
    }


def benchmark_case(
    distribution, count, width, seed, repeats, mode, keep_aspect
):
    sizes = _source_sizes(distribution, count, seed)
    shuffle = mode != 'plain'
    stagger = mode == 'stagger'
    elapsed = []
    final_layout = None
    for _ in range(repeats):
        pictures = _new_pictures(sizes)
        started = time.perf_counter()
        result, height = BRIC_method(
            pictures,
            width,
            keep_aspect=keep_aspect,
            resample=False,
            shuffle=shuffle,
            seed=seed if shuffle else None,
            stagger=stagger,
        )
        elapsed.append(time.perf_counter() - started)
        validate_layout_geometry(result, width, height)
        final_layout = pictures, height

    pictures, height = final_layout
    metrics = _layout_metrics(pictures, height, width, keep_aspect)
    metrics.update(
        {
            'distribution': distribution,
            'image_count': count,
            'keep_aspect': keep_aspect,
            'mode': mode,
            'median_layout_seconds': statistics.median(elapsed),
            'candidate_counts': _measure_candidates(
                sizes, width, seed, shuffle, stagger, keep_aspect
            ),
        }
    )
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Opt-in deterministic BRIC layout benchmark'
    )
    parser.add_argument(
        '--sizes',
        default='50,100,250,500',
        help='comma-separated image counts (default: 50,100,250,500)',
    )
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--width', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=41291)
    args = parser.parse_args(argv)
    sizes = [int(value) for value in args.sizes.split(',')]
    if not sizes or any(value < 1 for value in sizes):
        parser.error('--sizes must contain positive image counts')
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.width < 1:
        parser.error('--width must be positive')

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
                    'BRIC_method only; excludes Pillow image construction, '
                    'geometry validation and candidate-count instrumentation'
                ),
                'candidate_count_definition': (
                    'rank evaluations include valid and invalid scored '
                    'trees; shuffle layout evaluations count valid and '
                    'invalid whole-tree/subtree candidates but exclude '
                    'refinement attempts skipped before layout'
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    for count in sizes:
        for distribution in (
            'identical-squares',
            'mixed-normalized',
            'varied-aspect-ratios',
        ):
            for mode in ('plain', 'shuffle', 'stagger'):
                for keep_aspect in (False, True):
                    record = benchmark_case(
                        distribution,
                        count,
                        args.width,
                        args.seed,
                        args.repeats,
                        mode,
                        keep_aspect,
                    )
                    print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
