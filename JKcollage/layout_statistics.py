import math

from .geometry import validate_layout_geometry


def calculate_layout_statistics(
    image_pics,
    layout_pics,
    preferred_sizes,
    width,
    height,
    method,
    elapsed_seconds,
    title_pic=None,
    solver_info=None,
):
    expected_pics = list(image_pics)
    if title_pic is not None:
        expected_pics.append(title_pic)
    if (
        len(layout_pics) != len(expected_pics)
        or {id(picture) for picture in layout_pics}
        != {id(picture) for picture in expected_pics}
    ):
        raise ValueError('layout does not contain each input image exactly once')
    validate_layout_geometry(layout_pics, width, height)
    if len(preferred_sizes) != len(image_pics):
        raise ValueError('preferred sizes do not match the CD jacket images')
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError('layout calculation time must be finite and non-negative')

    relative_scales = []
    image_area = 0
    for picture, (preferred_width, preferred_height) in zip(
        image_pics, preferred_sizes
    ):
        if preferred_width <= 0 or preferred_height <= 0:
            raise ValueError('preferred image dimensions must be positive')
        image_area += picture.w * picture.h
        preferred_area = preferred_width * preferred_height
        relative_scales.append(
            math.sqrt(picture.w * picture.h / preferred_area)
        )

    title_area = (
        title_pic.w * title_pic.h
        if title_pic is not None
        else 0
    )
    canvas_area = width * height
    occupied_area = image_area + title_area
    wasted_area = canvas_area - occupied_area
    if wasted_area < 0:
        raise ValueError('occupied layout area exceeds the canvas area')

    if relative_scales:
        mean_scale = sum(relative_scales) / len(relative_scales)
        variance = sum(
            (scale - mean_scale) ** 2 for scale in relative_scales
        ) / len(relative_scales)
        scale_variation = (
            math.sqrt(variance) / mean_scale * 100.0
            if mean_scale > 0
            else 0.0
        )
        minimum_scale = min(relative_scales)
        maximum_scale = max(relative_scales)
    else:
        scale_variation = 0.0
        minimum_scale = None
        maximum_scale = None

    return {
        'method': method,
        'image_count': len(image_pics),
        'canvas_width': width,
        'canvas_height': height,
        'canvas_area': canvas_area,
        'image_area': image_area,
        'title_area': title_area,
        'occupied_area': occupied_area,
        'packing_efficiency_percent': occupied_area / canvas_area * 100.0,
        'wasted_area': wasted_area,
        'waste_ratio_percent': wasted_area / canvas_area * 100.0,
        'scale_variation_percent': scale_variation,
        'minimum_relative_scale': minimum_scale,
        'maximum_relative_scale': maximum_scale,
        'elapsed_seconds': elapsed_seconds,
        'solver_info': dict(solver_info) if solver_info is not None else None,
    }


def format_layout_statistics(stats):
    lines = [
        'Layout statistics',
        'Packing method: {}'.format(stats['method']),
        'Number of CD jacket images: {}'.format(stats['image_count']),
        'Canvas: {} x {} px'.format(
            stats['canvas_width'],
            stats['canvas_height'],
        ),
        'Canvas area: {} px^2'.format(stats['canvas_area']),
        'CD jacket image area: {} px^2'.format(stats['image_area']),
        'Title area: {} px^2'.format(stats['title_area']),
        'Total occupied area: {} px^2'.format(stats['occupied_area']),
        'Packing efficiency: {:.2f}%'.format(
            stats['packing_efficiency_percent']
        ),
        'Wasted area: {} px^2'.format(stats['wasted_area']),
        'Waste ratio: {:.2f}%'.format(stats['waste_ratio_percent']),
        'Relative image scale variation: {:.2f}%'.format(
            stats['scale_variation_percent']
        ),
    ]
    minimum_scale = stats['minimum_relative_scale']
    maximum_scale = stats['maximum_relative_scale']
    lines.extend([
        'Minimum relative image scale: {}'.format(
            'N/A' if minimum_scale is None else '{:.4f}x'.format(minimum_scale)
        ),
        'Maximum relative image scale: {}'.format(
            'N/A' if maximum_scale is None else '{:.4f}x'.format(maximum_scale)
        ),
        'Layout calculation elapsed time: {:.6f} seconds'.format(
            stats['elapsed_seconds']
        ),
    ])

    solver_info = stats['solver_info']
    if solver_info is not None:
        if solver_info.get('solution_source') is not None:
            lines.append(
                'Selected solution source: {}'.format(
                    solver_info['solution_source']
                )
            )
        solver_status = solver_info['solver_status']
        if solver_info.get('time_limit_reached'):
            solver_status += ' (time limit reached)'
        lines.append('Solver status: {}'.format(solver_status))
        if solver_info.get('objective_bound') is not None:
            lines.append(
                'Objective bound: {}'.format(
                    solver_info['objective_bound']
                )
            )
        if solver_info.get('optimality_gap_percent') is not None:
            lines.append(
                'Optimality gap: {:.2f}%'.format(
                    solver_info['optimality_gap_percent']
                )
            )
        if solver_info.get('fallback_method') is not None:
            lines.append(
                'Actual fallback method: {}'.format(
                    solver_info['fallback_method']
                )
            )
    return '\n'.join(lines)
