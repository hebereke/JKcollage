import os
import math
import time
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import glob
import random

if __package__:
    from .geometry import validate_layout_geometry
    from .models import JK, calculate_preferred_sizes, norm
    from .packing.bl import BL_method, bl_candidates, is_feas
    from .packing.bric import BRIC_method
    from .packing.cp_sat import CP_SAT_method
    from .packing.cp_sat_flex import (
        CP_SAT_FLEX_MAX_INTEGER,
        CP_SAT_FLEX_OBJECTIVE_WEIGHTS,
        CP_SAT_FLEX_SCALE_PRECISION,
        CP_SAT_Flex_method,
    )
    from .packing.grid import Grid_method
    from .packing.maxrects import MaxRects_method
    from .packing.pulp_solver import PuLP_method
    from .packing.shelf import shelf_pack
else:
    import importlib
    import sys
    from pathlib import Path

    package_root = str(Path(__file__).resolve().parent.parent)
    inserted_package_root = package_root not in sys.path
    if inserted_package_root:
        sys.path.insert(0, package_root)
    try:
        _models = importlib.import_module('JKcollage.models')
        _geometry = importlib.import_module('JKcollage.geometry')
        _bric = importlib.import_module('JKcollage.packing.bric')
        _cp_sat = importlib.import_module('JKcollage.packing.cp_sat')
        _cp_sat_flex = importlib.import_module('JKcollage.packing.cp_sat_flex')
        _grid = importlib.import_module('JKcollage.packing.grid')
        _shelf = importlib.import_module('JKcollage.packing.shelf')
        _bl = importlib.import_module('JKcollage.packing.bl')
        _maxrects = importlib.import_module('JKcollage.packing.maxrects')
        _pulp = importlib.import_module('JKcollage.packing.pulp_solver')
    finally:
        if inserted_package_root:
            sys.path.remove(package_root)
    JK = _models.JK
    calculate_preferred_sizes = _models.calculate_preferred_sizes
    norm = _models.norm
    validate_layout_geometry = _geometry.validate_layout_geometry
    BRIC_method = _bric.BRIC_method
    CP_SAT_method = _cp_sat.CP_SAT_method
    CP_SAT_FLEX_MAX_INTEGER = _cp_sat_flex.CP_SAT_FLEX_MAX_INTEGER
    CP_SAT_FLEX_OBJECTIVE_WEIGHTS = (
        _cp_sat_flex.CP_SAT_FLEX_OBJECTIVE_WEIGHTS
    )
    CP_SAT_FLEX_SCALE_PRECISION = (
        _cp_sat_flex.CP_SAT_FLEX_SCALE_PRECISION
    )
    CP_SAT_Flex_method = _cp_sat_flex.CP_SAT_Flex_method
    Grid_method = _grid.Grid_method
    shelf_pack = _shelf.shelf_pack
    BL_method = _bl.BL_method
    bl_candidates = _bl.bl_candidates
    is_feas = _bl.is_feas
    MaxRects_method = _maxrects.MaxRects_method
    PuLP_method = _pulp.PuLP_method

def _resize_layout_images(pics):
    for picture in pics:
        picture.p = picture.orig_p.resize(
            (picture.w, picture.h),
            PIL.Image.LANCZOS,
        )


## BL base solver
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


def draw_result(pics, H, W, output, *,\
    bg, display_result, frame_only, frame_width, font_size, font_name):
    im = PIL.Image.new('RGB', (W, H), bg)
    draw = PIL.ImageDraw.Draw(im)
    font = PIL.ImageFont.truetype(font_name, font_size)
    for i in range(len(pics)):
        p = pics[i]
        x1 = p.x
        y1 = p.y
        x2 = p.x + p.w
        y2 = p.y + p.h
        if frame_only:
            if p.type == 1:
                fc = 'blue'
            elif p.type == 2:
                fc = 'yellow'
            else:
                fc = 'red'
            title = '{}'.format(i)
            text_box_width = len(title) * font_size
            draw.rectangle((x1, y1, x2, y2), \
                fill = fc, outline = 'black', width=frame_width)
            draw.text((x1 + font_size/2.0, y1 + font_size/2.0), title, \
                fill = 'black', font = font, align = 'center')
        else:
            im.paste(p.p, (p.x, p.y))
    im.save(output)
    if display_result:
        im.show()


def frame_label_font_size(unit_width):
    return max(1, min(24, int(math.floor(0.6 * unit_width))))


def title(text, font, size):
    font = PIL.ImageFont.truetype(font, size)
    # text box width and height
    im0 = PIL.Image.new('RGB', (0, 0), 'white')
    draw0 = PIL.ImageDraw.Draw(im0)
    text_left, text_top, text_right, text_bottom = draw0.textbbox((0, 0), text, font = font)
    text_width = text_right - text_left
    text_height = text_bottom - text_top
    # title box
    box_width = int(math.floor(1.5 * text_width))
    box_height = int(math.floor(1.5 * text_height))
    im = PIL.Image.new('RGB', (box_width, box_height), 'white')
    draw = PIL.ImageDraw.Draw(im)
    draw.rectangle((0, 0, box_width, box_height), \
        fill = 'white', outline = 'black', width=2)
    text_position = (
        (box_width - text_width) / 2.0 - text_left,
        (box_height - text_height) / 2.0 - text_top,
    )
    draw.text(text_position,\
        text = text, fill = 'black', font = font)
    return im

def validate_title_width(title_image, width):
    if title_image.width > width:
        raise ValueError(
            'title box width ({} px) exceeds collage width ({} px); '
            'lower --title_size or increase --width'.format(title_image.width, width)
        )

def find_image_files(folders, recursive=False):
    image_files = []
    for folder in folders:
        pattern = os.path.join(folder, '**', '*.jpg') if recursive else os.path.join(folder, '*.jpg')
        image_files.extend(glob.glob(pattern, recursive=recursive))
    return image_files

def _layout_error(parser, pictures, error):
    # Validation can fail before Pillow reads and releases the JPEG files.
    for picture in pictures:
        picture.orig_p.close()
    parser.error(str(error))


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(prog = 'JKcollage',
        description='Create CD jacket collage image',
        formatter_class = argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--width', '-w', dest = 'width',\
        help = 'image width', type = int, default = 500, metavar = 'NUM')
    parser.add_argument('--area_tol',\
        help = 'area tolerance', type = float, default = 0.0, metavar = 'NUM')
    parser.add_argument('--image_num',\
        help = 'number of images to be used', type = int, default = None, metavar = 'NUM')
    parser.add_argument('--output',\
        help = 'output image path', default = 'JKcollage.jpg', metavar = 'FILE')
    parser.add_argument('--recursive', '-r',\
        help = 'search CD jacket recursively', action = 'store_true')
    parser.add_argument('--keep_aspect',\
        help = 'keep original image aspect ratio', action = 'store_true')
    parser.add_argument('--method',\
        help = 'specify packing method',
        choices = (
            'PuLP', 'BL', 'Grid', 'MaxRects', 'CP-SAT', 'CP-SAT-Flex', 'BRIC'
        ),
        default = 'BL')
    parser.add_argument('--bric_shuffle', action='store_true',
        help='try a fresh BRIC shuffle on each run unless --seed is given')
    parser.add_argument('--seed', type=int,
        help='reproduce a shuffled BRIC layout with the same ordered inputs')
    parser.add_argument('--time_limit',\
        help = 'maximum solver time in seconds; 0 means no limit',
        type = float, default = 0.0, metavar = 'SECONDS')
    parser.add_argument('--size_tol',\
        help = 'maximum per-dimension variation for CP-SAT-Flex',
        type = float, default = 0.10, metavar = 'TOL')
    parser.add_argument('--stats',\
        help = 'report layout statistics', action = 'store_true')
    parser.add_argument('--frame_only',\
        help = 'output frame only', action = 'store_true')
    parser.add_argument('--frame_width',\
        help = 'width of frame', type = int, default = 0)
    parser.add_argument('--display_result',\
        help = 'display result', action = 'store_true')
    parser.add_argument('--background_color',\
        help = 'background color', default = 'white')
    parser.add_argument('--title',\
        help = 'add title', action = 'store_true')
    parser.add_argument('--title_text',\
        help = 'title text', default = 'JKcollage')
    parser.add_argument('--title_size',\
        help = 'title font size', type = int, default = 12)
    parser.add_argument('--title_font',\
        help = 'title font', default = 'C:\\Windows\\Fonts\\scriptbl.ttf')
    parser.add_argument('folders',\
        help = 'number of images to be used', nargs = '+')
    return parser


def run(args, parser):
    if args.width <= 0:
        parser.error('--width must be a positive integer')
    if args.bric_shuffle and args.method != 'BRIC':
        parser.error('--bric_shuffle requires --method BRIC')
    if args.seed is not None and not args.bric_shuffle:
        parser.error('--seed requires --bric_shuffle')
    if not 0.0 <= args.area_tol < 1.0:
        parser.error('--area_tol must be in the range [0, 1)')
    if not math.isfinite(args.time_limit) or args.time_limit < 0:
        parser.error('--time_limit must be a finite, non-negative number of seconds')
    if (
        args.method == 'CP-SAT-Flex'
        and (
            not math.isfinite(args.size_tol)
            or not 0.0 <= args.size_tol < 1.0
        )
    ):
        parser.error('--size_tol must be in the range [0, 1)')
    pics = []
    for image_path in find_image_files(args.folders, args.recursive):
        pics.append(JK(PIL.Image.open(image_path)))
    if args.image_num is not None:
        if args.method in ('BRIC', 'Grid'):
            if args.image_num < 1:
                parser.error('--image_num must be positive for ' + args.method)
            if args.image_num > len(pics):
                parser.error(
                    '--image_num exceeds the number of discovered images'
                )
            pics = pics[:args.image_num]
        else:
            pics = [pics[i] for i in range(args.image_num)]
    if args.title:
        title_im = title(args.title_text, args.title_font, args.title_size)
        try:
            validate_title_width(title_im, args.width)
        except ValueError as error:
            _layout_error(parser, pics, error)
        title_area = title_im.width * title_im.height
    else:
        title_area = 0.0
    image_pics = list(pics)
    title_pic = None
    solver_info = None
    preferred_sizes = None
    if args.method == 'Grid':
        if not pics:
            parser.error('Grid requires at least one source image')
        title_pic = JK(title_im) if args.title else None
        started_at = time.perf_counter() if args.stats else None
        try:
            unit_width = norm(
                pics, args.width, area_tol=args.area_tol,
                keep_aspect=args.keep_aspect, reserved_area=title_area, resize=False,
            )
            pics, height = Grid_method(pics, args.width, title_pic=title_pic)
        except ValueError as error:
            _layout_error(parser, image_pics, error)
        if args.stats:
            elapsed_seconds = time.perf_counter() - started_at
            preferred_sizes = [(p.w, p.h) for p in image_pics]
        else:
            _resize_layout_images(image_pics)
    elif args.method == 'BRIC':
        title_pic = JK(title_im) if args.title else None
        try:
            if not pics:
                raise ValueError('BRIC requires at least one source image')
            if args.stats:
                preferred_sizes, unit_width = calculate_preferred_sizes(
                    pics,
                    args.width,
                    area_tol=args.area_tol,
                    keep_aspect=args.keep_aspect,
                    reserved_area=title_area,
                )
            else:
                _, unit_width = calculate_preferred_sizes(
                    pics,
                    args.width,
                    area_tol=args.area_tol,
                    keep_aspect=args.keep_aspect,
                    reserved_area=title_area,
                )
            started_at = time.perf_counter() if args.stats else None
            pics, height = BRIC_method(
                pics,
                args.width,
                area_tol=args.area_tol,
                keep_aspect=args.keep_aspect,
                title_pic=title_pic,
                resample=not args.stats,
                shuffle=args.bric_shuffle,
                seed=args.seed,
            )
            if args.stats:
                elapsed_seconds = time.perf_counter() - started_at
        except ValueError as error:
            _layout_error(parser, image_pics, error)
    elif args.method == 'CP-SAT-Flex':
        title_pic = JK(title_im) if args.title else None
        try:
            preferred_sizes, unit_width = calculate_preferred_sizes(
                pics,
                args.width,
                area_tol=args.area_tol,
                keep_aspect=args.keep_aspect,
                reserved_area=title_area,
            )
            started_at = time.perf_counter() if args.stats else None
            if args.stats:
                pics, height, solver_info = CP_SAT_Flex_method(
                    pics,
                    args.width,
                    area_tol=args.area_tol,
                    size_tol=args.size_tol,
                    keep_aspect=args.keep_aspect,
                    title_pic=title_pic,
                    time_limit=args.time_limit,
                    return_info=True,
                    resample=False,
                )
            else:
                pics, height = CP_SAT_Flex_method(
                    pics,
                    args.width,
                    area_tol=args.area_tol,
                    size_tol=args.size_tol,
                    keep_aspect=args.keep_aspect,
                    title_pic=title_pic,
                    time_limit=args.time_limit,
                )
            if args.stats:
                elapsed_seconds = time.perf_counter() - started_at
        except ValueError as error:
            _layout_error(parser, image_pics, error)
    else:
        started_at = time.perf_counter() if args.stats else None
        try:
            unit_width = norm(
                pics,
                args.width,
                area_tol=args.area_tol,
                keep_aspect=args.keep_aspect,
                reserved_area=title_area,
                resize=not args.stats,
            )
        except ValueError as error:
            _layout_error(parser, image_pics, error)
        if args.stats:
            preferred_sizes = [(p.w, p.h) for p in image_pics]
        if args.title:
            title_pic = JK(title_im)
            title_order = random.choice([i for i in range(len(pics))])
            orig_pics = pics
            pics = []
            for i in range(len(orig_pics)):
                if i == title_order:
                    pics.append(title_pic)
                pics.append(orig_pics[i])
        if args.method == 'PuLP':
            if args.stats:
                pics, height, solver_info = PuLP_method(
                    pics,
                    args.width,
                    time_limit=args.time_limit,
                    return_info=True,
                )
            else:
                pics, height = PuLP_method(
                    pics, args.width, time_limit=args.time_limit
                )
        elif args.method == 'CP-SAT':
            if args.stats:
                pics, height, solver_info = CP_SAT_method(
                    pics,
                    args.width,
                    time_limit=args.time_limit,
                    return_info=True,
                )
            else:
                pics, height = CP_SAT_method(
                    pics, args.width, time_limit=args.time_limit
                )
        elif args.method == 'MaxRects':
            pics, height = MaxRects_method(pics, args.width)
        elif args.method == 'BL':
            pics, height = BL_method(pics, args.width)
        if args.stats:
            elapsed_seconds = time.perf_counter() - started_at
    if args.stats:
        stats = calculate_layout_statistics(
            image_pics,
            pics,
            preferred_sizes,
            args.width,
            height,
            args.method,
            elapsed_seconds,
            title_pic=title_pic,
            solver_info=solver_info,
        )
        print(format_layout_statistics(stats))
        _resize_layout_images(image_pics)
    font_size = frame_label_font_size(unit_width)
    draw_result(pics, height, args.width, args.output,\
        display_result = args.display_result,\
        bg = args.background_color,\
        font_size = font_size,\
        font_name = args.title_font,\
        frame_width = args.frame_width,\
        frame_only = args.frame_only)


def main(argv=None):
    parser = build_parser()
    return run(parser.parse_args(argv), parser)


if __name__ == '__main__':
    main()