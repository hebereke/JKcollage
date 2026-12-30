import glob
import math
import os
import random
import time
import PIL.Image
from .layout_statistics import (
    calculate_layout_statistics,
    format_layout_statistics,
)
from .models import JK, calculate_preferred_sizes, norm
from .packing.bl import BL_method
from .packing.bric import BRIC_method
from .packing.cp_sat import CP_SAT_method
from .packing.cp_sat_flex import CP_SAT_Flex_method
from .packing.grid import Grid_method
from .packing.maxrects import MaxRects_method
from .packing.pulp_solver import PuLP_method
from .rendering import (
    _resize_layout_images,
    draw_result,
    frame_label_font_size,
    title,
    validate_title_width,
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
    parser.add_argument('--bric_stagger', action='store_true',
        help='refine --bric_shuffle to break near-aligned seams and balance sizes')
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
    if args.bric_stagger and not args.bric_shuffle:
        parser.error('--bric_stagger requires --method BRIC --bric_shuffle')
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
    image_paths = find_image_files(args.folders, args.recursive)
    if args.image_num is not None:
        if args.image_num <= 0:
            parser.error('--image_num must be a positive integer')
        if args.image_num > len(image_paths):
            parser.error('--image_num exceeds the number of discovered images')
        image_paths = image_paths[:args.image_num]
    pics = [JK(PIL.Image.open(image_path)) for image_path in image_paths]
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
                stagger=args.bric_stagger,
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
