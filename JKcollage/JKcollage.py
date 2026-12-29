import os
import math
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import glob
import random
import tempfile
from pulp import *
from pulp import LpSolveStatus

class JK(PIL.Image.Image):
    def __init__(self, p):
        self.w = p.width
        self.h = p.height
        self.x = 0.0
        self.y = 0.0
        self.p = p
        self.orig_w = self.w
        self.orig_h = self.h
        self.orig_p = self.p
        self.type()
    def type(self, tol=0.1):
        if (2*self.w - self.h) < tol*self.h:
            self.type = 1
        elif (2*self.h - self.w) < tol*self.w:
            self.type = 2
        else:
            self.type = 3
    def area(self):
        return self.w * self.h
    def resize(self):
        self.p = self.p.resize((self.w, self.h), PIL.Image.LANCZOS)
        return True

def norm(pics, W, area_tol=0.0, keep_aspect=False, reserved_area=0.0):
    expect_area = W ** 2 - reserved_area
    if expect_area < 0:
        raise ValueError('reserved_area is too much large')
    num = 3 * [0]
    for p in pics:
        num[p.type-1] += 1
    desired_width = math.sqrt(expect_area / (2 * (num[0] + num[1] + 2 * num[2])))
    unit_width = math.floor(math.sqrt(1-area_tol) * desired_width)
    for p in pics:
        if p.type == 1:
            ratio = unit_width / p.w
            p.w = unit_width
            if keep_aspect:
                p.h = math.floor(ratio * p.h)
            else:
                p.h = 2 * unit_width
        elif p.type == 2:
            ratio = unit_width / p.h
            if keep_aspect:
                p.w = math.floor(ratio * p.w)
            else:
                p.w = 2 * unit_width
            p.h = unit_width
        elif p.type == 3:
            ratio = 2 * unit_width / max(p.w, p.h)
            if keep_aspect:
                p.w = math.floor(ratio * p.w)
                p.h = math.floor(ratio * p.h)
            else:
                p.w = 2 * unit_width
                p.h = 2 * unit_width
        p.resize()
    return unit_width

## PuLP base solver
def shelf_pack(widths, heights, W):
    height_upper_bound = 0
    row_width = 0
    row_height = 0
    x, y = [], []
    for image_width, image_height in zip(widths, heights):
        if image_width > W:
            raise ValueError('image width exceeds the collage width')
        if row_width + image_width > W:
            height_upper_bound += row_height
            row_width = 0
            row_height = 0
        x.append(row_width)
        y.append(height_upper_bound)
        row_width += image_width
        row_height = max(row_height, image_height)
    height_upper_bound += row_height
    return x, y, height_upper_bound


def PuLP_method(pics, W, time_limit=0.0):
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError('time limit must be a finite, non-negative number of seconds')
    N = len(pics)
    print('Building PuLP model for {} pictures...'.format(N), flush=True)
    w = [p.w for p in pics]
    h = [p.h for p in pics]
    initial_x, initial_y, height_upper_bound = shelf_pack(w, h, W)

    m = LpProblem(sense = LpMinimize)
    x = [
        m.add_variable('x{:03d}'.format(i), lowBound = 0)
        for i in range(N)
    ]
    y = [
        m.add_variable('y{:03d}'.format(i), lowBound = 0)
        for i in range(N)
    ]
    u = [
        [
            m.add_variable('u{:03d}{:03d}'.format(i, j), cat = LpBinary)
            for j in range(N)
        ]
        for i in range(N)
    ]
    v = [
        [
            m.add_variable('v{:03d}{:03d}'.format(i, j), cat = LpBinary)
            for j in range(N)
        ]
        for i in range(N)
    ]
    print('PuLP variables created; adding packing constraints...', flush=True)
    H = m.add_variable('H', cat = 'Integer', upBound = height_upper_bound)
    H.setInitialValue(height_upper_bound)
    m += H
    progress_interval = max(1, N // 10)
    for i in range(N):
        x[i].setInitialValue(initial_x[i])
        y[i].setInitialValue(initial_y[i])
        for j in range(N):
            u[i][j].setInitialValue(0)
            v[i][j].setInitialValue(0)
            if i < j:
                if initial_x[i] + w[i] <= initial_x[j]:
                    u[i][j].setInitialValue(1)
                elif initial_x[j] + w[j] <= initial_x[i]:
                    u[j][i].setInitialValue(1)
                elif initial_y[i] + h[i] <= initial_y[j]:
                    v[i][j].setInitialValue(1)
                else:
                    v[j][i].setInitialValue(1)
    for i in range(N):
        for j in range(N):
            m += x[i] + w[i] <= x[j] + W * (1-u[i][j])
            m += y[i] + h[i] <= y[j] + height_upper_bound * (1-v[i][j])
            if i < j:
                m += u[i][j] + u[j][i] + v[i][j] + v[j][i] >= 1
        if (i + 1) % progress_interval == 0 or i + 1 == N:
            print('Added constraints for {}/{} pictures'.format(i + 1, N), flush=True)
    for i in range(N):
        m += x[i] <= W-w[i]
        m += y[i] <= H-h[i]
    print('Starting PuLP solver...', flush=True)
    with tempfile.TemporaryDirectory(prefix='JKcollage-pulp-') as solver_dir:
        m.name = os.path.join(solver_dir, 'model')
        solver_time_limit = time_limit if time_limit > 0 else None
        solve_stats = m.solve(
            solver=COIN_CMD(
                warmStart=True,
                keepFiles=True,
                timeLimit=solver_time_limit,
            )
        )
    if not solve_stats.has_solution:
        raise RuntimeError(
            'PuLP did not find a feasible packing (solver status: {}).'.format(
                solve_stats.status_str
            )
        )
    optimality_proven = solve_stats.status == LpSolveStatus.Optimal
    if (
        not optimality_proven
        and solve_stats.objective is not None
        and solve_stats.best_bound is not None
    ):
        optimality_proven = abs(solve_stats.objective - solve_stats.best_bound) < 1e-7
    if not optimality_proven:
        print(
            'Warning: PuLP stopped with status {}; using its best feasible solution.'.format(
                solve_stats.status_str
            )
        )
    for i in range(N):
        pics[i].x = int(round(value(x[i])))
        pics[i].y = int(round(value(y[i])))
    return pics, int(round(value(H)))


def _split_free_rectangles(free_rectangles, used):
    used_x, used_y, used_w, used_h = used
    used_right = used_x + used_w
    used_bottom = used_y + used_h
    split_rectangles = []

    for free_x, free_y, free_w, free_h in free_rectangles:
        free_right = free_x + free_w
        free_bottom = free_y + free_h
        if (
            used_x >= free_right
            or used_right <= free_x
            or used_y >= free_bottom
            or used_bottom <= free_y
        ):
            split_rectangles.append((free_x, free_y, free_w, free_h))
            continue

        if used_x < free_right and used_right > free_x:
            if free_y < used_y < free_bottom:
                split_rectangles.append(
                    (free_x, free_y, free_w, used_y - free_y)
                )
            if used_bottom < free_bottom:
                split_rectangles.append(
                    (free_x, used_bottom, free_w, free_bottom - used_bottom)
                )
        if used_y < free_bottom and used_bottom > free_y:
            if free_x < used_x < free_right:
                split_rectangles.append(
                    (free_x, free_y, used_x - free_x, free_h)
                )
            if used_right < free_right:
                split_rectangles.append(
                    (used_right, free_y, free_right - used_right, free_h)
                )

    unique_rectangles = []
    seen = set()
    for rectangle in split_rectangles:
        if rectangle not in seen:
            seen.add(rectangle)
            unique_rectangles.append(rectangle)

    contained = set()
    for i, rectangle in enumerate(unique_rectangles):
        x, y, width, height = rectangle
        for j, other in enumerate(unique_rectangles):
            if i == j:
                continue
            other_x, other_y, other_width, other_height = other
            if (
                x >= other_x
                and y >= other_y
                and x + width <= other_x + other_width
                and y + height <= other_y + other_height
            ):
                contained.add(i)
                break
    return [
        rectangle
        for i, rectangle in enumerate(unique_rectangles)
        if i not in contained
    ]


def _maxrects_pack(widths, heights, W, order, height_bound):
    if not widths:
        return [], 0

    free_rectangles = [(0, 0, W, height_bound)]
    positions = [None] * len(widths)
    for i in order:
        image_width = widths[i]
        image_height = heights[i]
        candidates = []
        for free_x, free_y, free_width, free_height in free_rectangles:
            if image_width <= free_width and image_height <= free_height:
                leftover_width = free_width - image_width
                leftover_height = free_height - image_height
                score = (
                    min(leftover_width, leftover_height),
                    max(leftover_width, leftover_height),
                    free_y,
                    free_x,
                )
                candidates.append((score, (free_x, free_y)))
        if not candidates:
            return None

        _, position = min(candidates)
        positions[i] = position
        used = (position[0], position[1], image_width, image_height)
        free_rectangles = _split_free_rectangles(free_rectangles, used)

    packed_height = max(
        positions[i][1] + heights[i] for i in range(len(widths))
    )
    return positions, packed_height


def MaxRects_method(pics, W):
    widths = [picture.w for picture in pics]
    heights = [picture.h for picture in pics]
    shelf_x, shelf_y, shelf_height = shelf_pack(widths, heights, W)
    if not pics:
        return pics, 0
    indices = list(range(len(pics)))
    orderings = [
        indices,
        sorted(indices, key=lambda i: (-widths[i] * heights[i], i)),
        sorted(
            indices,
            key=lambda i: (-max(widths[i], heights[i]), -min(widths[i], heights[i]), i),
        ),
        sorted(indices, key=lambda i: (-heights[i], -widths[i], i)),
        sorted(indices, key=lambda i: (-widths[i], -heights[i], i)),
    ]

    best_positions = list(zip(shelf_x, shelf_y))
    best_score = (
        shelf_height,
        max((x + width for x, width in zip(shelf_x, widths)), default=0),
    )
    seen_orders = set()
    for order in orderings:
        order_key = tuple(order)
        if order_key in seen_orders:
            continue
        seen_orders.add(order_key)
        result = _maxrects_pack(widths, heights, W, order, shelf_height)
        if result is None:
            continue
        positions, packed_height = result
        packed_width = max(
            positions[i][0] + widths[i] for i in range(len(pics))
        )
        if (packed_height, packed_width) < best_score:
            best_positions = positions
            best_score = (packed_height, packed_width)

    for picture, (x, y) in zip(pics, best_positions):
        picture.x = x
        picture.y = y
    return pics, best_score[0]


def CP_SAT_method(pics, W, time_limit=0.0):
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError('time limit must be a finite, non-negative number of seconds')
    from ortools.sat.python import cp_model

    if not pics:
        return pics, 0
    pics, initial_height = MaxRects_method(pics, W)
    widths = [picture.w for picture in pics]
    heights = [picture.h for picture in pics]
    initial_x = [picture.x for picture in pics]
    initial_y = [picture.y for picture in pics]
    model = cp_model.CpModel()
    height = model.NewIntVar(0, initial_height, 'height')
    x_vars = []
    y_vars = []
    x_ends = []
    y_ends = []
    x_intervals = []
    y_intervals = []

    for i, (image_width, image_height) in enumerate(zip(widths, heights)):
        x = model.NewIntVar(0, W - image_width, 'x{}'.format(i))
        y = model.NewIntVar(0, initial_height - image_height, 'y{}'.format(i))
        x_end = model.NewIntVar(image_width, W, 'x_end{}'.format(i))
        y_end = model.NewIntVar(image_height, initial_height, 'y_end{}'.format(i))
        model.Add(x_end == x + image_width)
        model.Add(y_end == y + image_height)
        model.Add(y_end <= height)
        x_vars.append(x)
        y_vars.append(y)
        x_ends.append(x_end)
        y_ends.append(y_end)
        x_intervals.append(
            model.NewIntervalVar(x, image_width, x_end, 'x_interval{}'.format(i))
        )
        y_intervals.append(
            model.NewIntervalVar(y, image_height, y_end, 'y_interval{}'.format(i))
        )
        model.AddHint(x, initial_x[i])
        model.AddHint(y, initial_y[i])
        model.AddHint(x_end, initial_x[i] + image_width)
        model.AddHint(y_end, initial_y[i] + image_height)

    model.AddNoOverlap2D(x_intervals, y_intervals)
    model.Minimize(height)
    model.AddHint(height, initial_height)

    solver = cp_model.CpSolver()
    if time_limit > 0:
        solver.parameters.max_time_in_seconds = time_limit
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if time_limit > 0:
            print(
                'Warning: CP-SAT found no solution before the time limit; '
                'using the MaxRects layout.'
            )
            return pics, initial_height
        raise RuntimeError(
            'CP-SAT did not find a feasible packing (status: {}).'.format(
                solver.StatusName(status)
            )
        )
    if status != cp_model.OPTIMAL:
        print(
            'Warning: CP-SAT stopped before proving optimality; '
            'using its best feasible solution.'
        )
    for i, picture in enumerate(pics):
        picture.x = solver.Value(x_vars[i])
        picture.y = solver.Value(y_vars[i])
    return pics, solver.Value(height)

## BL base solver
def bl_candidates(i, x, y, w, h):
    cand = [(0 ,0)]
    for j in range(i):
        for k in range(j):
            cand += [(x[j] + w[j], y[k] + h[k])]
            cand += [(x[k] + w[k], y[j] + h[j])]
    for j in range(i):
        cand += [(0, y[j] + h[j])]
        cand += [(x[j] + w[j], 0)]
    return cand

def is_feas (i, p, x, y, w, h, W):
    if (p[0] < 0) or (W < p[0] + w[i]):
        return False
    for j in range(i):
        if max(p[0], x[j]) < min(p[0] + w[i], x[j] + w[j]):
            if max(p[1], y[j]) < min(p[1] + h[i], y[j] + h[j]):
                return False
    return True

def BL_method(pics,W):
    w = [p.w for p in pics]
    h = [p.h for p in pics]
    x, y = [], []
    for i in range(len(w)):
        blfp = []
        cand = bl_candidates(i, x, y, w, h)
        for p in cand:
            if is_feas (i, p, x, y, w, h, W):
                blfp += [p]
        min_p = min(blfp, key = lambda v:(v[1], v[0]))
        x += [min_p [0]]
        y += [min_p [1]]
    H = 0
    for i in range(len(pics)):
        pics[i].x = x[i]
        pics[i].y = y[i]
        H = max(H, pics[i].y + pics[i].h)
    return pics, H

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

if __name__=='__main__':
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
        choices = ('PuLP', 'BL', 'MaxRects', 'CP-SAT'), default = 'BL')
    parser.add_argument('--time_limit',\
        help = 'maximum PuLP or CP-SAT solver time in seconds; 0 means no limit',
        type = float, default = 0.0, metavar = 'SECONDS')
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
    args = parser.parse_args()
    if not 0.0 <= args.area_tol < 1.0:
        parser.error('--area_tol must be in the range [0, 1)')
    if not math.isfinite(args.time_limit) or args.time_limit < 0:
        parser.error('--time_limit must be a finite, non-negative number of seconds')
    pics = []
    for image_path in find_image_files(args.folders, args.recursive):
        pics.append(JK(PIL.Image.open(image_path)))
    if args.image_num is not None:
        pics = [pics[i] for i in range(args.image_num)]
    if args.title:
        title_im = title(args.title_text, args.title_font, args.title_size)
        try:
            validate_title_width(title_im, args.width)
        except ValueError as error:
            parser.error(str(error))
        title_area = title_im.width * title_im.height
    else:
        title_area = 0.0
    uw = norm(pics, args.width, area_tol = args.area_tol,\
        keep_aspect = args.keep_aspect, reserved_area = title_area)
    if args.title:
        title_order = random.choice([i for i in range(len(pics))])
        orig_pics = pics
        pics = []
        for i in range(len(orig_pics)):
            if i==title_order:
                pics.append(JK(title_im))
            pics.append(orig_pics[i])
    if args.method == 'PuLP':
        pics, height = PuLP_method(pics, args.width, time_limit=args.time_limit)
    elif args.method == 'CP-SAT':
        pics, height = CP_SAT_method(pics, args.width, time_limit=args.time_limit)
    elif args.method == 'MaxRects':
        pics, height = MaxRects_method(pics, args.width)
    elif args.method == 'BL':
        pics, height = BL_method(pics, args.width)
    draw_result(pics, height, args.width, args.output,\
        display_result = args.display_result,\
        bg = args.background_color,\
        font_size = min(24, int(math.floor(0.6*uw))),\
        font_name = args.title_font,\
        frame_width = args.frame_width,\
        frame_only = args.frame_only)