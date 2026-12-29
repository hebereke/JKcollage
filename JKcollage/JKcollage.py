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
def PuLP_method(pics, W, time_limit=0.0):
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError('time limit must be a finite, non-negative number of seconds')
    N = len(pics)
    print('Building PuLP model for {} pictures...'.format(N), flush=True)
    w = [p.w for p in pics]
    h = [p.h for p in pics]
    height_upper_bound = 0
    row_width = 0
    row_height = 0
    initial_x = []
    initial_y = []
    for image_width, image_height in zip(w, h):
        if image_width > W:
            raise ValueError('image width exceeds the collage width')
        if row_width + image_width > W:
            height_upper_bound += row_height
            row_width = 0
            row_height = 0
        initial_x.append(row_width)
        initial_y.append(height_upper_bound)
        row_width += image_width
        row_height = max(row_height, image_height)
    height_upper_bound += row_height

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
        help = 'specify packing method [PuLP, BL]', default = 'BL')
    parser.add_argument('--time_limit',\
        help = 'maximum PuLP solver time in seconds; 0 means no limit',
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
    elif args.method == 'BL':
        pics, height = BL_method(pics, args.width)
    draw_result(pics, height, args.width, args.output,\
        display_result = args.display_result,\
        bg = args.background_color,\
        font_size = min(24, int(math.floor(0.6*uw))),\
        font_name = args.title_font,\
        frame_width = args.frame_width,\
        frame_only = args.frame_only)