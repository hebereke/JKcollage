import math

import PIL.Image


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
        if (2 * self.w - self.h) < tol * self.h:
            self.type = 1
        elif (2 * self.h - self.w) < tol * self.w:
            self.type = 2
        else:
            self.type = 3

    def area(self):
        return self.w * self.h

    def resize(self):
        self.p = self.p.resize((self.w, self.h), PIL.Image.LANCZOS)
        return True


def calculate_preferred_sizes(
    pics, W, area_tol=0.0, keep_aspect=False, reserved_area=0.0
):
    if type(W) is not int or W <= 0:
        raise ValueError('collage width must be a positive integer')
    if not math.isfinite(area_tol) or not 0.0 <= area_tol < 1.0:
        raise ValueError('area tolerance must be in the range [0, 1)')
    if not pics:
        raise ValueError('at least one source image is required')
    expect_area = W ** 2 - reserved_area
    if expect_area < 0:
        raise ValueError('reserved area exceeds the target area; increase --width')
    num = 3 * [0]
    for p in pics:
        num[p.type - 1] += 1
    desired_width = math.sqrt(expect_area / (2 * (num[0] + num[1] + 2 * num[2])))
    unit_width = math.floor(math.sqrt(1 - area_tol) * desired_width)
    preferred_sizes = []
    for p in pics:
        source_width = getattr(p, 'orig_w', p.w)
        source_height = getattr(p, 'orig_h', p.h)
        if p.type == 1:
            ratio = unit_width / source_width
            if keep_aspect:
                preferred_sizes.append(
                    (unit_width, math.floor(ratio * source_height))
                )
            else:
                preferred_sizes.append((unit_width, 2 * unit_width))
        elif p.type == 2:
            ratio = unit_width / source_height
            if keep_aspect:
                preferred_sizes.append(
                    (math.floor(ratio * source_width), unit_width)
                )
            else:
                preferred_sizes.append((2 * unit_width, unit_width))
        elif p.type == 3:
            ratio = 2 * unit_width / max(source_width, source_height)
            if keep_aspect:
                preferred_sizes.append(
                    (
                        math.floor(ratio * source_width),
                        math.floor(ratio * source_height),
                    )
                )
            else:
                preferred_sizes.append((2 * unit_width, 2 * unit_width))
    if any(w < 1 or h < 1 for w, h in preferred_sizes):
        raise ValueError(
            'preferred image sizes round to zero; increase --width or lower --area_tol'
        )
    return preferred_sizes, unit_width


def norm(
    pics,
    W,
    area_tol=0.0,
    keep_aspect=False,
    reserved_area=0.0,
    resize=True,
):
    preferred_sizes, unit_width = calculate_preferred_sizes(
        pics, W, area_tol, keep_aspect, reserved_area
    )
    for p, (width, height) in zip(pics, preferred_sizes):
        p.w = width
        p.h = height
        if resize:
            p.resize()
    return unit_width
