from .shelf import shelf_pack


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
    if type(W) is not int or W <= 0:
        raise ValueError('MaxRects requires a positive integer collage width')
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

    def score(positions, height):
        return height, max(x + w for (x, _), w in zip(positions, widths))

    best_positions = list(zip(shelf_x, shelf_y))
    best_score = score(best_positions, shelf_height)
    unique_orders = list(dict.fromkeys(tuple(order) for order in orderings))
    for order in unique_orders:
        result = _maxrects_pack(widths, heights, W, order, shelf_height)
        if result is not None:
            candidate_score = score(*result)
            if candidate_score < best_score:
                best_positions, best_score = result[0], candidate_score

    # Try sorted shelves last so ties preserve the original MaxRects layout.
    narrow_first = sorted(indices, key=lambda i: (-heights[i], widths[i]))
    if tuple(narrow_first) not in unique_orders:
        unique_orders.append(tuple(narrow_first))
    for order in unique_orders[1:]:  # Input order was packed above.
        xs, ys, height = shelf_pack(
            [widths[i] for i in order], [heights[i] for i in order], W
        )
        if height > best_score[0]:
            continue
        positions = [None] * len(pics)
        for i, x, y in zip(order, xs, ys):
            positions[i] = (x, y)
        candidate_score = score(positions, height)
        if candidate_score < best_score:
            best_positions, best_score = positions, candidate_score

    for picture, (x, y) in zip(pics, best_positions):
        picture.x = x
        picture.y = y
    return pics, best_score[0]


