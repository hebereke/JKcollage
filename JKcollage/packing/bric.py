import math
import random
import statistics

import PIL.Image

from ..models import calculate_preferred_sizes


_BRIC_OBJECTIVE_WEIGHTS = {
    'E_area': 0.40,
    'E_scale': 0.30,
    'E_canvas': 0.30,
    'E_max': 0.20,
    'E_extreme': 0.20,
    'E_unused': 0.05,
    'E_round': 0.05,
}
_BRIC_SHUFFLE_ATTEMPTS = 32
_BRIC_STAGGER_REFINEMENT_ATTEMPTS = 64


class _BricNode:
    __slots__ = ('index', 'left', 'right', 'horizontal', 'ratio')

    def __init__(
        self, ratio, index=None, left=None, right=None, horizontal=None
    ):
        self.index = index
        self.left = left
        self.right = right
        self.horizontal = horizontal
        self.ratio = ratio


def _bric_leaf(index, ratio):
    return _BricNode(ratio, index=index)


def _bric_merge(left, right, horizontal):
    if horizontal:
        ratio = left.ratio + right.ratio
    else:
        ratio = 1.0 / (1.0 / left.ratio + 1.0 / right.ratio)
    return _BricNode(
        ratio,
        left=left,
        right=right,
        horizontal=horizontal,
    )


def _bric_tree_key(node):
    if node.index is not None:
        return (0, node.index)
    return (
        1,
        0 if node.horizontal else 1,
        _bric_tree_key(node.left),
        _bric_tree_key(node.right),
    )


def _bric_replace(node, path, replacement):
    if not path:
        return replacement
    if path[0] == 0:
        return _bric_merge(
            _bric_replace(node.left, path[1:], replacement),
            node.right,
            node.horizontal,
        )
    return _bric_merge(
        node.left,
        _bric_replace(node.right, path[1:], replacement),
        node.horizontal,
    )


def _bric_neighbors(root, path=(), node=None):
    if node is None:
        node = root
    if node.index is not None:
        return
    yield _bric_replace(
        root,
        path,
        _bric_merge(node.left, node.right, not node.horizontal),
    )
    yield _bric_replace(
        root,
        path,
        _bric_merge(node.right, node.left, node.horizontal),
    )

    if node.left.index is None:
        for horizontal in (False, True):
            inner = _bric_merge(
                node.left.right, node.right, horizontal
            )
            yield _bric_replace(
                root,
                path,
                _bric_merge(node.left.left, inner, node.horizontal),
            )
    if node.right.index is None:
        for horizontal in (False, True):
            inner = _bric_merge(
                node.left, node.right.left, horizontal
            )
            yield _bric_replace(
                root,
                path,
                _bric_merge(inner, node.right.right, node.horizontal),
            )

    yield from _bric_neighbors(root, path + (0,), node.left)
    yield from _bric_neighbors(root, path + (1,), node.right)


def _bric_build_tree(order, ratios, rng):
    if len(order) == 1:
        index = order[0]
        return _bric_leaf(index, ratios[index])
    middle = len(order) // 2
    left = _bric_build_tree(order[:middle], ratios, rng)
    right = _bric_build_tree(order[middle:], ratios, rng)
    return _bric_merge(left, right, bool(rng.getrandbits(1)))


def _bric_leaf_paths(node, path=()):
    if node.index is not None:
        yield path
        return
    yield from _bric_leaf_paths(node.left, path + (0,))
    yield from _bric_leaf_paths(node.right, path + (1,))


def _bric_node_at(root, path):
    node = root
    for direction in path:
        node = node.left if direction == 0 else node.right
    return node


def _bric_build_incremental_tree(order, ratios, rng):
    root = _bric_leaf(order[0], ratios[order[0]])
    for index in order[1:]:
        paths = list(_bric_leaf_paths(root))
        path = paths[rng.randrange(len(paths))]
        existing = _bric_node_at(root, path)
        new_leaf = _bric_leaf(index, ratios[index])
        if rng.getrandbits(1):
            left, right = existing, new_leaf
        else:
            left, right = new_leaf, existing
        root = _bric_replace(
            root,
            path,
            _bric_merge(left, right, bool(rng.getrandbits(1))),
        )
    return root


def _bric_join(nodes, horizontal):
    """Join a nonempty row or column without building a deep chain."""
    if len(nodes) == 1:
        return nodes[0]
    middle = len(nodes) // 2
    return _bric_merge(
        _bric_join(nodes[:middle], horizontal),
        _bric_join(nodes[middle:], horizontal),
        horizontal,
    )


def _bric_grid_trees(preferred, width):
    """Group similar heights into rows and similar widths into columns."""
    area = sum(w * h for w, h, _ in preferred)
    for horizontal, span in ((True, width), (False, area / width)):
        axis = 0 if horizontal else 1
        order = sorted(
            range(len(preferred)),
            key=lambda i: (-preferred[i][1 - axis], -preferred[i][axis]),
        )
        lengths = [preferred[i][axis] for i in order]
        total = sum(lengths)
        estimate = min(len(order), max(1, total / span))
        for count in range(math.floor(estimate), math.ceil(estimate) + 1):
            groups = []
            start = 0
            remaining = total
            for left in range(count, 0, -1):
                # Aim for equal spans, reserving one image per later group.
                target = remaining / left
                end = start + 1
                length = lengths[start]
                limit = len(order) - (left - 1)
                while end < limit:
                    next_length = length + lengths[end]
                    if left > 1 and abs(next_length - target) > abs(length - target):
                        break
                    length = next_length
                    end += 1
                leaves = [_bric_leaf(i, preferred[i][2]) for i in order[start:end]]
                groups.append(_bric_join(leaves, horizontal))
                remaining -= length
                start = end
            yield _bric_join(groups, not horizontal)


def _bric_orientation_trees(preferred, width, height):
    """Pack portraits in rows and landscapes in columns at a common scale."""
    portraits = [i for i, (w, h, _) in enumerate(preferred) if w <= h]
    landscapes = [i for i, (w, h, _) in enumerate(preferred) if w > h]
    if not portraits or not landscapes:
        return

    portrait_area = sum(preferred[i][0] * preferred[i][1] for i in portraits)
    landscape_area = sum(preferred[i][0] * preferred[i][1] for i in landscapes)
    area = portrait_area + landscape_area
    scale = math.sqrt(width * height / area)

    def block(indices, horizontal, span):
        axis = 0 if horizontal else 1
        length = sum(preferred[i][axis] for i in indices) * scale
        count = min(len(indices), max(1, round(length / span)))
        # Put the longest items in the shorter groups.
        order = sorted(indices, key=lambda i: -preferred[i][axis])
        groups = []
        size, remainder = divmod(len(order), count)
        start = 0
        for k in range(count):
            end = start + size + (k >= count - remainder)
            leaves = [_bric_leaf(i, preferred[i][2]) for i in order[start:end]]
            groups.append(_bric_join(leaves, horizontal))
            start = end
        return _bric_join(groups, not horizontal)

    for side_by_side in (True, False):
        row_width = width * portrait_area / area if side_by_side else width
        column_height = height if side_by_side else height * landscape_area / area
        yield _bric_merge(
            block(portraits, True, row_width),
            block(landscapes, False, column_height),
            side_by_side,
        )


def _bric_layout(root, width):
    height = int(math.floor(width / root.ratio + 0.5))
    if height < 1:
        return None

    rectangles = {}

    def place(node, x, y, rect_width, rect_height):
        if rect_width < 1 or rect_height < 1:
            return False
        if node.index is not None:
            rectangles[node.index] = (x, y, rect_width, rect_height)
            return True

        if node.horizontal:
            left_width = int(
                math.floor(
                    rect_width * node.left.ratio / node.ratio + 0.5
                )
            )
            if left_width < 1 or left_width >= rect_width:
                return False
            return (
                place(
                    node.left,
                    x,
                    y,
                    left_width,
                    rect_height,
                )
                and place(
                    node.right,
                    x + left_width,
                    y,
                    rect_width - left_width,
                    rect_height,
                )
            )

        top_height = int(
            math.floor(
                rect_height * node.ratio / node.left.ratio + 0.5
            )
        )
        if top_height < 1 or top_height >= rect_height:
            return False
        return (
            place(
                node.left,
                x,
                y,
                rect_width,
                top_height,
            )
            and place(
                node.right,
                x,
                y + top_height,
                rect_width,
                rect_height - top_height,
            )
        )

    if not place(root, 0, 0, width, height):
        return None
    return height, rectangles


def _bric_max_scale_error(log_scales):
    """Penalize the worst relative outlier, independent of the overall scale."""
    center = statistics.median(log_scales)
    return max(max(log_scales) - center, center - min(log_scales)) ** 2


def _bric_preferred_areas(preferred):
    areas = tuple(width * height for width, height, _ in preferred)
    return areas, sum(areas)


def _bric_objective_breakdown(
    rectangles,
    photo_height,
    width,
    preferred,
    title_area,
    title_height,
    target_height,
    preferred_areas=None,
    total_preferred_area=None,
):
    if preferred_areas is None or total_preferred_area is None:
        preferred_areas, total_preferred_area = _bric_preferred_areas(
            preferred
        )
    actual_areas = [
        rectangles[index][2] * rectangles[index][3]
        for index in range(len(preferred))
    ]
    total_actual_area = sum(actual_areas)
    if total_preferred_area <= 0 or total_actual_area <= 0:
        return None

    relative_area_error = 0.0
    log_scales = []
    scale_extreme_error = 0.0
    aspect_rounding_error = 0.0
    for index, (preferred_width, preferred_height, _) in enumerate(preferred):
        rect_width, rect_height = rectangles[index][2:]
        scale_x = rect_width / preferred_width
        scale_y = rect_height / preferred_height
        log_scale_x = math.log(scale_x)
        log_scale_y = math.log(scale_y)
        log_scale = (log_scale_x + log_scale_y) / 2.0
        log_scales.append(log_scale)

        preferred_share = preferred_areas[index] / total_preferred_area
        actual_share = actual_areas[index] / total_actual_area
        relative_area_error += math.log(actual_share / preferred_share) ** 2
        scale_extreme_error += max(
            0.0,
            abs(log_scale) - math.log(2.0),
        ) ** 2
        aspect_rounding_error += (log_scale_x - log_scale_y) ** 2

    count = len(preferred)
    relative_area_error /= count
    scale_extreme_error /= count
    aspect_rounding_error /= count
    mean_log_scale = sum(log_scales) / count
    global_scale_error = (
        1.25 * max(0.0, -mean_log_scale)
        + max(0.0, mean_log_scale)
    ) ** 2

    canvas_height = title_height + photo_height
    # At fixed width, reciprocal aspect-ratio deviations cost the same.
    canvas_error = math.log(canvas_height / target_height) ** 2
    canvas_area = width * canvas_height
    unused_area = max(
        0.0,
        (canvas_area - title_area - total_actual_area) / canvas_area,
    )
    max_scale_error = _bric_max_scale_error(log_scales)
    score = (
        _BRIC_OBJECTIVE_WEIGHTS['E_area'] * relative_area_error
        + _BRIC_OBJECTIVE_WEIGHTS['E_scale'] * global_scale_error
        + _BRIC_OBJECTIVE_WEIGHTS['E_canvas'] * canvas_error
        + _BRIC_OBJECTIVE_WEIGHTS['E_max'] * max_scale_error
        + _BRIC_OBJECTIVE_WEIGHTS['E_extreme'] * scale_extreme_error
        + _BRIC_OBJECTIVE_WEIGHTS['E_unused'] * unused_area
        + _BRIC_OBJECTIVE_WEIGHTS['E_round'] * aspect_rounding_error
    )
    components = {
        'E_area': relative_area_error,
        'E_scale': global_scale_error,
        'E_canvas': canvas_error,
        'E_max': max_scale_error,
        'E_extreme': scale_extreme_error,
        'E_unused': unused_area,
        'E_round': aspect_rounding_error,
    }
    return {
        'score': score,
        'components': components,
        'weighted_components': {
            name: _BRIC_OBJECTIVE_WEIGHTS[name] * value
            for name, value in components.items()
        },
    }


def _bric_score(
    root,
    width,
    preferred,
    title_area,
    title_height,
    target_height,
    preferred_areas=None,
    total_preferred_area=None,
):
    layout = _bric_layout(root, width)
    if layout is None:
        return None
    photo_height, rectangles = layout
    if len(rectangles) != len(preferred):
        return None

    breakdown = _bric_objective_breakdown(
        rectangles,
        photo_height,
        width,
        preferred,
        title_area,
        title_height,
        target_height,
        preferred_areas,
        total_preferred_area,
    )
    if breakdown is None:
        return None
    return breakdown['score'], photo_height, rectangles


def _bric_rank(
    root,
    width,
    preferred,
    title_area,
    title_height,
    target_height,
    preferred_areas=None,
    total_preferred_area=None,
):
    score_result = _bric_score(
        root,
        width,
        preferred,
        title_area,
        title_height,
        target_height,
        preferred_areas,
        total_preferred_area,
    )
    if score_result is None:
        return None, None
    score, height, rectangles = score_result
    return (score, height, _bric_tree_key(root)), rectangles


def _bric_improve(
    root,
    width,
    preferred,
    title_area,
    title_height,
    target_height,
    preferred_areas=None,
    total_preferred_area=None,
    max_passes=2,
):
    rank, rectangles = _bric_rank(
        root,
        width,
        preferred,
        title_area,
        title_height,
        target_height,
        preferred_areas,
        total_preferred_area,
    )
    if rank is None:
        return root, None, None, True

    converged = False
    for _ in range(max_passes):
        best_root = root
        best_rank = rank
        best_rectangles = rectangles
        for candidate in _bric_neighbors(root):
            candidate_rank, candidate_rectangles = _bric_rank(
                candidate,
                width,
                preferred,
                title_area,
                title_height,
                target_height,
                preferred_areas,
                total_preferred_area,
            )
            if candidate_rank is not None and candidate_rank < best_rank:
                best_root = candidate
                best_rank = candidate_rank
                best_rectangles = candidate_rectangles
        if best_root is root:
            converged = True
            break
        root = best_root
        rank = best_rank
        rectangles = best_rectangles
    return root, rank, rectangles, converged


def _bric_initial_trees(orders, ratios, preferred, width, photo_height):
    yield from _bric_grid_trees(preferred, width)
    yield from _bric_orientation_trees(preferred, width, photo_height)
    for order_index, order in enumerate(orders):
        yield _bric_build_tree(order, ratios, random.Random(9127 + order_index))
        if order_index >= 4:
            yield _bric_build_incremental_tree(
                order, ratios, random.Random(19211 + order_index)
            )


def _bric_orders(preferred):
    ratios = [spec[2] for spec in preferred]
    orders = [
        list(range(len(preferred))),
        sorted(
            range(len(preferred)),
            key=lambda index: (
                -preferred[index][0] * preferred[index][1],
                index,
            ),
        ),
        sorted(
            range(len(preferred)),
            key=lambda index: (ratios[index], index),
        ),
        sorted(
            range(len(preferred)),
            key=lambda index: (-ratios[index], index),
        ),
    ]
    for offset in range(4):
        order = list(range(len(preferred)))
        random.Random(73129 + offset).shuffle(order)
        orders.append(order)
    return ratios, orders


def _bric_preferred(pics, preferred_pixels, unit_width, keep_aspect):
    preferred = []
    for picture, (pixel_width, pixel_height) in zip(pics, preferred_pixels):
        original_width = picture.orig_w
        original_height = picture.orig_h
        if original_width <= 0 or original_height <= 0:
            raise ValueError('source image dimensions must be positive')
        if keep_aspect:
            if picture.type == 1:
                preferred_scale = unit_width / original_width
            elif picture.type == 2:
                preferred_scale = unit_width / original_height
            else:
                preferred_scale = (
                    2 * unit_width / max(original_width, original_height)
                )
            preferred_width = original_width * preferred_scale
            preferred_height = original_height * preferred_scale
            ratio = original_width / original_height
        else:
            preferred_width = pixel_width
            preferred_height = pixel_height
            ratio = preferred_width / preferred_height
        if preferred_width <= 0 or preferred_height <= 0 or ratio <= 0:
            raise ValueError(
                'BRIC preferred image dimensions must be positive'
            )
        preferred.append((preferred_width, preferred_height, ratio))
    return preferred


def _bric_search(
    orders,
    ratios,
    preferred,
    width,
    photo_height,
    title_area,
    title_height,
    target_height,
    preferred_areas,
    total_preferred_area,
    initial_passes=2,
    refinement_passes=0,
    refine_top_k=None,
):
    best_root = None
    best_rank = None
    best_rectangles = None
    initial_trees = _bric_initial_trees(
        orders, ratios, preferred, width, photo_height
    )

    if refine_top_k is None:
        for root in initial_trees:
            improved = _bric_improve(
                root,
                width,
                preferred,
                title_area,
                title_height,
                target_height,
                preferred_areas,
                total_preferred_area,
                max_passes=initial_passes,
            )
            improved_root, rank, rectangles = improved[:3]
            if rank is not None and (
                best_rank is None or rank < best_rank
            ):
                best_root = improved_root
                best_rank = rank
                best_rectangles = rectangles
                if rank[0] == 0:
                    break  # All objective terms are nonnegative.
        return best_root, best_rank, best_rectangles

    candidates = []
    for initial_index, root in enumerate(initial_trees):
        improved_root, rank, rectangles, converged = _bric_improve(
            root,
            width,
            preferred,
            title_area,
            title_height,
            target_height,
            preferred_areas,
            total_preferred_area,
            max_passes=initial_passes,
        )
        if rank is None:
            continue
        candidates.append(
            (rank, initial_index, improved_root, rectangles, converged)
        )
        if best_rank is None or rank < best_rank:
            best_root = improved_root
            best_rank = rank
            best_rectangles = rectangles
            if rank[0] == 0:
                return best_root, best_rank, best_rectangles

    selected = sorted(
        candidates,
        key=lambda candidate: (candidate[0], candidate[1]),
    )[:refine_top_k]
    for _rank, _initial_index, root, _rectangles, converged in selected:
        if converged:
            continue
        refined = _bric_improve(
            root,
            width,
            preferred,
            title_area,
            title_height,
            target_height,
            preferred_areas,
            total_preferred_area,
            max_passes=refinement_passes,
        )
        refined_root, rank, rectangles = refined[:3]
        if rank is not None and (best_rank is None or rank < best_rank):
            best_root = refined_root
            best_rank = rank
            best_rectangles = rectangles
    return best_root, best_rank, best_rectangles


def _bric_strips(node, horizontal):
    """Flatten parallel cuts so adjacent strips can be shuffled together."""
    if node.index is not None or node.horizontal != horizontal:
        yield node
    else:
        yield from _bric_strips(node.left, horizontal)
        yield from _bric_strips(node.right, horizontal)


def _bric_cross_cut(strips, horizontal, rng):
    # Split each strip at a nearby boundary, so the two halves can be
    # shuffled independently without significantly changing image scales.
    fraction = rng.uniform(0.3, 0.7)
    first, second, splits = [], [], []
    for strip in strips:
        cells = list(_bric_strips(strip, not horizontal))
        rng.shuffle(cells)
        cut = max(1, min(len(cells) - 1, round(len(cells) * fraction)))
        part = _bric_join(cells[:cut], not horizontal)
        splits.append(strip.ratio / part.ratio if horizontal else part.ratio / strip.ratio)
        first.append(part)
        second.append(_bric_join(cells[cut:], not horizontal))
    if max(splits) - min(splits) > 0.05:
        return None
    return _bric_join(first, horizontal), _bric_join(second, horizontal)


def _bric_rearrange(root, rng):
    if root.index is not None:
        return root

    horizontal = root.horizontal
    strips = list(_bric_strips(root, horizontal))
    rng.shuffle(strips)
    parts = None
    if all(strip.index is None for strip in strips):
        parts = _bric_cross_cut(strips, horizontal, rng)
    if parts is not None:
        left, right = parts
        horizontal = not horizontal
    else:
        cut = rng.randrange(1, len(strips))
        left = _bric_join(strips[:cut], horizontal)
        right = _bric_join(strips[cut:], horizontal)
    return _bric_merge(
        _bric_rearrange(left, rng), _bric_rearrange(right, rng), horizontal
    )


def _bric_alignment(rectangles, width, height):
    """Penalize internal edges that line up over much of the photo region."""
    vertical, horizontal = {}, {}
    for x, y, w, h in rectangles.values():
        if x:
            vertical[x] = vertical.get(x, 0) + h
        if y:
            horizontal[y] = horizontal.get(y, 0) + w
    return (
        sum((length / height) ** 2 for length in vertical.values())
        + sum((length / width) ** 2 for length in horizontal.values())
    )


def _bric_seams(rectangles, width, height):
    """Count near-continuations across a cut, in both directions."""
    starts = {}
    ends = []
    for x, y, w, h in rectangles.values():
        if x:
            starts.setdefault(('v', y), []).append(x)
            ends.append(('v', y + h, x))
        if y:
            starts.setdefault(('h', x), []).append(y)
            ends.append(('h', x + w, y))
    # A cross counts twice. Disconnected segments have no shared endpoint.
    radius = 0.10 * math.sqrt(width * height / len(rectangles))
    penalty = 0.0
    for direction, cut, pos in ends:
        following = starts.get((direction, cut))
        if following:
            gap = min(abs(pos - other) for other in following)
            penalty += max(0.0, 1 - gap / radius)
    return penalty / len(rectangles)


def _bric_stagger_score(rectangles, width, height, preferred):
    scales = [
        math.sqrt(rectangles[i][2] * rectangles[i][3] / (w * h))
        for i, (w, h) in enumerate(preferred)
    ]
    cv = statistics.pstdev(scales) / statistics.mean(scales)
    worst = math.sqrt(_bric_max_scale_error([math.log(s) for s in scales]))
    # Keep the original alignment term for long, interrupted lines.
    # One extra near-crossing per 36 photos costs about as much as
    # two percentage points of CV (two continuations per crossing).
    return (
        _bric_alignment(rectangles, width, height)
        + 4 * _bric_seams(rectangles, width, height)
        + 12 * cv + 5 * worst
    )


def _bric_shuffle_layout(root, width, height, rectangles, seed, preferred=None):
    rng = random.Random(seed)
    best = height, rectangles
    best_root = root

    def score(rects, photo_height):
        if preferred is None:
            return _bric_alignment(rects, width, photo_height)
        return _bric_stagger_score(rects, width, photo_height, preferred)

    best_score = score(rectangles, height)
    attempt_count = _BRIC_SHUFFLE_ATTEMPTS
    if preferred is not None:
        attempt_count += _BRIC_STAGGER_REFINEMENT_ATTEMPTS
    for attempt in range(attempt_count):
        if attempt < _BRIC_SHUFFLE_ATTEMPTS:
            tree = _bric_rearrange(root, rng)
        else:
            # Refine one subtree while retaining the other staggered cuts.
            path = rng.choice(list(_bric_leaf_paths(best_root)))
            if len(path) < 2:
                continue
            path = path[:rng.randrange(1, len(path))]
            subtree = _bric_node_at(best_root, path)
            tree = _bric_replace(best_root, path, _bric_rearrange(subtree, rng))
        layout = _bric_layout(tree, width)
        if layout is None:
            continue
        new_height, candidate = layout
        if abs(new_height - height) > height * 0.03:
            continue
        if any(
            abs(candidate[i][axis] - rect[axis]) > rect[axis] * 0.08
            for i, rect in rectangles.items() for axis in (2, 3)
        ):
            continue
        value = score(candidate, new_height)
        if value < best_score or (preferred is None and value == best_score):
            best_score = value
            best_root = tree
            best = layout
    return best


def BRIC_method(
    pics,
    W,
    area_tol=0.0,
    keep_aspect=False,
    title_pic=None,
    resample=True,
    *,
    shuffle=False,
    seed=None,
    stagger=False,
):
    if stagger and not shuffle:
        raise ValueError('stagger requires shuffle=True')
    if type(W) is not int or W <= 0:
        raise ValueError('BRIC requires a positive integer collage width')
    if not pics:
        raise ValueError('BRIC requires at least one source image')

    for picture in pics:
        if picture.orig_w <= 0 or picture.orig_h <= 0:
            raise ValueError('source image dimensions must be positive')

    title_area = 0
    title_height = 0
    if title_pic is not None:
        title_width = title_pic.orig_w
        title_height = title_pic.orig_h
        if title_width <= 0 or title_height <= 0:
            raise ValueError('title dimensions must be positive')
        if title_width > W:
            raise ValueError('title box width exceeds the collage width')
        title_area = title_width * title_height

    preferred_pixels, unit_width = calculate_preferred_sizes(
        pics,
        W,
        area_tol=area_tol,
        keep_aspect=keep_aspect,
        reserved_area=title_area,
    )

    preferred = _bric_preferred(
        pics, preferred_pixels, unit_width, keep_aspect
    )

    ratios, orders = _bric_orders(preferred)
    preferred_areas, total_preferred_area = _bric_preferred_areas(
        preferred
    )

    # Use the nominal area before pixel rounding, including the fixed title.
    target_height = ((W ** 2 - title_area) * (1 - area_tol) + title_area) / W
    photo_height = max(1, target_height - title_height)
    best_root, best_rank, best_rectangles = _bric_search(
        orders,
        ratios,
        preferred,
        W,
        photo_height,
        title_area,
        title_height,
        target_height,
        preferred_areas,
        total_preferred_area,
    )

    if best_rectangles is None:
        raise ValueError(
            'BRIC could not produce a positive-pixel layout at this width'
        )

    photo_height = best_rank[1]
    if shuffle:
        photo_height, best_rectangles = _bric_shuffle_layout(
            best_root, W, photo_height, best_rectangles, seed,
            preferred_pixels if stagger else None,
        )

    for index, picture in enumerate(pics):
        x, y, image_width, image_height = best_rectangles[index]
        picture.x = int(x)
        picture.y = int(y + title_height)
        picture.w = int(image_width)
        picture.h = int(image_height)
        if resample:
            picture.p = picture.orig_p.resize(
                (picture.w, picture.h),
                PIL.Image.LANCZOS,
            )

    output_pics = list(pics)
    if title_pic is not None:
        title_pic.x = (W - title_pic.orig_w) // 2
        title_pic.y = 0
        title_pic.w = title_pic.orig_w
        title_pic.h = title_pic.orig_h
        title_pic.p = title_pic.orig_p
        output_pics.append(title_pic)
    return output_pics, photo_height + title_height


