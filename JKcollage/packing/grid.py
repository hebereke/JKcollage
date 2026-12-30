def _grid_plan(columns, squares, portraits, landscapes):
    """Find the first feasible height and the tiles needed along its edges."""
    area = 4 * squares + 2 * (portraits + landscapes)
    across = columns // 2
    lower_bound = (area + columns - 1) // columns
    # Even a single stack uses at most two rows per tile.
    for rows in range(lower_bound, 2 * (squares + portraits + landscapes) + 1):
        down = rows // 2
        right = min(portraits, down) if columns % 2 else 0
        bottom = min(landscapes, across) if rows % 2 else 0
        vertical = portraits - right
        horizontal = landscapes - bottom
        # Each interior 2x2 block holds a square or two parallel dominoes.
        blocks = squares + (vertical + 1) // 2 + (horizontal + 1) // 2
        if blocks <= across * down:
            return rows, right, bottom, False

        # An odd-by-odd board can pair the two leftover dominoes with
        # one from each edge in a 3x3 corner, leaving its center empty.
        if (
            columns % 2 and rows % 2 and vertical % 2 and horizontal % 2
            and blocks == across * down + 1
        ):
            return rows, right - 1, bottom - 1, True
    raise ValueError('Grid tiles do not fit the collage width')


def _grid_pack_tiles(groups, columns, unit, left, top):
    squares, portraits, landscapes = groups
    rows, right, bottom, corner = _grid_plan(
        columns, len(squares), len(portraits), len(landscapes)
    )

    def place(picture, x, y):
        picture.x = left + x * unit
        picture.y = top + y * unit

    vertical = iter(portraits)
    horizontal = iter(landscapes)
    for j in range(right):
        place(next(vertical), columns - 1, 2 * j)
    for i in range(bottom):
        place(next(horizontal), 2 * i, rows - 1)
    if corner:
        x, y = columns - 3, rows - 3
        place(next(horizontal), x, y)
        place(next(vertical), x + 2, y)
        place(next(horizontal), x + 1, y + 2)
        place(next(vertical), x, y + 1)

    # Fill from the top left. The corner, when used, occupies the last block.
    across = columns // 2
    block = 0
    for picture in squares:
        place(picture, 2 * (block % across), 2 * (block // across))
        block += 1
    for pictures, dx, dy in ((vertical, 1, 0), (horizontal, 0, 1)):
        for picture in pictures:
            x, y = 2 * (block % across), 2 * (block // across)
            place(picture, x, y)
            other = next(pictures, None)
            if other is not None:
                place(other, x + dx, y + dy)
            block += 1
    return rows * unit


def Grid_method(pics, W, title_pic=None):
    """Place fixed-size jackets on a grid, with an optional centered header."""
    if type(W) is not int or W <= 0:
        raise ValueError('Grid requires a positive integer collage width')
    if not pics:
        raise ValueError('Grid requires at least one source image')
    output = list(pics)
    if title_pic is not None:
        output.append(title_pic)
    for picture in output:
        if any(type(d) is not int or d <= 0 for d in (picture.w, picture.h)):
            raise ValueError('Grid requires positive integer image dimensions')
        if picture.w > W:
            raise ValueError('image width exceeds the collage width')

    top = 0
    if title_pic is not None:
        title_pic.x = (W - title_pic.w) // 2
        title_pic.y = 0
        top = title_pic.h

    sizes = {(p.w, p.h) for p in pics}
    unit = min(min(w, h) for w, h in sizes)
    shapes = [(2 * unit, 2 * unit), (unit, 2 * unit), (2 * unit, unit)]
    if len(sizes) > 1 and sizes.issubset(shapes):
        columns = W // unit
        groups = [[p for p in pics if (p.w, p.h) == shape] for shape in shapes]
        height = _grid_pack_tiles(groups, columns, unit, (W % unit) // 2, top)
    else:
        # Identical jackets fit exactly. Arbitrary ratios keep their pixel
        # dimensions and are centered inside a common bounding cell.
        cell_w = max(w for w, h in sizes)
        cell_h = max(h for w, h in sizes)
        columns = W // cell_w
        left = (W - min(columns, len(pics)) * cell_w) // 2
        for i, picture in enumerate(pics):
            row, col = divmod(i, columns)
            picture.x = left + col * cell_w + (cell_w - picture.w) // 2
            picture.y = top + row * cell_h + (cell_h - picture.h) // 2
        height = ((len(pics) + columns - 1) // columns) * cell_h
    return output, top + height


