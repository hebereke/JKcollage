def validate_layout_geometry(pics, width, height):
    if not isinstance(width, int) or width <= 0:
        raise ValueError('canvas width must be a positive integer')
    if not isinstance(height, int) or height <= 0:
        raise ValueError('canvas height must be a positive integer')
    if len({id(picture) for picture in pics}) != len(pics):
        raise ValueError('layout contains a duplicated image')

    for picture in pics:
        values = (picture.x, picture.y, picture.w, picture.h)
        if any(not isinstance(value, int) for value in values):
            raise ValueError('layout coordinates and dimensions must be integers')
        if picture.w <= 0 or picture.h <= 0:
            raise ValueError('layout image dimensions must be positive')
        if picture.x < 0 or picture.y < 0:
            raise ValueError('layout image coordinates must be non-negative')
        if picture.x + picture.w > width or picture.y + picture.h > height:
            raise ValueError('layout image extends outside the canvas')

    for index, first in enumerate(pics):
        for second in pics[index + 1:]:
            if (
                first.x < second.x + second.w
                and second.x < first.x + first.w
                and first.y < second.y + second.h
                and second.y < first.y + first.h
            ):
                raise ValueError('layout contains overlapping images')


