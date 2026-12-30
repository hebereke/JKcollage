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


