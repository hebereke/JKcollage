import math
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont


def _resize_layout_images(pics):
    for picture in pics:
        picture.p = picture.orig_p.resize(
            (picture.w, picture.h),
            PIL.Image.LANCZOS,
        )


def draw_result(pics, H, W, output, *,\
    bg, display_result, frame_only, frame_width, font_size, font_name):
    im = PIL.Image.new('RGB', (W, H), bg)
    draw = PIL.ImageDraw.Draw(im)
    font = (
        PIL.ImageFont.truetype(font_name, font_size)
        if frame_only
        else None
    )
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
    im0 = PIL.Image.new('RGB', (0, 0), 'white')
    draw0 = PIL.ImageDraw.Draw(im0)
    text_left, text_top, text_right, text_bottom = draw0.textbbox((0, 0), text, font = font)
    text_width = text_right - text_left
    text_height = text_bottom - text_top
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
