import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image, ImageFont

from JKcollage import rendering, title, validate_title_width


class TestTitle(unittest.TestCase):
    def test_title_renders_using_the_font_bounding_box(self):
        font = ImageFont.load_default()
        with mock.patch.object(
            ImageFont, 'truetype', return_value=font
        ) as load_font:
            image = title('Namco Arcade Classics', 'unused-font-path', 24)

        load_font.assert_called_once_with('unused-font-path', 24)
        self.assertEqual(image.mode, 'RGB')
        self.assertGreater(image.width, 0)
        self.assertGreater(image.height, 0)

    def test_title_must_fit_the_collage_width(self):
        class TitleImage:
            width = 1302

        with self.assertRaisesRegex(ValueError, '1302 px.*1000 px'):
            validate_title_width(TitleImage(), 1000)

        validate_title_width(TitleImage(), 1302)


class TestDrawResult(unittest.TestCase):
    def test_normal_rendering_does_not_load_a_font_and_preserves_pixels(self):
        first_image = Image.new('RGB', (2, 2), 'red')
        second_image = Image.new('RGB', (1, 2), 'blue')
        pictures = [
            SimpleNamespace(x=1, y=1, w=2, h=2, p=first_image),
            SimpleNamespace(x=3, y=0, w=1, h=2, p=second_image),
        ]

        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'collage.png'
            font_name = str(Path(root) / 'missing-font.ttf')
            with mock.patch.object(
                ImageFont, 'truetype'
            ) as load_font:
                rendering.draw_result(
                    pictures,
                    4,
                    5,
                    str(output),
                    bg='white',
                    display_result=False,
                    frame_only=False,
                    frame_width=2,
                    font_size=16,
                    font_name=font_name,
                )

            load_font.assert_not_called()
            expected = Image.new('RGB', (5, 4), 'white')
            expected.paste(first_image, (1, 1))
            expected.paste(second_image, (3, 0))
            with Image.open(output) as actual:
                self.assertEqual(actual.size, (5, 4))
                self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_frame_rendering_loads_the_selected_font_once(self):
        pictures = [
            SimpleNamespace(x=0, y=0, w=20, h=20, type=1),
            SimpleNamespace(x=20, y=0, w=20, h=20, type=2),
            SimpleNamespace(x=40, y=0, w=20, h=20, type=3),
        ]
        font = ImageFont.load_default()

        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'frames.png'
            with mock.patch.object(
                ImageFont, 'truetype', return_value=font
            ) as load_font:
                rendering.draw_result(
                    pictures,
                    20,
                    60,
                    str(output),
                    bg='white',
                    display_result=False,
                    frame_only=True,
                    frame_width=2,
                    font_size=14,
                    font_name='selected-font.ttf',
                )

        load_font.assert_called_once_with('selected-font.ttf', 14)

    def test_missing_fonts_still_fail_when_required(self):
        picture = SimpleNamespace(
            x=0,
            y=0,
            w=20,
            h=20,
            type=1,
            p=Image.new('RGB', (20, 20), 'red'),
        )
        with tempfile.TemporaryDirectory() as root:
            missing_font = str(Path(root) / 'missing-font.ttf')
            with self.assertRaises(OSError):
                rendering.draw_result(
                    [picture],
                    20,
                    20,
                    str(Path(root) / 'frames.png'),
                    bg='white',
                    display_result=False,
                    frame_only=True,
                    frame_width=2,
                    font_size=14,
                    font_name=missing_font,
                )
            with self.assertRaises(OSError):
                title('Requires a font', missing_font, 14)
