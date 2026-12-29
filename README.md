# JKcollage

JKcollage creates a collage from JPEG CD-jacket images in one or more folders. It resizes the images to a common scale, packs them into a fixed-width layout, and saves the result.

## Requirements

Install the Python dependencies:

```shell
python -m pip install Pillow PuLP ortools
```

## Usage

Run the script from the repository root:

```shell
python JKcollage/JKcollage.py [options] FOLDER [FOLDER ...]
```

For example, create a 1000-pixel-wide collage using MaxRects:

```shell
python JKcollage/JKcollage.py --width 1000 --method MaxRects --output Cover.jpg "path/to/Images"
```

To include images in subfolders and preserve their original aspect ratios:

```shell
python JKcollage/JKcollage.py --recursive --keep_aspect --method CP-SAT --time_limit 600 "path/to/Images"
```

Only `.jpg` files are searched for. By default, the search is limited to the top level of each supplied folder. Use `--recursive` to search its subfolders too.

## Packing methods

`--method` accepts:

| Method | Description |
| --- | --- |
| `BL` | Fast bottom-left heuristic; this is the default. |
| `MaxRects` | Fast heuristic that tries several image orderings and keeps its best layout. |
| `CP-SAT` | OR-Tools constraint solver that minimizes collage height, using a MaxRects layout as a hint. |
| `PuLP` | PuLP/CBC mixed-integer solver that minimizes collage height. |

`CP-SAT` and `PuLP` can take a long time on larger image sets. Use `--time_limit SECONDS` to bound solver time; the default is `0`, meaning no time limit. If CP-SAT reaches the limit with a feasible result, it returns its best result; if it has not found one, it uses the MaxRects layout. PuLP returns its best feasible solution when available.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `--width`, `-w` | `500` | Output collage width in pixels. |
| `--area_tol` | `0.0` | Controls image sizing relative to the nominal area target. Must be in `[0, 1)`; larger values reduce normalized image sizes. |
| `--image_num` | all found images | Limit how many discovered images are used. |
| `--output` | `JKcollage.jpg` | Output image path. |
| `--recursive`, `-r` | off | Search the supplied folders recursively. |
| `--keep_aspect` | off | Preserve each image's aspect ratio when resizing. |
| `--method` | `BL` | Packing method: `BL`, `MaxRects`, `CP-SAT`, or `PuLP`. |
| `--time_limit` | `0` | Maximum solver time in seconds for `CP-SAT` or `PuLP`; `0` means unlimited. |
| `--title` | off | Add a title box at a randomly selected position among the images. |
| `--title_text` | `JKcollage` | Text for the title box. |
| `--title_size` | `12` | Title font size. The title box must fit within `--width`. |
| `--title_font` | Windows script font path | Font file used for the title and frame labels. Specify a valid font path on non-Windows systems. |
| `--frame_only` | off | Draw labeled image frames instead of pasting the images. |
| `--frame_width` | `0` | Frame line width in pixels. |
| `--background_color` | `white` | Background color. |
| `--display_result` | off | Open the saved result using the system image viewer. |

Use `--help` to see the full command-line help.
