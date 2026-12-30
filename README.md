# JKcollage

JKcollage creates cover artwork from JPEG CD-jacket images in one or more
folders. It resizes the images and packs them into a collage with the requested
output width.

## Requirements

Install the Python dependencies:

```shell
python -m pip install Pillow PuLP ortools
```

BRIC adds no dependencies; it uses the Python standard library and Pillow.

## Usage

Run the script from the repository root:

```shell
python JKcollage/JKcollage.py [options] FOLDER [FOLDER ...]
```

Use the deterministic BRIC method with a 1000-pixel output width:

```shell
python JKcollage/JKcollage.py --width 1000 --method BRIC --output Cover.jpg "path/to/Images"
```

Search subfolders, preserve each source aspect ratio, and reserve an unchanged
title at the top:

```shell
python JKcollage/JKcollage.py --recursive --keep_aspect --method BRIC --title --title_text "Compilation" "path/to/Images"
```

Only `.jpg` files are searched for. By default, the search is limited to the
top level of each supplied folder. Use `--recursive` to search subfolders too.

## Packing methods

`--method` accepts:

| Method | Description |
| --- | --- |
| `BL` | Fast bottom-left heuristic; this is the default. |
| `MaxRects` | Fast heuristic that tries several image orderings and keeps its best layout. |
| `CP-SAT` | OR-Tools constraint solver that minimizes collage height, using a MaxRects layout as a hint. |
| `PuLP` | PuLP/CBC mixed-integer solver that minimizes collage height. |
| `BRIC` | Deterministic recursive composition using a binary partition tree and variable image sizes. |

BL, MaxRects, CP-SAT, and PuLP receive fixed image dimensions calculated by
`norm()` before packing. BRIC instead treats those normalized dimensions as
preferred sizes. It calculates final dimensions as part of the tree layout,
then resizes each original image once. This allows images to have different
scales while seeking a balanced composition.

### BRIC layout and scoring

Each leaf in the binary tree represents one source image. An internal node
combines its two child rectangles either side by side or top to bottom. For
child aspect ratios `r1` and `r2`, the parent aspect ratio is `r1 + r2` for a
side-by-side split and `1 / (1/r1 + 1/r2)` for a top-to-bottom split. The root
fills the requested photo-region width; shared integer split boundaries keep
the layout gap-free and non-overlapping.

BRIC builds balanced and incremental candidate trees from several
deterministic image orders, then tries orientation flips, child swaps, and
local tree rotations. It keeps the candidate with the lowest score:

```text
score = 0.40 * E_area
      + 0.30 * E_scale
      + 0.20 * E_extreme
      + 0.05 * E_unused
      + 0.05 * E_round
```

The terms are:

* `E_area`: mean squared log deviation between each image's share of the
  realized photo area and its share of the preferred area.
* `E_scale`: squared deviation of the mean log scale from the preferred scale
  of `1`. The mean-log penalty for under-scaling is multiplied by `1.25`
  before squaring.
* `E_extreme`: mean squared penalty for an image scale outside the range
  `0.5x` to `2x` its preferred size.
* `E_unused`: fraction of the output canvas not covered by image pixels. With
  no title the recursive photo region is fully occupied; a title band can
  leave unused space beside the title.
* `E_round`: mean squared log difference between width and height scale
  factors, penalizing aspect-ratio error introduced by integer pixel rounding.

The preferred sizes use the existing portrait, landscape, and square
classification. Without `--keep_aspect`, their target shapes are portrait
`1 x 2`, landscape `2 x 1`, and square `2 x 2`. With `--keep_aspect`, each
source ratio is used instead. All final dimensions are integers; aspect ratios
can differ by unavoidable pixel rounding.

BRIC handles `--title` as a fixed-height, full-width band above the photo
layout. The title is centered in that band and keeps its rendered width and
height; it is not resized or included as a resizable tree leaf. Its area is
reserved when computing preferred photo sizes. This can leave blank space
beside the title.

The BRIC implementation is an independent, heuristic variant. The referenced
Python implementation uses a fixed balanced tree with alternating split
orientations and solves its size constraints; its integer-size option uses a
MIP solver to reduce aspect-ratio error. JKcollage searches multiple seeded
balanced trees and locally improves them using the weighted score above. It
does not use NumPy or MIP, and it does not claim a globally optimal tree.

BRIC's local search evaluates multiple candidate trees and grows roughly
quadratically with the number of images. It is intended for collections of
tens or hundreds of images; much larger collections take longer. BRIC is a
heuristic and does not use `--time_limit`. At very small widths it may reject
inputs if preferred sizes round to zero or no positive-pixel partition exists.

`CP-SAT` and `PuLP` can take a long time on larger image sets. Use
`--time_limit SECONDS` to bound their solver time; the default is `0`, meaning
no time limit. CP-SAT returns its best feasible result, or the MaxRects layout
if it finds no solution before the limit. PuLP returns its best feasible
solution when available.

## Layout statistics

Pass `--stats` to print layout statistics after a successful layout calculation.
The option is disabled by default and does not change the selected layout or
the generated image.

```shell
python JKcollage/JKcollage.py --method BRIC --stats --width 1000 --output Cover.jpg "path/to/Images"
```

The report uses the final integer image rectangles and canvas dimensions. For
example (the numbers are illustrative):

```text
Layout statistics
Packing method: BRIC
Number of CD jacket images: 3
Canvas: 1000 x 720 px
Canvas area: 720000 px^2
CD jacket image area: 442500 px^2
Title area: 0 px^2
Total occupied area: 442500 px^2
Packing efficiency: 61.46%
Wasted area: 277500 px^2
Waste ratio: 38.54%
Relative image scale variation: 8.31%
Minimum relative image scale: 0.9100x
Maximum relative image scale: 1.1300x
Layout calculation elapsed time: 0.021234 seconds
```

Canvas area is `width * height`. CD jacket image area is the sum of the final
image rectangle areas; title area is reported separately. Total occupied area
is image area plus title area. Packing efficiency is occupied area divided by
canvas area, and wasted area and waste ratio are the remaining area and its
percentage of the canvas. Layout geometry is validated before these values are
calculated.

Relative image scale for each jacket is the square root of its final area
divided by its preferred area. Preferred areas follow the existing
normalization rules, including image classification, `--keep_aspect`,
`--area_tol`, and reserved title area. The report shows the population
coefficient of variation of these scales, plus their minimum and maximum. The
title is excluded from the image count and scale measurements, but included in
occupied area.

Fixed-size methods (`BL`, `MaxRects`, `CP-SAT`, and `PuLP`) normally have zero
relative scale variation because their final image dimensions equal their
preferred dimensions. BRIC can change image sizes as part of its variable-size
layout; compare its scale variation and minimum/maximum scales alongside
packing efficiency when evaluating size balance. A high packing efficiency
alone does not guarantee a visually balanced collage.

For `CP-SAT` and `PuLP`, the report also includes solver status and, when
available, an objective bound and optimality gap. If CP-SAT falls back to
MaxRects, the actual fallback is shown. Heuristic methods do not claim
optimality. The elapsed time uses `time.perf_counter()` and measures
normalization plus layout/model/solver work: it begins immediately before
normalization for fixed-size methods or the BRIC layout call, and ends when
placement is complete. It excludes directory scanning, image decoding, title
rendering, final image resampling, collage rendering, saving, and viewer
startup.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `--width`, `-w` | `500` | Output collage width in pixels. |
| `--area_tol` | `0.0` | Controls preferred image sizing relative to the nominal area target. Must be in `[0, 1)`; larger values reduce preferred sizes. BRIC may adjust final sizes to balance the tree. |
| `--image_num` | all found images | Limit how many discovered images are used. |
| `--output` | `JKcollage.jpg` | Output image path. |
| `--recursive`, `-r` | off | Search the supplied folders recursively. |
| `--keep_aspect` | off | Preserve each source image's aspect ratio when resizing. |
| `--method` | `BL` | Packing method: `BL`, `MaxRects`, `CP-SAT`, `PuLP`, or `BRIC`. |
| `--time_limit` | `0` | Maximum solver time in seconds for `CP-SAT` or `PuLP`; `0` means unlimited. Does not affect BRIC. |
| `--stats` | off | Report validated geometry, area use, relative image scales, layout time, and solver details where available. |
| `--title` | off | Add a title box. Existing methods insert it among the images; BRIC places it in a fixed band at the top. |
| `--title_text` | `JKcollage` | Text for the title box. |
| `--title_size` | `12` | Title font size. The rendered title box must fit within `--width`. |
| `--title_font` | Windows script font path | Font file used for the title and frame labels. Specify a valid font path on non-Windows systems. |
| `--frame_only` | off | Draw labeled image frames instead of pasting the images. |
| `--frame_width` | `0` | Frame line width in pixels. |
| `--background_color` | `white` | Background color. |
| `--display_result` | off | Open the saved result using the system image viewer. |

Use `--help` to see the full command-line help.

## Tests

From the `JKcollage` directory, run:

```shell
python -m unittest discover -s unittest -v
```

The tests use synthetic Pillow images and do not require CD-jacket files or a
platform-specific font.

## References

* C. Brian Atkins, “Blocked Recursive Image Composition,” ACM Multimedia
  2008, https://doi.org/10.1145/1459359.1459496.
* Reference Python implementation: https://github.com/stefanwayon/collage
