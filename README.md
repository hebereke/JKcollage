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

Allow CP-SAT-Flex to vary preferred jacket dimensions by up to 10% and report
the selected layout:

```shell
python JKcollage/JKcollage.py --method CP-SAT-Flex --size_tol 0.10 --time_limit 10 --stats --width 1000 "path/to/Images"
```

Only `.jpg` files are searched for. By default, the search is limited to the
top level of each supplied folder. Use `--recursive` to search subfolders too.

## Packing methods

`--method` accepts:

| Method | Description |
| --- | --- |
| `BL` | Fast bottom-left heuristic; this is the default. |
| `Grid` | Minimum-height grid for normalized jackets, with a centered title above the grid. |
| `MaxRects` | Fast heuristic that tries several image orderings and keeps its best layout. |
| `CP-SAT` | OR-Tools constraint solver that minimizes collage height, using a MaxRects layout as a hint. |
| `CP-SAT-Flex` | OR-Tools solver that jointly chooses bounded image sizes and positions, balancing unused area and relative scale. |
| `PuLP` | PuLP/CBC mixed-integer solver that minimizes collage height. |
| `BRIC` | Deterministic recursive composition using a binary partition tree and variable image sizes. |

MaxRects compares its free-rectangle layouts with shelf layouts that place
images in rows, wrapping when the next image no longer fits. It tries the
same image orders for both strategies. For shelves it also tries decreasing
height with narrower images first among equal heights. It minimizes height,
then occupied width, keeping the earlier layout on a tie. CP-SAT and
CP-SAT-Flex use the winning layout as their initial hint.

BL, Grid, MaxRects, CP-SAT, and PuLP receive fixed image dimensions calculated by
`norm()` before packing. CP-SAT-Flex and BRIC instead treat those normalized
dimensions as preferred sizes. They calculate final dimensions as part of
layout generation, then resize each original image once.

### Grid layout

```shell
python JKcollage/JKcollage.py --method Grid --width 1000 --stats --output Cover.jpg "path/to/Images"
```

Grid keeps jacket dimensions and orientations fixed. Identical jackets
fill rows in input order. For example, 25 square jackets at width 1000
with the default sizing form a 5 × 5 grid of 200 px squares.

For mixed normalized jackets, Grid uses the short side of a rectangular
jacket as one cell. Portraits occupy 1 × 2 cells, landscapes 2 × 1 and
squares 2 × 2. Only whole columns fit, so the unused pixels at the sides
are split between the left and right margins. Grid starts at the area
lower bound and finds the minimum feasible number of rows without a solver.
It fills an odd last column with portraits and an odd last row with
landscapes. Inside, each 2 × 2 block holds one square or two parallel
rectangles. On odd-by-odd grids, four rectangles can also form a pinwheel
around a single empty cell in a 3 × 3 corner.

For other mixed sizes, often produced by `--keep_aspect`, Grid compares
uniform cells (maximum width and maximum height) with variable-length
rows in input order. Dynamic programming chooses row breaks that minimize
the sum of row heights, breaking ties by minimizing the sum of squared
unused widths. Each row is centered horizontally. Shorter jackets are
centered vertically within the row, so columns may differ between rows.

Grid keeps uniform cells on a height tie or if the shorter layout would
make the canvas more elongated and wider than 2:1, including the title.
Arbitrary sizes have no global minimum-height guarantee. Each image must
fit the requested width. A title occupies its own fixed band above the
grid, just as in BRIC. Grid ignores `--time_limit`.

### BRIC layout and scoring

Each leaf in the binary tree represents one source image. An internal node
combines its two child rectangles either side by side or top to bottom. For
child aspect ratios `r1` and `r2`, the parent aspect ratio is `r1 + r2` for a
side-by-side split and `1 / (1/r1 + 1/r2)` for a top-to-bottom split. The root
fills the requested photo-region width; shared integer split boundaries keep
the layout gap-free and non-overlapping.

BRIC first builds regular rows and columns. Rows group images of similar
preferred height and balance the sum of preferred widths across rows.
Columns do the reverse, using the preferred photo area divided by the
canvas width as the target photo height. BRIC tries rounding the estimated
row and column counts both down and up, giving up to four grid candidates.
For mixed orientations, BRIC also groups portrait and square jackets into
rows and landscape jackets into columns. It tries these two blocks side by
side and stacked, estimating their sizes from their preferred areas.

BRIC locally improves each valid grid as well as balanced and incremental
trees built from deterministic image orders. Local search
tries orientation flips, child swaps, and tree rotations. A score of zero
allows an early exit because all terms are nonnegative. The lowest score wins:

```text
score = 0.40 * E_area
      + 0.30 * E_scale
      + 0.30 * E_canvas
      + 0.20 * E_max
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
* `E_canvas`: squared log ratio of final canvas height (including the title)
  to target height. The default target is a square. With `--area_tol t`,
  the target height is `((width² - title_area) * (1 - t) + title_area) / width`.
  This is a preference, so BRIC can still choose a wider or taller composition
  to keep individual images well proportioned and the photo region gap-free.
* `E_max`: largest squared deviation from the median log scale across
  jackets. Each scale is the square root of actual area divided by preferred
  area. A single oversized or undersized jacket incurs the full penalty
  regardless of image count. This term does not impose a hard size limit.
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
source ratio is used instead. For `JK` images, preferences derive from the
original source dimensions even after normalization or a prior layout, so
reusing an instance does not change its target. Pixel preferences are floored
to integers; BRIC scoring retains continuous source ratios before final pixel
rounding. All final dimensions are integers, so aspect ratios can differ by
unavoidable pixel rounding.

With the same ordered inputs and settings, BRIC is deterministic by default.
Add `--bric_shuffle` for a fresh random arrangement on each run, or supply
an integer seed to repeat the shuffle. For example:

```shell
python JKcollage/JKcollage.py --method BRIC --bric_shuffle --seed 1 --keep_aspect --width 1000 "path/to/Images"
```

After the normal search, BRIC tries 32 rearrangements of the selected tree.
It shuffles strips and splits them across nearby boundaries so adjacent groups
can have different seams. It favors shorter aligned edges and keeps each
jacket's width and height within 8% of the original BRIC layout and the photo
region height within 3%. Some layouts, especially grids of identical squares,
may only change image order or stay unchanged. The CLI accepts `--seed`
only with `--method BRIC --bric_shuffle`.

For more staggered boundaries, add `--bric_stagger`:

```sh
python JKcollage/JKcollage.py --method BRIC --bric_shuffle --bric_stagger --seed 1 --keep_aspect --width 1000 "path/to/Images"
```

Stagger uses its combined seam score from the initial layout and all 32
whole-tree attempts, then tries up to 64 local subtree refinements of the best
tree. Refinement attempts can be skipped when there is no eligible subtree.
The score penalizes seams that nearly meet across a cut, using 10% of the
square root of the mean photo area as the distance threshold. It also considers
exact alignment, relative scale variation and the largest log-scale deviation
from the median. These measures can trade off against each other. The 8% and
3% limits always refer to the original BRIC layout. If no candidate improves
the combined score, that layout stays unchanged. Omit `--bric_stagger` to
reproduce the original shuffle.

Run the opt-in BRIC benchmark from the repository root with:

```shell
python benchmarks/benchmark_bric.py
```

It reports environment details and one JSON record per image count, input
distribution and search mode. The default counts are 50, 100, 250 and 500;
the cases include identical squares, mixed normalized jackets and varied
source aspect ratios, under both `keep_aspect` modes. Timing is the median
`BRIC_method()` call time over three fresh-input runs; image construction and
geometry validation are outside the timed region. Candidate counts include
valid and invalid scored-tree and shuffle layout evaluations; refinements
skipped before layout are excluded. The report includes final height, scale
coefficient of variation, worst relative scale deviation, raw and weighted
main-objective terms, and separate alignment, seam and stagger scores. For a
shorter development run, use `--sizes 50,100 --repeats 1`.

The corrected Phase 1B records are preserved in
[corrected_bric_baseline.jsonl](./benchmarks/corrected_bric_baseline.jsonl).

The Phase 1B timing results collected before the timing-scope correction are
preserved in [historical_bric_baseline.json](./benchmarks/historical_bric_baseline.json).
Those timings also include Pillow image construction and geometry validation,
so they are historical only and must not be compared directly with the
method-only results.

Compare the Phase 2A search strategies with:

```shell
python benchmarks/compare_bric_search.py
```

This experiment runs the 12-image regression fixture and 25-, 50- and
100-image collections across identical-square, mixed-normalized and varied
aspect-ratio inputs, in both `keep_aspect` modes. It compares the unchanged
two-pass baseline with Deep 4, Deep 8, Selective 3 and Selective 5. Search
timings cover `_bric_search()` only; common preference/setup work, image
construction, validation and candidate-count instrumentation are excluded.
Each local descent stops at convergence, and all strategies stop on a zero
objective. The experiment does not change BRIC's production default or public
API. The per-case results are preserved in
[bric_search_comparison.jsonl](./benchmarks/bric_search_comparison.jsonl).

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

### CP-SAT-Flex sizing and objective

`CP-SAT-Flex` generates up to five integer size candidates per jacket:
`100%`, `100% ± size_tol/2`, and `100% ± size_tol`. With the default
`--size_tol 0.10`, these are nominally 90%, 95%, 100%, 105%, and 110% of the
preferred linear dimensions. Candidates are rounded to pixels, deduplicated,
and filtered so both dimensions remain within the exact permitted range.
Small images can therefore have fewer distinct candidates. With
`--keep_aspect`, candidates are also checked against the source ratio within
pixel-rounding tolerance; otherwise they follow the preferred normalized
shape. `--size_tol` is independent of `--area_tol`: the latter determines the
preferred dimensions, while the former bounds changes from those dimensions.

The solver uses one variable-size rectangle per image and `AddNoOverlap2D`.
Candidate widths, heights, and areas are precomputed, so area and scale terms
are linear expressions over Boolean selection variables. The title is a
fixed-size rectangle in the packing model; its dimensions do not vary.

The integer objective uses the following normalized terms:

```text
minimize 0.70 * E_unused
       + 0.10 * E_size
       + 0.20 * E_variation

E_unused    = unused_area / (preferred_image_area + title_area)
E_size      = mean(abs(relative_scale - 1)) / size_tol
E_variation = mean(abs(relative_scale - median_scale))
              / (2 * size_tol)
```

For `size_tol=0`, only preferred-size candidates are allowed and the scale
terms are zero. Relative scales are quantized at high precision for the
integer solver objective. The objective weights are internal constants, not
CLI options. The unused-area denominator is based on preferred occupied area,
not the height search bound, so an unnecessarily large bound cannot dilute
that term.

MaxRects supplies a feasible initial layout and solver hint. The height bound
is derived from that layout's integer objective score: because every objective
term is non-negative, any layout that can tie or beat the hint has unused area
no greater than the hint score divided by the positive unused-area coefficient.
Adding the maximum possible candidate image area and title area gives a safe
bound on height. Thus, the bound excludes only solutions that cannot improve
on the already-valid heuristic. The returned height is the maximum bottom
coordinate of the selected rectangles.

The heuristic and CP-SAT incumbent are scored with the same integer objective.
The method returns the solver result only if it is no worse than the heuristic.
Otherwise it retains the better heuristic; if the solver finds no feasible
solution, the heuristic is the fallback. With `--stats`, the report identifies
the selected source separately from the solver status. An `Optimal` solver
status means the weighted objective was proven optimal; `Feasible` does not.
Reported solver bounds and gaps refer to the CP-SAT objective, not canvas
height. No symmetry-breaking constraints are currently applied.

`--time_limit` applies to the CP-SAT search; candidate generation and model
construction occur before solver time starts. Larger collections may time out
with a feasible solution or use the MaxRects heuristic. If no permitted
candidate fits the requested width, CP-SAT-Flex reports an input error rather
than violating `--size_tol`.

The model has up to five Boolean size choices, two coordinate variables, and
variable-size interval constraints per image, plus scale-deviation variables.
Its geometric search can become expensive as image counts grow; use
`--time_limit` and treat the retained MaxRects result as a valid heuristic,
not a solver optimum.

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

Fixed-size methods (`BL`, `Grid`, `MaxRects`, `CP-SAT`, and `PuLP`) normally have zero
relative scale variation because their final image dimensions equal their
preferred dimensions. BRIC and CP-SAT-Flex can change image sizes; compare
their scale variation and minimum/maximum scales alongside packing efficiency
when evaluating size balance. A high packing efficiency alone does not
guarantee a visually balanced collage.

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
| `--width`, `-w` | `500` | Positive integer width in pixels. If a preferred image dimension rounds to zero, increase the width or reduce `--area_tol`. |
| `--area_tol` | `0.0` | Controls preferred image sizing relative to the nominal area target. Must be in `[0, 1)`; larger values reduce preferred sizes. BRIC may adjust final sizes to balance the tree. |
| `--image_num` | all found images | Use a positive number of images, from 1 through the number discovered. |
| `--output` | `JKcollage.jpg` | Output image path. |
| `--recursive`, `-r` | off | Search the supplied folders recursively. |
| `--keep_aspect` | off | Preserve each source image's aspect ratio when resizing. |
| `--method` | `BL` | Packing method: `BL`, `Grid`, `MaxRects`, `CP-SAT`, `CP-SAT-Flex`, `PuLP`, or `BRIC`. |
| `--bric_shuffle` | off | Rearrange BRIC rows and columns to stagger image boundaries. |
| `--bric_stagger` | off | Refine near-aligned seams and image sizes. Requires `--method BRIC --bric_shuffle`. |
| `--seed` | random | Integer seed for `--bric_shuffle`. |
| `--time_limit` | `0` | Maximum solver time in seconds for `CP-SAT`, `CP-SAT-Flex`, or `PuLP`; `0` means unlimited. Does not affect heuristics. |
| `--size_tol` | `0.10` | Maximum per-dimension size change for `CP-SAT-Flex`, independent of `--area_tol`. |
| `--stats` | off | Report validated geometry, area use, relative image scales, layout time, and solver details where available. |
| `--title` | off | Add a title box. Grid and BRIC center it in a fixed band at the top. Other methods pack it among the images. |
| `--title_text` | `JKcollage` | Text for the title box. |
| `--title_size` | `12` | Title font size. The rendered title box must fit within `--width`. |
| `--title_font` | Windows script font path | Font file required only when rendering a title or frame labels. Specify a valid font path on non-Windows systems when either is enabled. |
| `--frame_only` | off | Draw labeled image frames instead of pasting the images. |
| `--frame_width` | `0` | Frame line width in pixels. |
| `--background_color` | `white` | Background color. |
| `--display_result` | off | Open the saved result using the system image viewer. |

Use `--help` to see the full command-line help.

## Tests

Run tests from the repository root using `python -m unittest`.
To run the complete suite:

```shell
python -m unittest discover -s tests -v
```

Default discovery also runs the complete suite:

```shell
python -m unittest discover -v
```

Run an individual test module:

```shell
python -m unittest tests.test_inputs_and_models -v
python -m unittest tests.test_rendering -v
python -m unittest tests.test_heuristics -v
python -m unittest tests.test_solvers -v
python -m unittest tests.test_statistics -v
python -m unittest tests.test_package_api -v
```

Run a specific test class:

```shell
python -m unittest tests.test_heuristics.TestBricMethod -v
```

| Test module | Responsibility |
| --- | --- |
| `test_inputs_and_models` | Image discovery, input validation, and image model normalization. |
| `test_rendering` | Title, collage, and frame rendering. |
| `test_heuristics` | Grid, MaxRects, bottom-left, and BRIC packing methods. |
| `test_solvers` | PuLP, CP-SAT, and CP-SAT-Flex solver behavior. |
| `test_statistics` | Layout statistics and reporting behavior. |
| `test_package_api` | Public exports, imports, legacy compatibility, and CLI execution. |

The tests use synthetic Pillow images and do not require CD-jacket files or
a platform-specific font. Execute tests with the module-based commands above;
test files are not intended to be run as standalone scripts.

## References

* C. Brian Atkins, “Blocked Recursive Image Composition,” ACM Multimedia
  2008, https://doi.org/10.1145/1459359.1459496.
* Reference Python implementation: https://github.com/stefanwayon/collage

## Appendix: Synthetic layout benchmarks

These measurements predate the additional sorted shelf layouts in MaxRects
and the regular row and column trees in BRIC. Current results may differ.

These illustrative benchmarks use synthetic Pillow images, a 1000 px output
width, `--area_tol 0`, and a 10-second solver limit for CP-SAT and
CP-SAT-Flex. Flex uses its default `--size_tol 0.10`. Each method received
the same ordered source-image sizes within each dataset. The square dataset
contains only square jackets; the mixed dataset contains classified portrait,
landscape, and square jackets. Timings are elapsed method-call time, including
layout/model work but excluding image decoding and rendering. Scale values
are relative to each image's preferred area. `—` indicates that solver status
does not apply.

### All-square datasets

| Images | Method | Canvas | Efficiency | Waste (px²) | Mean scale [min–max] | Variation | Time (s) | Solver status / selected source |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | MaxRects | 1000×1264 | 79.0% | 265440 | 1.000 [1.000–1.000] | 0.0% | 0.0001 | — / MaxRects |
| 10 | CP-SAT | 1000×1264 | 79.0% | 265440 | 1.000 [1.000–1.000] | 0.0% | 5.3094 | Optimal / solver |
| 10 | BRIC | 1000×2500 | 100.0% | 0 | 1.582 [1.582–1.582] | 0.0% | 0.0219 | — / BRIC |
| 10 | CP-SAT-Flex | 1000×1264 | 79.0% | 265440 | 1.000 [1.000–1.000] | 0.0% | 10.0761 | Feasible / CP-SAT feasible solution |
| 25 | MaxRects | 1000×1000 | 100.0% | 0 | 1.000 [1.000–1.000] | 0.0% | 0.0004 | — / MaxRects |
| 25 | CP-SAT | 1000×1000 | 100.0% | 0 | 1.000 [1.000–1.000] | 0.0% | 0.0350 | Optimal / solver |
| 25 | BRIC | 1000×867 | 100.0% | 0 | 0.893 [0.555–1.615] | 29.6% | 0.1629 | — / BRIC |
| 25 | CP-SAT-Flex | 1000×1000 | 100.0% | 0 | 1.000 [1.000–1.000] | 0.0% | 0.1907 | Optimal / CP-SAT optimal solution |
| 50 | MaxRects | 1000×1120 | 87.5% | 140000 | 1.000 [1.000–1.000] | 0.0% | 0.0008 | — / MaxRects |
| 50 | CP-SAT | 1000×1120 | 87.5% | 140000 | 1.000 [1.000–1.000] | 0.0% | 10.0593 | Feasible / solver |
| 50 | BRIC | 1000×1139 | 100.0% | 0 | 0.980 [0.443–2.379] | 45.8% | 0.5423 | — / BRIC |
| 50 | CP-SAT-Flex | 1000×1008 | 94.3% | 57792 | 0.984 [0.900–1.000] | 3.7% | 10.1153 | Feasible / CP-SAT feasible solution |

### Mixed portrait, landscape, and square datasets

| Images | Method | Canvas | Efficiency | Waste (px²) | Mean scale [min–max] | Variation | Time (s) | Solver status / selected source |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | MaxRects | 1000×1372 | 72.8% | 373184 | 1.000 [1.000–1.000] | 0.0% | 0.0003 | — / MaxRects |
| 10 | CP-SAT | 1000×1176 | 84.9% | 177184 | 1.000 [1.000–1.000] | 0.0% | 0.0256 | Optimal / solver |
| 10 | BRIC | 1000×645 | 100.0% | 0 | 0.806 [0.658–1.316] | 23.2% | 0.0282 | — / BRIC |
| 10 | CP-SAT-Flex | 1000×1176 | 87.7% | 145024 | 1.010 [1.000–1.051] | 2.0% | 10.1467 | Feasible / CP-SAT feasible solution |
| 25 | MaxRects | 1000×1476 | 67.7% | 477486 | 1.000 [1.000–1.000] | 0.0% | 0.0017 | — / MaxRects |
| 25 | CP-SAT | 1000×1107 | 90.2% | 108486 | 1.000 [1.000–1.000] | 0.0% | 1.0444 | Optimal / solver |
| 25 | BRIC | 1000×3470 | 100.0% | 0 | 1.821 [1.016–3.049] | 29.3% | 0.2732 | — / BRIC |
| 25 | CP-SAT-Flex | 1000×1107 | 91.8% | 90342 | 1.006 [1.000–1.049] | 1.6% | 10.1164 | Feasible / CP-SAT feasible solution |
| 50 | MaxRects | 1000×1131 | 88.3% | 131892 | 1.000 [1.000–1.000] | 0.0% | 0.0034 | — / MaxRects |
| 50 | CP-SAT | 1000×1131 | 88.3% | 131892 | 1.000 [1.000–1.000] | 0.0% | 10.0863 | Feasible / solver |
| 50 | BRIC | 1000×2393 | 100.0% | 0 | 1.407 [0.494–4.690] | 55.5% | 0.5231 | — / BRIC |
| 50 | CP-SAT-Flex | 1000×1114 | 89.7% | 114314 | 1.000 [0.902–1.098] | 2.0% | 10.1311 | Feasible / CP-SAT feasible solution |

These small synthetic results are not evidence of general performance
improvements. BRIC's gap-free recursive layouts reach 100% occupancy here,
but some do so with substantial scale variation. CP-SAT-Flex improved
occupancy for some 50-image cases, while other runs reached the time limit
without improving on the initial heuristic.
