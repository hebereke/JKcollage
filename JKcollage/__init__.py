import importlib as _importlib

from .cli import find_image_files, main
from .geometry import validate_layout_geometry
from .layout_statistics import (
    calculate_layout_statistics,
    format_layout_statistics,
)
from .models import JK, calculate_preferred_sizes, norm
from .packing.bl import BL_method, bl_candidates, is_feas
from .packing.bric import BRIC_method
from .packing.cp_sat import CP_SAT_method
from .packing.cp_sat_flex import (
    CP_SAT_FLEX_MAX_INTEGER,
    CP_SAT_FLEX_OBJECTIVE_WEIGHTS,
    CP_SAT_FLEX_SCALE_PRECISION,
    CP_SAT_Flex_method,
)
from .packing.grid import Grid_method
from .packing.maxrects import MaxRects_method
from .packing.pulp_solver import PuLP_method
from .packing.shelf import shelf_pack
from .rendering import (
    draw_result,
    frame_label_font_size,
    title,
    validate_title_width,
)

__all__ = [
    "JK",
    "norm",
    "calculate_preferred_sizes",
    "BL_method",
    "Grid_method",
    "MaxRects_method",
    "PuLP_method",
    "CP_SAT_method",
    "CP_SAT_Flex_method",
    "CP_SAT_FLEX_SCALE_PRECISION",
    "CP_SAT_FLEX_OBJECTIVE_WEIGHTS",
    "CP_SAT_FLEX_MAX_INTEGER",
    "BRIC_method",
    "shelf_pack",
    "bl_candidates",
    "is_feas",
    "validate_layout_geometry",
    "calculate_layout_statistics",
    "format_layout_statistics",
    "draw_result",
    "frame_label_font_size",
    "title",
    "validate_title_width",
    "find_image_files",
    "main",
]


def __getattr__(name):
    if name == "JKcollage":
        module = _importlib.import_module(".JKcollage", __name__)
        globals()[name] = module
        return module
    raise AttributeError(
        "module {!r} has no attribute {!r}".format(__name__, name)
    )
