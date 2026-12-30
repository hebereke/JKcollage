if __package__:
    import PIL

    from .cli import (
        _layout_error,
        build_parser,
        find_image_files,
        main,
        run,
    )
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
        _resize_layout_images,
        draw_result,
        frame_label_font_size,
        title,
        validate_title_width,
    )
else:
    import importlib
    import sys
    from pathlib import Path

    package_root = str(Path(__file__).resolve().parent.parent)
    original_sys_path = sys.path
    original_path = original_sys_path[:]
    try:
        original_sys_path.insert(0, package_root)
        sys.path = original_sys_path
        _cli = importlib.import_module('JKcollage.cli')
        _geometry = importlib.import_module('JKcollage.geometry')
        _layout_statistics = importlib.import_module(
            'JKcollage.layout_statistics'
        )
        _models = importlib.import_module('JKcollage.models')
        _bl = importlib.import_module('JKcollage.packing.bl')
        _bric = importlib.import_module('JKcollage.packing.bric')
        _cp_sat = importlib.import_module('JKcollage.packing.cp_sat')
        _cp_sat_flex = importlib.import_module(
            'JKcollage.packing.cp_sat_flex'
        )
        _grid = importlib.import_module('JKcollage.packing.grid')
        _maxrects = importlib.import_module('JKcollage.packing.maxrects')
        _pulp = importlib.import_module('JKcollage.packing.pulp_solver')
        _shelf = importlib.import_module('JKcollage.packing.shelf')
        _rendering = importlib.import_module('JKcollage.rendering')
    finally:
        original_sys_path[:] = original_path
        sys.path = original_sys_path

    PIL = _rendering.PIL
    _layout_error = _cli._layout_error
    build_parser = _cli.build_parser
    find_image_files = _cli.find_image_files
    main = _cli.main
    run = _cli.run
    validate_layout_geometry = _geometry.validate_layout_geometry
    calculate_layout_statistics = (
        _layout_statistics.calculate_layout_statistics
    )
    format_layout_statistics = _layout_statistics.format_layout_statistics
    JK = _models.JK
    calculate_preferred_sizes = _models.calculate_preferred_sizes
    norm = _models.norm
    BL_method = _bl.BL_method
    bl_candidates = _bl.bl_candidates
    is_feas = _bl.is_feas
    BRIC_method = _bric.BRIC_method
    CP_SAT_method = _cp_sat.CP_SAT_method
    CP_SAT_FLEX_MAX_INTEGER = _cp_sat_flex.CP_SAT_FLEX_MAX_INTEGER
    CP_SAT_FLEX_OBJECTIVE_WEIGHTS = (
        _cp_sat_flex.CP_SAT_FLEX_OBJECTIVE_WEIGHTS
    )
    CP_SAT_FLEX_SCALE_PRECISION = (
        _cp_sat_flex.CP_SAT_FLEX_SCALE_PRECISION
    )
    CP_SAT_Flex_method = _cp_sat_flex.CP_SAT_Flex_method
    Grid_method = _grid.Grid_method
    MaxRects_method = _maxrects.MaxRects_method
    PuLP_method = _pulp.PuLP_method
    shelf_pack = _shelf.shelf_pack
    _resize_layout_images = _rendering._resize_layout_images
    draw_result = _rendering.draw_result
    frame_label_font_size = _rendering.frame_label_font_size
    title = _rendering.title
    validate_title_width = _rendering.validate_title_width


if __name__ == '__main__':
    main()
