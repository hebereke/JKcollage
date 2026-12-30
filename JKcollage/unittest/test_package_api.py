import os
from pathlib import Path
import subprocess
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class TestPackageAPI(unittest.TestCase):
    def test_backward_compatible_public_exports(self):
        import JKcollage

        for name in (
            'JK',
            'norm',
            'calculate_preferred_sizes',
            'BL_method',
            'Grid_method',
            'MaxRects_method',
            'PuLP_method',
            'CP_SAT_method',
            'CP_SAT_Flex_method',
            'BRIC_method',
            'shelf_pack',
            'bl_candidates',
            'is_feas',
            'validate_layout_geometry',
            'calculate_layout_statistics',
            'format_layout_statistics',
            'draw_result',
            'frame_label_font_size',
            'title',
            'validate_title_width',
            'find_image_files',
            'CP_SAT_FLEX_SCALE_PRECISION',
            'CP_SAT_FLEX_OBJECTIVE_WEIGHTS',
            'CP_SAT_FLEX_MAX_INTEGER',
        ):
            with self.subTest(name=name):
                self.assertTrue(callable(getattr(JKcollage, name)) or name.startswith('CP_SAT_FLEX_'))
                self.assertIn(name, JKcollage.__all__)

    def test_package_model_identity_and_import_side_effects(self):
        code = (
            'import sys; '
            'before = list(sys.path); '
            'import JKcollage; '
            'import JKcollage.models as models; '
            'assert JKcollage.JK is models.JK; '
            'assert "models" not in sys.modules; '
            'assert "cli" not in sys.modules; '
            'assert "rendering" not in sys.modules; '
            'assert sys.path == before'
        )
        environment = os.environ.copy()
        environment['PYTHONPATH'] = str(REPOSITORY_ROOT)
        result = subprocess.run(
            [sys.executable, '-c', code],
            cwd=Path(sys.base_prefix),
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_module_is_loaded_lazily_and_cached(self):
        code = (
            'import importlib, sys\n'
            'before = list(sys.path)\n'
            'import JKcollage\n'
            'assert sys.path == before\n'
            'assert "JKcollage.JKcollage" not in sys.modules\n'
            'legacy = JKcollage.JKcollage\n'
            'assert legacy.main is JKcollage.main\n'
            'assert legacy.JK is JKcollage.JK\n'
            'assert legacy.BRIC_method is JKcollage.BRIC_method\n'
            'assert JKcollage.JKcollage is legacy\n'
            'assert vars(JKcollage)["JKcollage"] is legacy\n'
            'assert sys.path == before\n'
            'assert importlib.import_module("JKcollage.JKcollage") is legacy\n'
            'from JKcollage.JKcollage import main as explicit_main\n'
            'assert explicit_main is JKcollage.main\n'
            'try:\n'
            '    JKcollage.attribute_that_does_not_exist\n'
            'except AttributeError:\n'
            '    pass\n'
            'else:\n'
            '    raise AssertionError("unknown package attribute was accepted")\n'
        )
        environment = os.environ.copy()
        environment['PYTHONPATH'] = str(REPOSITORY_ROOT)
        result = subprocess.run(
            [sys.executable, '-c', code],
            cwd=Path(sys.base_prefix),
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_package_execution_help(self):
        result = subprocess.run(
            [sys.executable, '-m', 'JKcollage', '--help'],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Create CD jacket collage image', result.stdout)

    def test_bric_api_uses_extracted_implementation(self):
        import JKcollage
        from JKcollage.packing.bric import BRIC_method

        self.assertIs(JKcollage.BRIC_method, BRIC_method)

    def test_grid_api_uses_extracted_implementation(self):
        import JKcollage
        from JKcollage.packing.grid import Grid_method

        self.assertIs(JKcollage.Grid_method, Grid_method)

    def test_shelf_bl_and_maxrects_use_extracted_implementations(self):
        import JKcollage
        from JKcollage.packing.bl import BL_method, bl_candidates, is_feas
        from JKcollage.packing.maxrects import MaxRects_method
        from JKcollage.packing.shelf import shelf_pack

        self.assertIs(JKcollage.shelf_pack, shelf_pack)
        self.assertIs(JKcollage.BL_method, BL_method)
        self.assertIs(JKcollage.bl_candidates, bl_candidates)
        self.assertIs(JKcollage.is_feas, is_feas)
        self.assertIs(JKcollage.MaxRects_method, MaxRects_method)

    def test_solver_apis_use_extracted_implementations(self):
        import JKcollage
        from JKcollage.packing.cp_sat import CP_SAT_method
        from JKcollage.packing.pulp_solver import PuLP_method

        self.assertIs(JKcollage.CP_SAT_method, CP_SAT_method)
        self.assertIs(JKcollage.PuLP_method, PuLP_method)

    def test_cp_sat_flex_and_geometry_use_extracted_implementations(self):
        import JKcollage
        from JKcollage.geometry import validate_layout_geometry
        from JKcollage.packing.cp_sat_flex import CP_SAT_Flex_method

        self.assertIs(JKcollage.CP_SAT_Flex_method, CP_SAT_Flex_method)
        self.assertIs(JKcollage.validate_layout_geometry, validate_layout_geometry)

    def test_statistics_api_uses_extracted_implementation(self):
        import JKcollage
        from JKcollage.layout_statistics import (
            calculate_layout_statistics,
            format_layout_statistics,
        )

        self.assertIs(
            JKcollage.calculate_layout_statistics,
            calculate_layout_statistics,
        )
        self.assertIs(
            JKcollage.format_layout_statistics,
            format_layout_statistics,
        )

    def test_cli_and_rendering_compatibility_exports(self):
        import importlib
        import JKcollage
        from JKcollage import cli, rendering

        legacy_module = importlib.import_module('JKcollage.JKcollage')
        self.assertIs(JKcollage.main, cli.main)
        self.assertIs(legacy_module.main, cli.main)
        self.assertIs(legacy_module.build_parser, cli.build_parser)
        self.assertIs(legacy_module.run, cli.run)
        self.assertIs(JKcollage.draw_result, rendering.draw_result)
        self.assertIs(legacy_module.draw_result, rendering.draw_result)
        self.assertIs(
            legacy_module.frame_label_font_size,
            rendering.frame_label_font_size,
        )
        self.assertIs(legacy_module.title, rendering.title)
        self.assertIs(
            legacy_module.validate_title_width,
            rendering.validate_title_width,
        )
