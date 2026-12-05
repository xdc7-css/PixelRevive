"""Structural and package integrity tests for the PixelRevive repository."""

import unittest

import config
import src
import src.evaluation
import src.inpainting
import src.models
import src.preprocessing
import src.restoration
from config.settings import DATASETS_DIR, OUTPUTS_DIR, ROOT_DIR, ProjectConfig
from src.models.base import BaseRestorationModel


class TestProjectStructure(unittest.TestCase):
    """Verify baseline architecture, package exports, and directory layout."""

    def test_project_metadata(self) -> None:
        self.assertEqual(src.__project__, "PixelRevive")
        self.assertEqual(src.__department__, "Computer Engineering")
        self.assertEqual(len(src.__members__), 5)

    def test_directories_exist(self) -> None:
        self.assertTrue(ROOT_DIR.is_dir())
        self.assertTrue(DATASETS_DIR.is_dir())
        self.assertTrue(OUTPUTS_DIR.is_dir())
        for subdir in (
            "preprocessing",
            "models",
            "restoration",
            "inpainting",
            "evaluation",
        ):
            self.assertTrue((ROOT_DIR / "src" / subdir).is_dir())

    def test_default_config(self) -> None:
        cfg = ProjectConfig()
        self.assertEqual(cfg.project_name, "PixelRevive")
        self.assertEqual(cfg.image_size, (256, 256))
        self.assertEqual(cfg.color_channels, 3)

    def test_base_model_is_abstract(self) -> None:
        with self.assertRaises(TypeError):
            BaseRestorationModel()  # type: ignore[abstract]


if __name__ == "__main__":
    unittest.main()
