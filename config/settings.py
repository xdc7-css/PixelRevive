"""Centralized path definitions and baseline configuration for PixelRevive."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
SRC_DIR: Path = ROOT_DIR / "src"
DATASETS_DIR: Path = ROOT_DIR / "datasets"
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
NOTEBOOKS_DIR: Path = ROOT_DIR / "notebooks"
CONFIG_DIR: Path = ROOT_DIR / "config"


@dataclass(frozen=True)
class ProjectConfig:
    """Baseline immutable configuration for image restoration and inpainting pipelines."""

    project_name: str = "PixelRevive"
    project_title: str = "AI-Driven Image Restoration & Intelligent Inpainting"
    department: str = "Computer Engineering"
    image_size: Tuple[int, int] = (256, 256)
    color_channels: int = 3
    supported_extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
