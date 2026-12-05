"""Abstract base interface for PixelRevive restoration and inpainting models."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Union


class BaseRestorationModel(ABC):
    """Contract that all neural image restoration and inpainting models must implement."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    @abstractmethod
    def load_weights(self, checkpoint_path: Union[str, Path]) -> None:
        """Load trained model weights from disk."""

    @abstractmethod
    def restore(self, image: Any, mask: Optional[Any] = None) -> Any:
        """Reconstruct degraded regions or enhance the input image."""
