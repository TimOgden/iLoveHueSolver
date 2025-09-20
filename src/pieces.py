from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.alias_types import Color
from src.geometry_utils import Shape


@dataclass
class Piece:
    center: tuple[int, int]
    color: Color
    is_anchor: bool
    shape: Optional[Shape] = None
    rotation_modulo: int = 0

    def render(self, img: np.array) -> np.array:
        self.shape.render(img, self.center, self.rotation_modulo)
