"""
AI Object Detection and Multi-Object Tracking System
Module: Counting Line Geometry

A single virtual line, defined by two points, used by
`analytics.counter.EntryExitCounter` to detect which side of the line
a tracked object's center is on and whether it just crossed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(slots=True)
class CountingLine:
    """A configurable virtual line for entry/exit counting."""

    point1: Tuple[int, int]
    point2: Tuple[int, int]

    def side_of(self, x: float, y: float) -> float:
        """
        Signed value telling which side of the line point (x, y) is on.

        Uses the 2D cross product of (line vector) x (point vector).
        Sign flips exactly when the point crosses the (infinite)
        line; magnitude is proportional to perpendicular distance.
        """

        (x1, y1), (x2, y2) = self.point1, self.point2
        return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)

    def as_tuple(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return self.point1, self.point2

    def to_dict(self) -> dict:
        return {"point1": list(self.point1), "point2": list(self.point2)}

    @classmethod
    def from_dict(cls, data: dict) -> "CountingLine":
        return cls(point1=tuple(data["point1"]), point2=tuple(data["point2"]))
