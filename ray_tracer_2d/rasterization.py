"""
Mask generation utilities for 2D ray tracing.

Uses OpenCV for line rasterization.
"""

import numpy as np
import cv2
from typing import Optional, List


def rasterize_segment_to_mask(
    mask: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    thickness: int = 1,
) -> None:
    """
    Draw a line segment onto a binary mask in-place.
    
    Uses OpenCV's cv2.line for robust rasterization.
    
    Args:
        mask: Binary mask array of shape (H, W), will be modified in-place.
              Should be dtype uint8 or bool.
        p0: Start point of segment, shape (2,) as [x, y]
        p1: End point of segment, shape (2,) as [x, y]
        thickness: Line thickness in pixels (default 1)
    """
    # Convert continuous coordinates to integer pixel indices
    x0, y0 = int(round(p0[0])), int(round(p0[1]))
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    
    # Draw line using OpenCV
    # Note: cv2.line expects (x, y) tuples
    cv2.line(mask, (x0, y0), (x1, y1), color=1, thickness=thickness)


def ray_path_to_mask(
    segments: List[np.ndarray],
    width: int = 224,
    height: int = 224,
    thickness: int = 1,
) -> np.ndarray:
    """
    Rasterize a full ray path into a binary mask.
    
    Args:
        segments: List of segments, each shape (2, 2) as [[x0, y0], [x1, y1]]
        width: Mask width in pixels
        height: Mask height in pixels
        thickness: Line thickness in pixels
        
    Returns:
        Binary mask of shape (height, width) with dtype uint8.
        Pixels on the ray path are 1, others are 0.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    
    for seg in segments:
        rasterize_segment_to_mask(mask, seg[0], seg[1], thickness=thickness)
    
    return mask


def wall_to_mask(
    wall: Optional[np.ndarray],
    width: int = 224,
    height: int = 224,
    thickness: int = 1,
) -> np.ndarray:
    """
    Rasterize a wall segment into a binary mask.
    
    Args:
        wall: Wall segment, shape (2, 2) as [[x0, y0], [x1, y1]], or None
        width: Mask width in pixels
        height: Mask height in pixels
        thickness: Line thickness in pixels
        
    Returns:
        Binary mask of shape (height, width) with dtype uint8.
        If wall is None, returns a zero mask.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    
    if wall is not None:
        rasterize_segment_to_mask(mask, wall[0], wall[1], thickness=thickness)
    
    return mask


def point_to_mask(
    point: Optional[np.ndarray],
    width: int = 224,
    height: int = 224,
    radius: int = 2,
) -> np.ndarray:
    """
    Rasterize a point (e.g., reflection point) into a binary mask.
    
    Draws a filled circle at the point location.
    
    Args:
        point: Point location, shape (2,) as [x, y], or None
        width: Mask width in pixels
        height: Mask height in pixels
        radius: Circle radius in pixels
        
    Returns:
        Binary mask of shape (height, width) with dtype uint8.
        If point is None, returns a zero mask.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    
    if point is not None:
        x, y = int(round(point[0])), int(round(point[1]))
        cv2.circle(mask, (x, y), radius, color=1, thickness=-1)  # -1 = filled
    
    return mask


def segments_to_mask(
    segments: List[np.ndarray],
    width: int = 224,
    height: int = 224,
    thickness: int = 1,
) -> np.ndarray:
    """
    Rasterize a list of segments into a binary mask.
    
    Alias for ray_path_to_mask, useful for chunk rasterization.
    
    Args:
        segments: List of segments, each shape (2, 2)
        width: Mask width in pixels
        height: Mask height in pixels
        thickness: Line thickness in pixels
        
    Returns:
        Binary mask of shape (height, width) with dtype uint8.
    """
    return ray_path_to_mask(segments, width, height, thickness)






