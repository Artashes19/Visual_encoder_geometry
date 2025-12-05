"""
Main ray tracing logic for 2D scenes.

Traces rays through a 224x224 image with optional wall reflection.
"""

import numpy as np
from typing import Optional, List

from .geometry import (
    normalize,
    intersect_ray_with_bounds,
    intersect_ray_with_segment,
    reflect_direction,
)


def trace_ray(
    origin: np.ndarray,
    direction: np.ndarray,
    wall: Optional[np.ndarray] = None,
    max_bounces: int = 1,
    width: int = 224,
    height: int = 224,
) -> List[np.ndarray]:
    """
    Trace a ray through the scene, handling wall reflections.
    
    Args:
        origin: Ray origin point, shape (2,) as [x, y]
        direction: Ray direction, shape (2,) as [dx, dy] (will be normalized)
        wall: Optional wall segment, shape (2, 2) as [[x0, y0], [x1, y1]]
        max_bounces: Maximum number of reflections allowed (0 or 1 for this tracer)
        width: Image width in pixels
        height: Image height in pixels
        
    Returns:
        List of segments composing the ray path. Each segment is shape (2, 2).
        For no wall: typically one segment (origin -> boundary).
        For one reflection: two segments (origin -> wall, wall -> boundary).
    """
    # Normalize direction
    direction = normalize(direction)
    
    # Current ray state
    current_origin = origin.astype(np.float64).copy()
    current_direction = direction.copy()
    bounces_remaining = max_bounces
    
    # Resulting path segments
    segments: List[np.ndarray] = []
    
    # Maximum iterations to prevent infinite loops
    max_iterations = max_bounces + 2
    
    for _ in range(max_iterations):
        # Find intersection with image bounds
        t_bounds, point_bounds = intersect_ray_with_bounds(
            current_origin, current_direction, width, height
        )
        
        # Find intersection with wall (if wall exists and bounces remaining)
        t_wall = float('inf')
        point_wall = None
        
        if wall is not None and bounces_remaining > 0:
            wall_result = intersect_ray_with_segment(
                current_origin, current_direction, wall
            )
            if wall_result is not None:
                t_wall, point_wall = wall_result
        
        # Determine which intersection comes first
        if t_wall < t_bounds and point_wall is not None:
            # Ray hits wall first
            # Create segment from current origin to wall hit point
            segment = np.array([current_origin, point_wall], dtype=np.float64)
            segments.append(segment)
            
            # Reflect the ray off the wall
            reflected_dir = reflect_direction(current_direction, wall)
            
            # Update ray state for next iteration
            current_origin = point_wall.copy()
            current_direction = reflected_dir.copy()
            bounces_remaining -= 1
            
        else:
            # Ray hits boundary first (or no valid wall hit)
            # Create segment from current origin to boundary
            segment = np.array([current_origin, point_bounds], dtype=np.float64)
            segments.append(segment)
            
            # Ray exits the image - we're done
            break
    
    return segments


def is_point_inside_bounds(
    point: np.ndarray,
    width: int = 224,
    height: int = 224,
    margin: float = 0.0,
) -> bool:
    """
    Check if a point is inside the image bounds (with optional margin).
    
    Args:
        point: Point to check, shape (2,)
        width: Image width
        height: Image height
        margin: Margin from boundary (point must be at least margin pixels inside)
        
    Returns:
        True if point is inside bounds with margin
    """
    x, y = point[0], point[1]
    return (
        margin <= x <= width - 1 - margin and
        margin <= y <= height - 1 - margin
    )


def get_ray_path_length(segments: List[np.ndarray]) -> float:
    """
    Compute the total arc length of a ray path.
    
    Args:
        segments: List of segments, each shape (2, 2)
        
    Returns:
        Total length of the path
    """
    total_length = 0.0
    for seg in segments:
        length = np.linalg.norm(seg[1] - seg[0])
        total_length += length
    return total_length


def get_reflection_point(segments: List[np.ndarray]) -> Optional[np.ndarray]:
    """
    Get the reflection point from a ray path (if it exists).
    
    The reflection point is the end of the first segment if there are
    multiple segments (meaning the ray reflected off a wall).
    
    Args:
        segments: List of segments composing the ray path
        
    Returns:
        The reflection point (shape (2,)) if the ray reflected, None otherwise.
    """
    if len(segments) > 1:
        # The reflection point is where the first segment ends
        return segments[0][1].copy()
    return None






