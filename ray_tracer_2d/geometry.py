"""
Core geometry utilities for 2D ray tracing.

All geometry uses NumPy arrays:
- Point: np.ndarray shape (2,) as [x, y]
- Segment: np.ndarray shape (2, 2) as [[x0, y0], [x1, y1]]
- Ray: tuple (origin, direction) where both are shape (2,)
- Wall: same as Segment
"""

import numpy as np
from typing import Optional, Tuple

# Small epsilon for numerical stability
EPS = 1e-9


def normalize(v: np.ndarray) -> np.ndarray:
    """
    Normalize a 2D vector.
    
    Args:
        v: 2D vector of shape (2,)
        
    Returns:
        Normalized vector of shape (2,). Returns zero vector if input is zero.
    """
    norm = np.linalg.norm(v)
    if norm < EPS:
        return np.zeros(2, dtype=np.float64)
    return v / norm


def intersect_ray_with_bounds(
    origin: np.ndarray,
    direction: np.ndarray,
    width: int = 224,
    height: int = 224,
) -> Tuple[float, np.ndarray]:
    """
    Find where a ray exits the image bounds.
    
    Image bounds are defined as:
    - Left edge: x = 0
    - Right edge: x = width - 1
    - Top edge: y = 0
    - Bottom edge: y = height - 1
    
    Args:
        origin: Ray origin point, shape (2,)
        direction: Ray direction (should be normalized), shape (2,)
        width: Image width in pixels
        height: Image height in pixels
        
    Returns:
        Tuple of (t, intersection_point) where t is the ray parameter.
        Returns the smallest positive t that intersects any edge.
    """
    dx, dy = direction[0], direction[1]
    ox, oy = origin[0], origin[1]
    
    # Bounds
    x_min, x_max = 0.0, float(width - 1)
    y_min, y_max = 0.0, float(height - 1)
    
    t_min = float('inf')
    
    # Check intersection with each of the 4 edges
    # Left edge: x = 0
    if abs(dx) > EPS:
        t = (x_min - ox) / dx
        if t > EPS:
            y_at_t = oy + t * dy
            if y_min - EPS <= y_at_t <= y_max + EPS:
                t_min = min(t_min, t)
        
        # Right edge: x = width - 1
        t = (x_max - ox) / dx
        if t > EPS:
            y_at_t = oy + t * dy
            if y_min - EPS <= y_at_t <= y_max + EPS:
                t_min = min(t_min, t)
    
    # Top edge: y = 0
    if abs(dy) > EPS:
        t = (y_min - oy) / dy
        if t > EPS:
            x_at_t = ox + t * dx
            if x_min - EPS <= x_at_t <= x_max + EPS:
                t_min = min(t_min, t)
        
        # Bottom edge: y = height - 1
        t = (y_max - oy) / dy
        if t > EPS:
            x_at_t = ox + t * dx
            if x_min - EPS <= x_at_t <= x_max + EPS:
                t_min = min(t_min, t)
    
    # Compute intersection point
    intersection_point = origin + t_min * direction
    
    # Clamp to bounds (for numerical stability)
    intersection_point[0] = np.clip(intersection_point[0], x_min, x_max)
    intersection_point[1] = np.clip(intersection_point[1], y_min, y_max)
    
    return t_min, intersection_point


def intersect_ray_with_segment(
    origin: np.ndarray,
    direction: np.ndarray,
    seg: np.ndarray,
) -> Optional[Tuple[float, np.ndarray]]:
    """
    Compute ray-segment intersection.
    
    Ray: R(t) = origin + t * direction, t >= 0
    Segment: S(u) = seg[0] + u * (seg[1] - seg[0]), u in [0, 1]
    
    Solves: origin + t * direction = seg[0] + u * (seg[1] - seg[0])
    
    Args:
        origin: Ray origin point, shape (2,)
        direction: Ray direction (should be normalized), shape (2,)
        seg: Line segment as shape (2, 2) array [[x0, y0], [x1, y1]]
        
    Returns:
        Tuple of (t, intersection_point) if valid intersection exists,
        None otherwise. Valid means t > EPS and 0 <= u <= 1.
    """
    # Segment vector
    seg_dir = seg[1] - seg[0]
    
    # Set up the linear system:
    # origin + t * direction = seg[0] + u * seg_dir
    # => t * direction - u * seg_dir = seg[0] - origin
    # 
    # In matrix form: [dx, -seg_dir_x] [t]   [seg[0]_x - ox]
    #                 [dy, -seg_dir_y] [u] = [seg[0]_y - oy]
    
    dx, dy = direction[0], direction[1]
    sx, sy = seg_dir[0], seg_dir[1]
    
    # Determinant of the 2x2 system
    det = dx * (-sy) - dy * (-sx)  # = -dx*sy + dy*sx = dy*sx - dx*sy
    
    if abs(det) < EPS:
        # Lines are parallel (or nearly so) - no unique intersection
        return None
    
    # Right-hand side
    rhs = seg[0] - origin
    
    # Solve using Cramer's rule
    # t = det([rhs_x, -sx], [rhs_y, -sy]) / det
    # u = det([dx, rhs_x], [dy, rhs_y]) / det
    
    t = (rhs[0] * (-sy) - rhs[1] * (-sx)) / det  # = (-rhs[0]*sy + rhs[1]*sx) / det
    u = (dx * rhs[1] - dy * rhs[0]) / det
    
    # Check validity: t > 0 (ahead of ray) and u in [0, 1] (on segment)
    if t <= EPS:
        return None
    if u < -EPS or u > 1.0 + EPS:
        return None
    
    # Compute intersection point
    intersection_point = origin + t * direction
    
    return t, intersection_point


def reflect_direction(
    direction: np.ndarray,
    wall: np.ndarray,
) -> np.ndarray:
    """
    Compute specular reflection of a direction off a wall.
    
    Uses the reflection formula: d_reflected = d - 2 * dot(d, n) * n
    where n is the unit normal to the wall.
    
    Args:
        direction: Incoming direction vector (should be normalized), shape (2,)
        wall: Wall segment as shape (2, 2) array [[x0, y0], [x1, y1]]
        
    Returns:
        Reflected direction vector (normalized), shape (2,)
    """
    # Wall tangent vector
    wall_tangent = wall[1] - wall[0]
    wall_tangent = normalize(wall_tangent)
    
    # Wall normal (perpendicular to tangent)
    # In 2D, rotate tangent by 90 degrees: (tx, ty) -> (-ty, tx)
    wall_normal = np.array([-wall_tangent[1], wall_tangent[0]], dtype=np.float64)
    
    # Reflection formula: d_reflected = d - 2 * dot(d, n) * n
    d = normalize(direction)
    dot_dn = np.dot(d, wall_normal)
    d_reflected = d - 2.0 * dot_dn * wall_normal
    
    return normalize(d_reflected)






