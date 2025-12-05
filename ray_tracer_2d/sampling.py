"""
Random scene generation utilities for 2D ray tracing.

Provides functions to sample random rays and walls for dataset generation.
"""

import numpy as np
from typing import Optional, Tuple

from .geometry import normalize, intersect_ray_with_segment


def sample_no_wall_scene(
    width: int = 224,
    height: int = 224,
    margin: float = 5.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample a random ray (no wall) scene with uniform origin distribution.
    
    Args:
        width: Image width in pixels
        height: Image height in pixels
        margin: Margin from boundary for ray origin (avoid edge cases)
        rng: NumPy random generator for reproducibility. If None, uses default.
        
    Returns:
        Tuple of (origin, direction):
        - origin: shape (2,) as [x, y]
        - direction: shape (2,) as [dx, dy] (normalized)
    """
    if rng is None:
        rng = np.random.default_rng()
    
    # Sample ray origin uniformly inside the image with margin
    x = rng.uniform(margin, width - 1 - margin)
    y = rng.uniform(margin, height - 1 - margin)
    origin = np.array([x, y], dtype=np.float64)
    
    # Sample direction angle uniformly from [0, 2*pi)
    theta = rng.uniform(0, 2 * np.pi)
    direction = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
    
    return origin, direction


def sample_no_wall_scene_gaussian(
    width: int = 224,
    height: int = 224,
    sigma_fraction: float = 0.25,
    margin: float = 5.0,
    min_path_length: float = 0.0,
    max_attempts: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample a random ray (no wall) scene with Gaussian-centered origin.
    
    The origin is sampled from a 2D Gaussian centered at the image center,
    which makes longer ray paths more likely (origins tend to be away from edges).
    
    Args:
        width: Image width in pixels
        height: Image height in pixels
        sigma_fraction: Standard deviation as fraction of image size (default 0.25)
        margin: Margin from boundary for ray origin (hard clamp)
        min_path_length: Minimum required path length (resamples if too short)
        max_attempts: Maximum resampling attempts for min_path_length
        rng: NumPy random generator for reproducibility. If None, uses default.
        
    Returns:
        Tuple of (origin, direction):
        - origin: shape (2,) as [x, y]
        - direction: shape (2,) as [dx, dy] (normalized)
    """
    from .geometry import intersect_ray_with_bounds
    
    if rng is None:
        rng = np.random.default_rng()
    
    # Image center
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    
    # Standard deviation based on image size
    sigma_x = width * sigma_fraction
    sigma_y = height * sigma_fraction
    
    for _ in range(max_attempts):
        # Sample from 2D Gaussian centered at image center
        x = rng.normal(cx, sigma_x)
        y = rng.normal(cy, sigma_y)
        
        # Clamp to valid range with margin
        x = np.clip(x, margin, width - 1 - margin)
        y = np.clip(y, margin, height - 1 - margin)
        origin = np.array([x, y], dtype=np.float64)
        
        # Sample direction angle uniformly from [0, 2*pi)
        theta = rng.uniform(0, 2 * np.pi)
        direction = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
        
        # Check path length if minimum is specified
        if min_path_length > 0:
            t, _ = intersect_ray_with_bounds(origin, direction, width, height)
            if t < min_path_length:
                continue  # Too short, resample
        
        return origin, direction
    
    # Return last sample even if it doesn't meet min_path_length
    return origin, direction


def sample_wall(
    width: int = 224,
    height: int = 224,
    min_wall_length: float = 40.0,
    max_wall_length: float = 140.0,
    margin: float = 10.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sample a random wall segment.
    
    Args:
        width: Image width in pixels
        height: Image height in pixels
        min_wall_length: Minimum wall length in pixels
        max_wall_length: Maximum wall length in pixels
        margin: Margin from boundary for wall center
        rng: NumPy random generator for reproducibility
        
    Returns:
        Wall segment of shape (2, 2) as [[x0, y0], [x1, y1]]
    """
    if rng is None:
        rng = np.random.default_rng()
    
    # Sample wall center inside the image with margin
    cx = rng.uniform(margin, width - 1 - margin)
    cy = rng.uniform(margin, height - 1 - margin)
    
    # Sample wall length
    length = rng.uniform(min_wall_length, max_wall_length)
    
    # Sample wall orientation angle in [0, pi) (orientation, not direction)
    phi = rng.uniform(0, np.pi)
    
    # Compute wall endpoints
    dx = (length / 2) * np.cos(phi)
    dy = (length / 2) * np.sin(phi)
    
    start = np.array([cx - dx, cy - dy], dtype=np.float64)
    end = np.array([cx + dx, cy + dy], dtype=np.float64)
    
    wall = np.array([start, end], dtype=np.float64)
    
    return wall


def sample_one_wall_scene(
    width: int = 224,
    height: int = 224,
    min_wall_length: float = 40.0,
    max_wall_length: float = 140.0,
    margin: float = 5.0,
    wall_margin: float = 10.0,
    require_hit: bool = False,
    max_attempts: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample a random scene with one wall and a ray.
    
    Args:
        width: Image width in pixels
        height: Image height in pixels
        min_wall_length: Minimum wall length in pixels
        max_wall_length: Maximum wall length in pixels
        margin: Margin from boundary for ray origin
        wall_margin: Margin from boundary for wall center
        require_hit: If True, resample until ray hits the wall
        max_attempts: Maximum resampling attempts if require_hit is True
        rng: NumPy random generator for reproducibility
        
    Returns:
        Tuple of (origin, direction, wall):
        - origin: shape (2,) as [x, y]
        - direction: shape (2,) as [dx, dy] (normalized)
        - wall: shape (2, 2) as [[x0, y0], [x1, y1]]
    """
    if rng is None:
        rng = np.random.default_rng()
    
    # Sample wall
    wall = sample_wall(
        width=width,
        height=height,
        min_wall_length=min_wall_length,
        max_wall_length=max_wall_length,
        margin=wall_margin,
        rng=rng,
    )
    
    if not require_hit:
        # Sample ray without checking for wall hit
        origin, direction = sample_no_wall_scene(
            width=width,
            height=height,
            margin=margin,
            rng=rng,
        )
        return origin, direction, wall
    
    # Sample ray with rejection sampling until it hits the wall
    for _ in range(max_attempts):
        origin, direction = sample_no_wall_scene(
            width=width,
            height=height,
            margin=margin,
            rng=rng,
        )
        
        # Check if ray intersects wall
        result = intersect_ray_with_segment(origin, direction, wall)
        if result is not None:
            return origin, direction, wall
    
    # If we couldn't find a hitting ray, return the last one anyway
    # (caller can check if it actually hits)
    return origin, direction, wall


def sample_ray_hitting_wall(
    wall: np.ndarray,
    width: int = 224,
    height: int = 224,
    margin: float = 5.0,
    max_attempts: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Sample a ray that is guaranteed to hit a given wall.
    
    Uses rejection sampling to find a ray that intersects the wall.
    
    Args:
        wall: Wall segment, shape (2, 2)
        width: Image width in pixels
        height: Image height in pixels
        margin: Margin from boundary for ray origin
        max_attempts: Maximum number of sampling attempts
        rng: NumPy random generator for reproducibility
        
    Returns:
        Tuple of (origin, direction) if successful, None if max_attempts reached.
    """
    if rng is None:
        rng = np.random.default_rng()
    
    for _ in range(max_attempts):
        origin, direction = sample_no_wall_scene(
            width=width,
            height=height,
            margin=margin,
            rng=rng,
        )
        
        result = intersect_ray_with_segment(origin, direction, wall)
        if result is not None:
            return origin, direction
    
    return None


def sample_ray_toward_wall(
    wall: np.ndarray,
    width: int = 224,
    height: int = 224,
    margin: float = 5.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample a ray that is aimed toward a wall (high probability of hitting).
    
    Samples origin from image, then aims direction toward a random point on the wall.
    This gives a much higher hit rate than random sampling.
    
    Args:
        wall: Wall segment, shape (2, 2)
        width: Image width in pixels
        height: Image height in pixels
        margin: Margin from boundary for ray origin
        rng: NumPy random generator for reproducibility
        
    Returns:
        Tuple of (origin, direction):
        - origin: shape (2,) as [x, y]
        - direction: shape (2,) as [dx, dy] (normalized)
    """
    if rng is None:
        rng = np.random.default_rng()
    
    # Sample ray origin
    x = rng.uniform(margin, width - 1 - margin)
    y = rng.uniform(margin, height - 1 - margin)
    origin = np.array([x, y], dtype=np.float64)
    
    # Sample a random point on the wall
    u = rng.uniform(0, 1)
    wall_point = wall[0] + u * (wall[1] - wall[0])
    
    # Direction from origin toward wall point
    direction = normalize(wall_point - origin)
    
    return origin, direction

