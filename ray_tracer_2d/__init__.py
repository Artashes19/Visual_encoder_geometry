"""
Lightweight 2D Ray Tracer for Synthetic Data Generation

A minimal, self-contained module for 2D ray tracing in a "billiards" /
line-extrapolation benchmark. Supports:
- 224x224 image bounds
- 0 or 1 wall per scene
- 0 or 1 reflection (configurable max bounces)
- Continuous geometry (segments, reflection points)
- Rasterized masks

Example usage:
    from ray_tracer_2d import (
        trace_ray, sample_one_wall_scene, ray_path_to_mask, wall_to_mask
    )
    
    # Sample a random scene
    origin, direction, wall = sample_one_wall_scene(require_hit=True)
    
    # Trace the ray
    segments = trace_ray(origin, direction, wall=wall, max_bounces=1)
    
    # Create masks
    ray_mask = ray_path_to_mask(segments)
    wall_mask = wall_to_mask(wall)
"""

# Core geometry utilities
from .geometry import (
    normalize,
    intersect_ray_with_bounds,
    intersect_ray_with_segment,
    reflect_direction,
)

# Main ray tracing
from .tracer import (
    trace_ray,
    is_point_inside_bounds,
    get_ray_path_length,
    get_reflection_point,
)

# Rasterization / mask generation
from .rasterization import (
    rasterize_segment_to_mask,
    ray_path_to_mask,
    wall_to_mask,
    point_to_mask,
    segments_to_mask,
)

# Scene sampling
from .sampling import (
    sample_no_wall_scene,
    sample_no_wall_scene_gaussian,
    sample_wall,
    sample_one_wall_scene,
    sample_ray_hitting_wall,
    sample_ray_toward_wall,
)

# Chunk extraction for input channels
from .chunks import (
    compute_cumulative_arclength,
    extract_subsegment_at_arclength,
    sample_ray_chunks,
    sample_ray_chunks_symmetric,
    get_point_at_arclength,
)

__all__ = [
    # Geometry
    "normalize",
    "intersect_ray_with_bounds",
    "intersect_ray_with_segment",
    "reflect_direction",
    # Tracing
    "trace_ray",
    "is_point_inside_bounds",
    "get_ray_path_length",
    "get_reflection_point",
    # Rasterization
    "rasterize_segment_to_mask",
    "ray_path_to_mask",
    "wall_to_mask",
    "point_to_mask",
    "segments_to_mask",
    # Sampling
    "sample_no_wall_scene",
    "sample_no_wall_scene_gaussian",
    "sample_wall",
    "sample_one_wall_scene",
    "sample_ray_hitting_wall",
    "sample_ray_toward_wall",
    # Chunks
    "compute_cumulative_arclength",
    "extract_subsegment_at_arclength",
    "sample_ray_chunks",
    "sample_ray_chunks_symmetric",
    "get_point_at_arclength",
]

