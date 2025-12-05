"""
Online data generation for U-Net training.

Generates training samples on-the-fly (no pre-saved dataset).
Each sample consists of:
- Input: 3 x H x W (walls_mask, t0_mask, t1_mask)
- Target: 1 x H x W (full_path_mask)
"""

import numpy as np
import torch
from typing import Tuple, Optional

from ray_tracer_2d import (
    trace_ray,
    sample_no_wall_scene_gaussian,
    sample_wall,
    sample_ray_toward_wall,
    sample_no_wall_scene,
    ray_path_to_mask,
    wall_to_mask,
    segments_to_mask,
    sample_ray_chunks,
    get_ray_path_length,
)


def build_sample_no_wall(
    width: int = 224,
    height: int = 224,
    chunk_length: float = 15.0,
    gap: float = 10.0,
    ray_thickness: int = 2,
    min_path_length: float = 45.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a single no-wall training sample.
    
    Args:
        width: Image width
        height: Image height
        chunk_length: Length of each chunk in pixels
        gap: Gap between chunks in pixels
        ray_thickness: Thickness of ray lines
        min_path_length: Minimum path length to ensure both chunks fit
        rng: Random number generator for reproducibility
        
    Returns:
        input_tensor: np.ndarray of shape (3, H, W), dtype float32
            Channel 0: walls_mask (all zeros for no-wall)
            Channel 1: t0_mask (first chunk)
            Channel 2: t1_mask (second chunk)
        target_mask: np.ndarray of shape (1, H, W), dtype float32
            Full ray path mask
    """
    if rng is None:
        rng = np.random.default_rng()
    
    # 1) Sample ray with Gaussian-centered origin (for longer paths)
    origin, direction = sample_no_wall_scene_gaussian(
        width=width,
        height=height,
        sigma_fraction=0.25,
        margin=10.0,
        min_path_length=min_path_length,
        rng=rng,
    )
    
    # 2) Trace ray (no wall, no bounces)
    segments = trace_ray(
        origin=origin,
        direction=direction,
        wall=None,
        max_bounces=0,
        width=width,
        height=height,
    )
    
    # 3) Full path mask (target)
    full_path_mask = ray_path_to_mask(
        segments,
        width=width,
        height=height,
        thickness=ray_thickness,
    )
    
    # 4) Extract t0 and t1 chunks
    segments_t0, segments_t1 = sample_ray_chunks(
        segments,
        chunk_length=chunk_length,
        gap=gap,
    )
    
    # 5) Rasterize chunks to masks
    t0_mask = segments_to_mask(
        segments_t0,
        width=width,
        height=height,
        thickness=ray_thickness,
    ) if segments_t0 else np.zeros((height, width), dtype=np.uint8)
    
    t1_mask = segments_to_mask(
        segments_t1,
        width=width,
        height=height,
        thickness=ray_thickness,
    ) if segments_t1 else np.zeros((height, width), dtype=np.uint8)
    
    # 6) No walls in no-wall scene
    walls_mask = np.zeros((height, width), dtype=np.float32)
    
    # 7) Stack into input and target
    input_tensor = np.stack(
        [walls_mask, t0_mask.astype(np.float32), t1_mask.astype(np.float32)],
        axis=0,
    )  # (3, H, W)
    
    target_mask = full_path_mask[np.newaxis, ...].astype(np.float32)  # (1, H, W)
    
    return input_tensor, target_mask


def build_sample_one_wall(
    width: int = 224,
    height: int = 224,
    chunk_length: float = 15.0,
    gap: float = 10.0,
    ray_thickness: int = 2,
    wall_thickness: int = 2,
    min_wall_length: float = 50.0,
    max_wall_length: float = 120.0,
    wall_margin: float = 20.0,
    origin_margin: float = 15.0,
    require_hit: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a single one-wall training sample.
    
    Args:
        width: Image width
        height: Image height
        chunk_length: Length of each chunk in pixels
        gap: Gap between chunks in pixels
        ray_thickness: Thickness of ray lines
        wall_thickness: Thickness of wall line
        min_wall_length: Minimum wall length
        max_wall_length: Maximum wall length
        wall_margin: Margin for wall center from boundary
        origin_margin: Margin for ray origin from boundary
        require_hit: If True, ray is guaranteed to hit the wall (reflect)
        rng: Random number generator for reproducibility
        
    Returns:
        input_tensor: np.ndarray of shape (3, H, W), dtype float32
        target_mask: np.ndarray of shape (1, H, W), dtype float32
    """
    if rng is None:
        rng = np.random.default_rng()
    
    # 1) Sample wall
    wall = sample_wall(
        width=width,
        height=height,
        min_wall_length=min_wall_length,
        max_wall_length=max_wall_length,
        margin=wall_margin,
        rng=rng,
    )
    
    # 2) Sample ray
    if require_hit:
        # Aim ray toward wall for guaranteed hit
        origin, direction = sample_ray_toward_wall(
            wall,
            width=width,
            height=height,
            margin=origin_margin,
            rng=rng,
        )
    else:
        # Random ray (may or may not hit wall)
        origin, direction = sample_no_wall_scene(
            width=width,
            height=height,
            margin=origin_margin,
            rng=rng,
        )
    
    # 3) Trace ray with 1 bounce allowed
    segments = trace_ray(
        origin=origin,
        direction=direction,
        wall=wall,
        max_bounces=1,
        width=width,
        height=height,
    )
    
    # 4) Full path mask (target)
    full_path_mask = ray_path_to_mask(
        segments,
        width=width,
        height=height,
        thickness=ray_thickness,
    )
    
    # 5) Wall mask
    walls_mask = wall_to_mask(
        wall,
        width=width,
        height=height,
        thickness=wall_thickness,
    )
    
    # 6) Extract t0 and t1 chunks
    segments_t0, segments_t1 = sample_ray_chunks(
        segments,
        chunk_length=chunk_length,
        gap=gap,
    )
    
    # 7) Rasterize chunks
    t0_mask = segments_to_mask(
        segments_t0,
        width=width,
        height=height,
        thickness=ray_thickness,
    ) if segments_t0 else np.zeros((height, width), dtype=np.uint8)
    
    t1_mask = segments_to_mask(
        segments_t1,
        width=width,
        height=height,
        thickness=ray_thickness,
    ) if segments_t1 else np.zeros((height, width), dtype=np.uint8)
    
    # 8) Stack into input and target
    input_tensor = np.stack(
        [walls_mask.astype(np.float32), 
         t0_mask.astype(np.float32), 
         t1_mask.astype(np.float32)],
        axis=0,
    )  # (3, H, W)
    
    target_mask = full_path_mask[np.newaxis, ...].astype(np.float32)  # (1, H, W)
    
    return input_tensor, target_mask


def sample_stage1_batch(
    batch_size: int,
    width: int = 224,
    height: int = 224,
    chunk_length: float = 15.0,
    gap: float = 10.0,
    ray_thickness: int = 2,
    min_path_length: float = 45.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a batch of no-wall samples for Stage 1 training.
    
    Each call generates fresh random samples (online training).
    
    Args:
        batch_size: Number of samples in the batch
        width: Image width
        height: Image height
        chunk_length: Chunk length in pixels
        gap: Gap between chunks in pixels
        ray_thickness: Thickness of ray lines
        min_path_length: Minimum path length
        rng: Random number generator
        
    Returns:
        x: torch.Tensor of shape (B, 3, H, W)
        y: torch.Tensor of shape (B, 1, H, W)
    """
    if rng is None:
        rng = np.random.default_rng()
    
    xs = []
    ys = []
    
    for _ in range(batch_size):
        x_np, y_np = build_sample_no_wall(
            width=width,
            height=height,
            chunk_length=chunk_length,
            gap=gap,
            ray_thickness=ray_thickness,
            min_path_length=min_path_length,
            rng=rng,
        )
        xs.append(x_np)
        ys.append(y_np)
    
    x = torch.from_numpy(np.stack(xs, axis=0))  # (B, 3, H, W)
    y = torch.from_numpy(np.stack(ys, axis=0))  # (B, 1, H, W)
    
    return x, y


def sample_stage2_batch(
    batch_size: int,
    width: int = 224,
    height: int = 224,
    chunk_length: float = 15.0,
    gap: float = 10.0,
    ray_thickness: int = 2,
    wall_thickness: int = 2,
    min_path_length: float = 45.0,
    min_wall_length: float = 50.0,
    max_wall_length: float = 120.0,
    wall_margin: float = 20.0,
    origin_margin: float = 15.0,
    prob_no_wall: float = 0.5,
    prob_require_hit: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a batch for Stage 2 training (50/50 no-wall / one-wall mix).
    
    For wall scenes, 50% have guaranteed reflections (require_hit=True).
    Each call generates fresh random samples (online training).
    
    Args:
        batch_size: Number of samples in the batch
        width: Image width
        height: Image height
        chunk_length: Chunk length in pixels
        gap: Gap between chunks in pixels
        ray_thickness: Thickness of ray lines
        wall_thickness: Thickness of wall lines
        min_path_length: Minimum path length for no-wall scenes
        min_wall_length: Minimum wall length
        max_wall_length: Maximum wall length
        wall_margin: Margin for wall center
        origin_margin: Margin for ray origin
        prob_no_wall: Probability of no-wall scene (default 0.5)
        prob_require_hit: For wall scenes, probability of guaranteed hit (default 0.5)
        rng: Random number generator
        
    Returns:
        x: torch.Tensor of shape (B, 3, H, W)
        y: torch.Tensor of shape (B, 1, H, W)
    """
    if rng is None:
        rng = np.random.default_rng()
    
    xs = []
    ys = []
    
    for _ in range(batch_size):
        if rng.random() < prob_no_wall:
            # No-wall scene
            x_np, y_np = build_sample_no_wall(
                width=width,
                height=height,
                chunk_length=chunk_length,
                gap=gap,
                ray_thickness=ray_thickness,
                min_path_length=min_path_length,
                rng=rng,
            )
        else:
            # One-wall scene
            # Decide if this wall scene should require a hit
            require_hit = rng.random() < prob_require_hit
            
            x_np, y_np = build_sample_one_wall(
                width=width,
                height=height,
                chunk_length=chunk_length,
                gap=gap,
                ray_thickness=ray_thickness,
                wall_thickness=wall_thickness,
                min_wall_length=min_wall_length,
                max_wall_length=max_wall_length,
                wall_margin=wall_margin,
                origin_margin=origin_margin,
                require_hit=require_hit,
                rng=rng,
            )
        
        xs.append(x_np)
        ys.append(y_np)
    
    x = torch.from_numpy(np.stack(xs, axis=0))  # (B, 3, H, W)
    y = torch.from_numpy(np.stack(ys, axis=0))  # (B, 1, H, W)
    
    return x, y






