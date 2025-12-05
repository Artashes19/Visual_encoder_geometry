"""
Test and visualization script for the 2D ray tracer module.

Tests core functionality and generates visualization plots.
Run with: python test_ray_tracer.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ray_tracer_2d import (
    # Geometry
    normalize,
    intersect_ray_with_bounds,
    intersect_ray_with_segment,
    reflect_direction,
    # Tracing
    trace_ray,
    get_ray_path_length,
    get_reflection_point,
    # Rasterization
    ray_path_to_mask,
    wall_to_mask,
    segments_to_mask,
    # Sampling
    sample_no_wall_scene,
    sample_one_wall_scene,
    sample_ray_toward_wall,
    sample_wall,
    # Chunks
    sample_ray_chunks,
    compute_cumulative_arclength,
)


def test_normalize():
    """Test vector normalization."""
    print("Testing normalize...")
    
    v1 = np.array([3.0, 4.0])
    v1_norm = normalize(v1)
    assert np.allclose(np.linalg.norm(v1_norm), 1.0), "Normalized vector should have unit length"
    assert np.allclose(v1_norm, [0.6, 0.8]), f"Expected [0.6, 0.8], got {v1_norm}"
    
    v2 = np.array([0.0, 0.0])
    v2_norm = normalize(v2)
    assert np.allclose(v2_norm, [0.0, 0.0]), "Zero vector should normalize to zero"
    
    print("  normalize: PASSED")


def test_intersect_ray_with_bounds():
    """Test ray-bounds intersection."""
    print("Testing intersect_ray_with_bounds...")
    
    # Ray going right from center
    origin = np.array([112.0, 112.0])
    direction = np.array([1.0, 0.0])
    t, point = intersect_ray_with_bounds(origin, direction, 224, 224)
    assert np.allclose(point[0], 223.0), f"Expected x=223, got x={point[0]}"
    assert np.allclose(point[1], 112.0), f"Expected y=112, got y={point[1]}"
    print(f"  Right-going ray: t={t:.2f}, point={point}")
    
    # Ray going up-right (45 degrees)
    origin = np.array([50.0, 100.0])
    direction = normalize(np.array([1.0, -1.0]))  # up and right
    t, point = intersect_ray_with_bounds(origin, direction, 224, 224)
    print(f"  Up-right ray: t={t:.2f}, point={point}")
    # Should hit either top (y=0) or right (x=223) edge
    assert point[0] <= 223.0 + 1e-6 and point[1] >= -1e-6
    
    print("  intersect_ray_with_bounds: PASSED")


def test_intersect_ray_with_segment():
    """Test ray-segment intersection."""
    print("Testing intersect_ray_with_segment...")
    
    # Horizontal ray hitting vertical segment
    origin = np.array([50.0, 100.0])
    direction = np.array([1.0, 0.0])
    seg = np.array([[100.0, 50.0], [100.0, 150.0]])
    
    result = intersect_ray_with_segment(origin, direction, seg)
    assert result is not None, "Should intersect"
    t, point = result
    assert np.allclose(point, [100.0, 100.0]), f"Expected [100, 100], got {point}"
    print(f"  Horizontal ray hitting vertical segment: t={t:.2f}, point={point}")
    
    # Ray missing segment (parallel)
    origin = np.array([50.0, 100.0])
    direction = np.array([0.0, 1.0])  # vertical ray
    result = intersect_ray_with_segment(origin, direction, seg)
    assert result is None, "Parallel ray should not intersect"
    print("  Parallel ray: no intersection (correct)")
    
    # Ray in opposite direction
    origin = np.array([150.0, 100.0])
    direction = np.array([1.0, 0.0])  # going away from segment
    result = intersect_ray_with_segment(origin, direction, seg)
    assert result is None, "Ray going away should not intersect"
    print("  Ray going away: no intersection (correct)")
    
    print("  intersect_ray_with_segment: PASSED")


def test_reflect_direction():
    """Test specular reflection."""
    print("Testing reflect_direction...")
    
    # Ray hitting horizontal wall from above
    direction = np.array([0.0, 1.0])  # going down
    wall = np.array([[0.0, 100.0], [200.0, 100.0]])  # horizontal wall
    reflected = reflect_direction(direction, wall)
    assert np.allclose(reflected, [0.0, -1.0]), f"Expected [0, -1], got {reflected}"
    print(f"  Vertical ray on horizontal wall: {direction} -> {reflected}")
    
    # Ray hitting vertical wall from left
    direction = np.array([1.0, 0.0])  # going right
    wall = np.array([[100.0, 0.0], [100.0, 200.0]])  # vertical wall
    reflected = reflect_direction(direction, wall)
    assert np.allclose(reflected, [-1.0, 0.0]), f"Expected [-1, 0], got {reflected}"
    print(f"  Horizontal ray on vertical wall: {direction} -> {reflected}")
    
    # 45-degree incidence
    direction = normalize(np.array([1.0, 1.0]))
    wall = np.array([[0.0, 100.0], [200.0, 100.0]])  # horizontal wall
    reflected = reflect_direction(direction, wall)
    expected = normalize(np.array([1.0, -1.0]))
    assert np.allclose(reflected, expected) or np.allclose(reflected, -expected), \
        f"Expected ±{expected}, got {reflected}"
    print(f"  45-degree incidence: {direction} -> {reflected}")
    
    print("  reflect_direction: PASSED")


def test_trace_ray_no_wall():
    """Test ray tracing without a wall."""
    print("Testing trace_ray (no wall)...")
    
    origin = np.array([112.0, 112.0])
    direction = np.array([1.0, 0.0])
    
    segments = trace_ray(origin, direction, wall=None)
    assert len(segments) == 1, f"Expected 1 segment, got {len(segments)}"
    
    seg = segments[0]
    assert np.allclose(seg[0], origin), "Segment should start at origin"
    assert np.allclose(seg[1][0], 223.0), "Segment should end at right edge"
    
    print(f"  Single segment: {seg[0]} -> {seg[1]}")
    print("  trace_ray (no wall): PASSED")


def test_trace_ray_with_wall():
    """Test ray tracing with wall reflection."""
    print("Testing trace_ray (with wall)...")
    
    # Ray hitting a vertical wall
    origin = np.array([50.0, 112.0])
    direction = np.array([1.0, 0.0])  # going right
    wall = np.array([[100.0, 50.0], [100.0, 174.0]])  # vertical wall
    
    segments = trace_ray(origin, direction, wall=wall, max_bounces=1)
    assert len(segments) == 2, f"Expected 2 segments (with reflection), got {len(segments)}"
    
    # First segment: origin -> wall
    print(f"  Segment 1: {segments[0][0]} -> {segments[0][1]}")
    assert np.allclose(segments[0][0], origin), "First segment should start at origin"
    assert np.allclose(segments[0][1][0], 100.0, atol=0.5), "First segment should end at wall x=100"
    
    # Second segment: wall -> boundary (reflected)
    print(f"  Segment 2: {segments[1][0]} -> {segments[1][1]}")
    assert np.allclose(segments[1][0][0], 100.0, atol=0.5), "Second segment should start at wall"
    assert np.allclose(segments[1][1][0], 0.0, atol=0.5), "Reflected ray should hit left edge"
    
    # Check reflection point
    reflection_pt = get_reflection_point(segments)
    assert reflection_pt is not None, "Should have a reflection point"
    print(f"  Reflection point: {reflection_pt}")
    
    print("  trace_ray (with wall): PASSED")


def test_trace_ray_max_bounces_zero():
    """Test ray tracing with max_bounces=0 (no reflections allowed)."""
    print("Testing trace_ray (max_bounces=0)...")
    
    origin = np.array([50.0, 112.0])
    direction = np.array([1.0, 0.0])
    wall = np.array([[100.0, 50.0], [100.0, 174.0]])
    
    segments = trace_ray(origin, direction, wall=wall, max_bounces=0)
    assert len(segments) == 1, f"Expected 1 segment (no reflection), got {len(segments)}"
    
    # Should go straight to boundary, ignoring wall
    print(f"  Segment: {segments[0][0]} -> {segments[0][1]}")
    assert np.allclose(segments[0][1][0], 223.0, atol=0.5), "Should hit right edge, ignoring wall"
    
    print("  trace_ray (max_bounces=0): PASSED")


def test_sampling():
    """Test scene sampling functions."""
    print("Testing sampling...")
    
    rng = np.random.default_rng(42)
    
    # Test no-wall scene
    origin, direction = sample_no_wall_scene(rng=rng)
    assert origin.shape == (2,), "Origin should be shape (2,)"
    assert direction.shape == (2,), "Direction should be shape (2,)"
    assert np.allclose(np.linalg.norm(direction), 1.0), "Direction should be normalized"
    print(f"  No-wall scene: origin={origin}, dir={direction}")
    
    # Test one-wall scene
    origin, direction, wall = sample_one_wall_scene(rng=rng)
    assert wall.shape == (2, 2), "Wall should be shape (2, 2)"
    print(f"  One-wall scene: wall from {wall[0]} to {wall[1]}")
    
    # Test sampling ray toward wall
    wall = sample_wall(rng=rng)
    origin, direction = sample_ray_toward_wall(wall, rng=rng)
    # This should have a high hit rate
    result = intersect_ray_with_segment(origin, direction, wall)
    print(f"  Ray toward wall: origin={origin}, hits wall: {result is not None}")
    
    print("  sampling: PASSED")


def test_chunks():
    """Test chunk extraction."""
    print("Testing chunk extraction...")
    
    # Create a simple path with two segments
    seg1 = np.array([[0.0, 0.0], [100.0, 0.0]])  # length 100
    seg2 = np.array([[100.0, 0.0], [100.0, 50.0]])  # length 50
    segments = [seg1, seg2]
    
    total_length = get_ray_path_length(segments)
    assert np.allclose(total_length, 150.0), f"Expected length 150, got {total_length}"
    print(f"  Total path length: {total_length}")
    
    # Extract chunks
    chunk_t0, chunk_t1 = sample_ray_chunks(segments, chunk_length=30.0, gap=20.0)
    
    # chunk_t0: [0, 30]
    assert len(chunk_t0) >= 1, "chunk_t0 should have segments"
    t0_length = sum(np.linalg.norm(s[1] - s[0]) for s in chunk_t0)
    print(f"  chunk_t0 length: {t0_length}")
    
    # chunk_t1: [50, 80]
    assert len(chunk_t1) >= 1, "chunk_t1 should have segments"
    t1_length = sum(np.linalg.norm(s[1] - s[0]) for s in chunk_t1)
    print(f"  chunk_t1 length: {t1_length}")
    
    print("  chunk extraction: PASSED")


def test_rasterization():
    """Test mask rasterization."""
    print("Testing rasterization...")
    
    # Create a simple diagonal ray
    origin = np.array([20.0, 20.0])
    direction = normalize(np.array([1.0, 1.0]))
    
    segments = trace_ray(origin, direction, wall=None)
    mask = ray_path_to_mask(segments, thickness=1)
    
    assert mask.shape == (224, 224), f"Expected shape (224, 224), got {mask.shape}"
    assert mask.sum() > 0, "Mask should have non-zero pixels"
    print(f"  Ray mask: {mask.sum()} pixels")
    
    # Test wall mask
    wall = np.array([[50.0, 100.0], [150.0, 100.0]])
    wall_mask = wall_to_mask(wall, thickness=1)
    assert wall_mask.sum() > 0, "Wall mask should have non-zero pixels"
    print(f"  Wall mask: {wall_mask.sum()} pixels")
    
    print("  rasterization: PASSED")


def visualize_scenes(save_path: Path):
    """Generate visualization plots."""
    print("\nGenerating visualizations...")
    
    rng = np.random.default_rng(123)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Scene 1: No wall
    ax = axes[0, 0]
    origin, direction = sample_no_wall_scene(rng=rng)
    segments = trace_ray(origin, direction, wall=None)
    mask = ray_path_to_mask(segments, thickness=2)
    ax.imshow(mask, cmap='Blues', origin='upper')
    ax.plot(origin[0], origin[1], 'go', markersize=8, label='Origin')
    ax.set_title('No Wall')
    ax.set_xlim(0, 223)
    ax.set_ylim(223, 0)
    
    # Scene 2: With wall, ray misses
    ax = axes[0, 1]
    origin, direction, wall = sample_one_wall_scene(require_hit=False, rng=rng)
    segments = trace_ray(origin, direction, wall=wall, max_bounces=1)
    ray_mask = ray_path_to_mask(segments, thickness=2)
    w_mask = wall_to_mask(wall, thickness=3)
    combined = np.zeros((224, 224, 3), dtype=np.uint8)
    combined[:, :, 0] = w_mask * 255  # wall in red
    combined[:, :, 2] = ray_mask * 255  # ray in blue
    ax.imshow(combined, origin='upper')
    ax.plot(origin[0], origin[1], 'go', markersize=8)
    ax.set_title(f'With Wall ({"hit" if len(segments) > 1 else "miss"})')
    ax.set_xlim(0, 223)
    ax.set_ylim(223, 0)
    
    # Scene 3: With wall, ray hits (aimed toward wall)
    ax = axes[0, 2]
    wall = sample_wall(rng=rng)
    origin, direction = sample_ray_toward_wall(wall, rng=rng)
    segments = trace_ray(origin, direction, wall=wall, max_bounces=1)
    ray_mask = ray_path_to_mask(segments, thickness=2)
    w_mask = wall_to_mask(wall, thickness=3)
    combined = np.zeros((224, 224, 3), dtype=np.uint8)
    combined[:, :, 0] = w_mask * 255
    combined[:, :, 2] = ray_mask * 255
    ax.imshow(combined, origin='upper')
    ax.plot(origin[0], origin[1], 'go', markersize=8)
    ref_pt = get_reflection_point(segments)
    if ref_pt is not None:
        ax.plot(ref_pt[0], ref_pt[1], 'yo', markersize=10, label='Reflection')
    ax.set_title(f'Aimed at Wall ({"hit" if len(segments) > 1 else "miss"})')
    ax.set_xlim(0, 223)
    ax.set_ylim(223, 0)
    
    # Scene 4: Chunk visualization
    ax = axes[1, 0]
    wall = sample_wall(min_wall_length=60, max_wall_length=100, rng=rng)
    origin, direction = sample_ray_toward_wall(wall, rng=rng)
    segments = trace_ray(origin, direction, wall=wall, max_bounces=1)
    
    chunk_t0, chunk_t1 = sample_ray_chunks(segments, chunk_length=25.0, gap=15.0)
    
    t0_mask = segments_to_mask(chunk_t0, thickness=3) if chunk_t0 else np.zeros((224, 224), dtype=np.uint8)
    t1_mask = segments_to_mask(chunk_t1, thickness=3) if chunk_t1 else np.zeros((224, 224), dtype=np.uint8)
    full_mask = ray_path_to_mask(segments, thickness=1)
    
    combined = np.zeros((224, 224, 3), dtype=np.uint8)
    combined[:, :, 0] = t0_mask * 255  # chunk t0 in red
    combined[:, :, 1] = t1_mask * 255  # chunk t1 in green
    combined[:, :, 2] = full_mask * 128  # full path faint blue
    ax.imshow(combined, origin='upper')
    ax.set_title('Chunks: t0 (red), t1 (green)')
    ax.set_xlim(0, 223)
    ax.set_ylim(223, 0)
    
    # Scene 5: Multiple random scenes overlay
    ax = axes[1, 1]
    overlay = np.zeros((224, 224), dtype=np.float32)
    for i in range(10):
        origin, direction, wall = sample_one_wall_scene(require_hit=True, rng=rng)
        segments = trace_ray(origin, direction, wall=wall, max_bounces=1)
        mask = ray_path_to_mask(segments, thickness=1)
        overlay += mask.astype(np.float32)
    ax.imshow(overlay, cmap='hot', origin='upper')
    ax.set_title('10 Random Scenes Overlay')
    ax.set_xlim(0, 223)
    ax.set_ylim(223, 0)
    
    # Scene 6: Reflection geometry detail
    ax = axes[1, 2]
    # Create a controlled scene for clear visualization
    origin = np.array([30.0, 150.0])
    direction = normalize(np.array([1.0, -0.5]))
    wall = np.array([[100.0, 80.0], [180.0, 120.0]])
    
    segments = trace_ray(origin, direction, wall=wall, max_bounces=1)
    
    # Draw wall
    ax.plot([wall[0, 0], wall[1, 0]], [wall[0, 1], wall[1, 1]], 'r-', linewidth=4, label='Wall')
    
    # Draw ray segments
    colors = ['blue', 'cyan']
    for i, seg in enumerate(segments):
        ax.plot([seg[0, 0], seg[1, 0]], [seg[0, 1], seg[1, 1]], 
                color=colors[i % 2], linewidth=2, label=f'Segment {i+1}')
        ax.arrow(seg[0, 0], seg[0, 1], 
                 (seg[1, 0] - seg[0, 0]) * 0.3, (seg[1, 1] - seg[0, 1]) * 0.3,
                 head_width=5, head_length=3, fc=colors[i % 2], ec=colors[i % 2])
    
    ax.plot(origin[0], origin[1], 'go', markersize=10, label='Origin')
    ref_pt = get_reflection_point(segments)
    if ref_pt is not None:
        ax.plot(ref_pt[0], ref_pt[1], 'yo', markersize=10, label='Reflection')
    
    ax.set_xlim(0, 223)
    ax.set_ylim(223, 0)
    ax.set_aspect('equal')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('Reflection Geometry')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved visualization to {save_path}")
    plt.close()


def main():
    """Run all tests and generate visualizations."""
    print("=" * 60)
    print("2D Ray Tracer Test Suite")
    print("=" * 60)
    
    # Run unit tests
    test_normalize()
    test_intersect_ray_with_bounds()
    test_intersect_ray_with_segment()
    test_reflect_direction()
    test_trace_ray_no_wall()
    test_trace_ray_with_wall()
    test_trace_ray_max_bounces_zero()
    test_sampling()
    test_chunks()
    test_rasterization()
    
    print("\n" + "=" * 60)
    print("All tests PASSED!")
    print("=" * 60)
    
    # Generate visualizations
    save_path = Path("ray_tracer_visualization.png")
    visualize_scenes(save_path)
    
    print("\nDone!")


if __name__ == "__main__":
    main()






