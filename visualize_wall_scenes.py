"""
Visualize 10 scenes WITH walls and guaranteed reflections.

Shows all components:
- Full ray path (continuous segments with reflection)
- Full-path binary mask
- Wall mask
- Two short "chunks" (t0 and t1) as input channels
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ray_tracer_2d import (
    trace_ray,
    sample_wall,
    sample_ray_toward_wall,
    ray_path_to_mask,
    wall_to_mask,
    segments_to_mask,
    sample_ray_chunks,
    get_ray_path_length,
    get_reflection_point,
)


def visualize_single_scene(ax_row, scene_idx, origin, direction, wall, segments, 
                           chunk_t0, chunk_t1, width=224, height=224):
    """
    Visualize a single scene across a row of subplots.
    
    ax_row: list of 5 axes [continuous, full_mask, wall_mask, chunk_t0, chunk_t1]
    """
    # Column 0: Continuous geometry (line plot)
    ax = ax_row[0]
    ax.set_xlim(0, width - 1)
    ax.set_ylim(height - 1, 0)  # y-axis inverted (image coords)
    ax.set_aspect('equal')
    
    # Draw wall (thick red line)
    ax.plot([wall[0, 0], wall[1, 0]], [wall[0, 1], wall[1, 1]], 
            'r-', linewidth=4, label='Wall')
    
    # Draw ray segments with different colors for before/after reflection
    colors = ['blue', 'cyan']
    labels = ['Incident', 'Reflected']
    for i, seg in enumerate(segments):
        ax.plot([seg[0, 0], seg[1, 0]], [seg[0, 1], seg[1, 1]], 
                color=colors[i % 2], linewidth=2, label=labels[i % 2] if i < 2 else None)
        # Arrow to show direction
        mid = (seg[0] + seg[1]) / 2
        direction_vec = seg[1] - seg[0]
        norm = np.linalg.norm(direction_vec)
        if norm > 1e-6:
            direction_vec = direction_vec / norm * 15
            ax.annotate('', xy=(mid[0] + direction_vec[0], mid[1] + direction_vec[1]),
                        xytext=(mid[0], mid[1]),
                        arrowprops=dict(arrowstyle='->', color=colors[i % 2], lw=1.5))
    
    # Mark origin (green)
    ax.plot(origin[0], origin[1], 'go', markersize=8, label='Origin')
    
    # Mark reflection point (yellow) if exists
    ref_pt = get_reflection_point(segments)
    if ref_pt is not None:
        ax.plot(ref_pt[0], ref_pt[1], 'yo', markersize=10, markeredgecolor='black', 
                label='Reflection')
    
    # Mark exit point (red X)
    if segments:
        exit_pt = segments[-1][1]
        ax.plot(exit_pt[0], exit_pt[1], 'rx', markersize=8)
    
    ax.set_title(f'Scene {scene_idx + 1}: Geometry', fontsize=9)
    ax.set_xticks([0, 112, 223])
    ax.set_yticks([0, 112, 223])
    ax.legend(loc='upper right', fontsize=6)
    
    # Column 1: Full ray path mask
    ax = ax_row[1]
    full_mask = ray_path_to_mask(segments, width, height, thickness=2)
    ax.imshow(full_mask, cmap='Blues', origin='upper', vmin=0, vmax=1)
    ax.set_title('Full Path Mask', fontsize=9)
    ax.axis('off')
    
    # Column 2: Wall mask
    ax = ax_row[2]
    w_mask = wall_to_mask(wall, width, height, thickness=3)
    ax.imshow(w_mask, cmap='Reds', origin='upper', vmin=0, vmax=1)
    ax.set_title('Wall Mask', fontsize=9)
    ax.axis('off')
    
    # Column 3: Chunk t0 mask
    ax = ax_row[3]
    if chunk_t0:
        t0_mask = segments_to_mask(chunk_t0, width, height, thickness=2)
    else:
        t0_mask = np.zeros((height, width), dtype=np.uint8)
    ax.imshow(t0_mask, cmap='Greens', origin='upper', vmin=0, vmax=1)
    ax.set_title('Chunk t₀', fontsize=9)
    ax.axis('off')
    
    # Column 4: Chunk t1 mask
    ax = ax_row[4]
    if chunk_t1:
        t1_mask = segments_to_mask(chunk_t1, width, height, thickness=2)
    else:
        t1_mask = np.zeros((height, width), dtype=np.uint8)
    ax.imshow(t1_mask, cmap='Oranges', origin='upper', vmin=0, vmax=1)
    ax.set_title('Chunk t₁', fontsize=9)
    ax.axis('off')


def main():
    """Generate 10 wall scene visualizations with guaranteed reflections."""
    
    rng = np.random.default_rng(42)
    
    # Parameters
    n_scenes = 10
    width, height = 224, 224
    chunk_length = 15.0  # pixels
    gap = 10.0  # pixels between chunks
    
    # Create figure: 10 rows (scenes) x 5 columns (visualizations)
    fig, axes = plt.subplots(n_scenes, 5, figsize=(18, 36))
    
    # Column headers
    col_titles = ['Continuous Geometry', 'Full Path Mask', 'Wall Mask', 
                  f'Chunk t₀ [0, {chunk_length:.0f}]', 
                  f'Chunk t₁ [{chunk_length + gap:.0f}, {2*chunk_length + gap:.0f}]']
    
    print("Generating 10 wall scenes with guaranteed reflections...")
    print(f"Chunk length: {chunk_length} px, Gap: {gap} px")
    print("=" * 60)
    
    for i in range(n_scenes):
        # Sample wall
        wall = sample_wall(
            width=width, height=height,
            min_wall_length=50.0, max_wall_length=120.0,
            margin=20.0, rng=rng
        )
        
        # Sample ray that is aimed toward the wall (guarantees hit)
        origin, direction = sample_ray_toward_wall(
            wall, width=width, height=height, margin=15.0, rng=rng
        )
        
        # Trace ray with 1 bounce allowed
        segments = trace_ray(
            origin, direction, wall=wall, max_bounces=1,
            width=width, height=height
        )
        
        # Get path length and reflection info
        path_length = get_ray_path_length(segments)
        ref_pt = get_reflection_point(segments)
        has_reflection = ref_pt is not None
        
        # Extract chunks
        chunk_t0, chunk_t1 = sample_ray_chunks(segments, chunk_length, gap)
        
        # Print info
        print(f"Scene {i + 1}:")
        print(f"  Origin: ({origin[0]:.1f}, {origin[1]:.1f})")
        print(f"  Direction: ({direction[0]:.3f}, {direction[1]:.3f})")
        print(f"  Wall: ({wall[0, 0]:.1f}, {wall[0, 1]:.1f}) -> ({wall[1, 0]:.1f}, {wall[1, 1]:.1f})")
        print(f"  Path length: {path_length:.1f} pixels")
        print(f"  Segments: {len(segments)}")
        print(f"  Reflection: {'YES at ({:.1f}, {:.1f})'.format(ref_pt[0], ref_pt[1]) if has_reflection else 'NO'}")
        print(f"  Chunk t0: {len(chunk_t0)} segment(s), Chunk t1: {len(chunk_t1)} segment(s)")
        print()
        
        # Visualize
        visualize_single_scene(
            axes[i], i, origin, direction, wall, segments,
            chunk_t0, chunk_t1, width, height
        )
    
    # Add column titles at the top
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=11, fontweight='bold', pad=10)
    
    plt.tight_layout()
    
    # Save
    save_path = Path("wall_scenes_visualization.png")
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='white')
    print(f"Saved visualization to {save_path}")
    plt.close()
    
    # Also create a combined overlay view
    print("\nGenerating combined overlay view...")
    
    fig2, axes2 = plt.subplots(2, 5, figsize=(20, 8))
    
    rng2 = np.random.default_rng(42)  # Same seed for reproducibility
    
    for i in range(10):
        row = i // 5
        col = i % 5
        ax = axes2[row, col]
        
        # Sample wall and ray toward it
        wall = sample_wall(
            width=width, height=height,
            min_wall_length=50.0, max_wall_length=120.0,
            margin=20.0, rng=rng2
        )
        origin, direction = sample_ray_toward_wall(
            wall, width=width, height=height, margin=15.0, rng=rng2
        )
        
        # Trace with reflection
        segments = trace_ray(origin, direction, wall=wall, max_bounces=1,
                            width=width, height=height)
        chunk_t0, chunk_t1 = sample_ray_chunks(segments, chunk_length, gap)
        
        # Create RGB overlay
        full_mask = ray_path_to_mask(segments, width, height, thickness=1)
        w_mask = wall_to_mask(wall, width, height, thickness=2)
        t0_mask = segments_to_mask(chunk_t0, width, height, thickness=3) if chunk_t0 else np.zeros((height, width), dtype=np.uint8)
        t1_mask = segments_to_mask(chunk_t1, width, height, thickness=3) if chunk_t1 else np.zeros((height, width), dtype=np.uint8)
        
        # Combine: wall = white, t0 = Red, t1 = Green, full path = Blue (faint)
        combined = np.zeros((height, width, 3), dtype=np.uint8)
        combined[:, :, 0] = np.clip(t0_mask * 255 + w_mask * 200, 0, 255)  # Red: t0 + wall
        combined[:, :, 1] = np.clip(t1_mask * 255 + w_mask * 200, 0, 255)  # Green: t1 + wall
        combined[:, :, 2] = np.clip(full_mask * 100 + w_mask * 200, 0, 255)  # Blue: path + wall
        
        ax.imshow(combined, origin='upper')
        ax.plot(origin[0], origin[1], 'wo', markersize=6, markeredgecolor='black')
        
        # Mark reflection point
        ref_pt = get_reflection_point(segments)
        if ref_pt is not None:
            ax.plot(ref_pt[0], ref_pt[1], 'yo', markersize=8, markeredgecolor='black')
        
        ax.set_title(f'Scene {i + 1}' + (' ✓' if len(segments) > 1 else ' ✗'), fontsize=10)
        ax.axis('off')
    
    plt.suptitle('10 Wall Scenes: t₀ (Red) | t₁ (Green) | Path (Blue) | Wall (White) | Reflection (Yellow)', 
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    save_path2 = Path("wall_scenes_overlay.png")
    plt.savefig(save_path2, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved overlay to {save_path2}")
    plt.close()
    
    print("\nDone!")


if __name__ == "__main__":
    main()






