"""
Visualize 10 no-wall scenes with all requested components:
- Full ray path (continuous segments)
- Full-path binary mask
- Wall mask (empty for no-wall scenes)
- Two short "chunks" (t0 and t1) as input channels
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ray_tracer_2d import (
    trace_ray,
    sample_no_wall_scene,
    sample_no_wall_scene_gaussian,
    ray_path_to_mask,
    wall_to_mask,
    segments_to_mask,
    sample_ray_chunks,
    get_ray_path_length,
)


def visualize_single_scene(ax_row, scene_idx, origin, direction, segments, 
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
    
    # Draw ray segments
    for i, seg in enumerate(segments):
        ax.plot([seg[0, 0], seg[1, 0]], [seg[0, 1], seg[1, 1]], 
                'b-', linewidth=2)
        # Arrow to show direction
        mid = (seg[0] + seg[1]) / 2
        direction_vec = seg[1] - seg[0]
        direction_vec = direction_vec / (np.linalg.norm(direction_vec) + 1e-9) * 15
        ax.annotate('', xy=(mid[0] + direction_vec[0], mid[1] + direction_vec[1]),
                    xytext=(mid[0], mid[1]),
                    arrowprops=dict(arrowstyle='->', color='blue', lw=1.5))
    
    # Mark origin
    ax.plot(origin[0], origin[1], 'go', markersize=8)
    
    # Mark exit point
    if segments:
        exit_pt = segments[-1][1]
        ax.plot(exit_pt[0], exit_pt[1], 'rx', markersize=8)
    
    ax.set_title(f'Scene {scene_idx + 1}: Geometry', fontsize=9)
    ax.set_xticks([0, 112, 223])
    ax.set_yticks([0, 112, 223])
    
    # Column 1: Full ray path mask
    ax = ax_row[1]
    full_mask = ray_path_to_mask(segments, width, height, thickness=2)
    ax.imshow(full_mask, cmap='Blues', origin='upper', vmin=0, vmax=1)
    ax.set_title('Full Path Mask', fontsize=9)
    ax.axis('off')
    
    # Column 2: Wall mask (empty for no-wall scene)
    ax = ax_row[2]
    w_mask = wall_to_mask(None, width, height)  # Empty mask
    ax.imshow(w_mask, cmap='Reds', origin='upper', vmin=0, vmax=1)
    ax.set_title('Wall Mask (empty)', fontsize=9)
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
    """Generate 10 no-wall scene visualizations."""
    
    rng = np.random.default_rng(42)
    
    # Parameters
    n_scenes = 10
    width, height = 224, 224
    chunk_length = 15.0  # pixels (halved from 30)
    gap = 10.0  # pixels between chunks (halved from 20)
    
    # Minimum path length to ensure both chunks fit
    # Need: 2 * chunk_length + gap = 2*15 + 10 = 40 pixels minimum
    min_path_length = 2 * chunk_length + gap + 5.0  # 45 pixels with buffer
    
    # Create figure: 10 rows (scenes) x 5 columns (visualizations)
    fig, axes = plt.subplots(n_scenes, 5, figsize=(18, 36))
    
    # Column headers
    col_titles = ['Continuous Geometry', 'Full Path Mask', 'Wall Mask', 
                  f'Chunk t₀ [0, {chunk_length:.0f}]', 
                  f'Chunk t₁ [{chunk_length + gap:.0f}, {2*chunk_length + gap:.0f}]']
    
    print("Generating 10 no-wall scenes (Gaussian origin, min path length)...")
    print(f"Chunk length: {chunk_length} px, Gap: {gap} px")
    print(f"Minimum path length: {min_path_length} px")
    print("=" * 60)
    
    for i in range(n_scenes):
        # Sample scene with Gaussian-centered origin and minimum path length
        origin, direction = sample_no_wall_scene_gaussian(
            width=width, height=height, 
            sigma_fraction=0.25,  # Gaussian std = 25% of image size
            margin=10.0,
            min_path_length=min_path_length,
            rng=rng
        )
        
        # Trace ray (no wall, so just one segment to boundary)
        segments = trace_ray(
            origin, direction, wall=None, max_bounces=0, 
            width=width, height=height
        )
        
        # Get path length
        path_length = get_ray_path_length(segments)
        
        # Extract chunks
        chunk_t0, chunk_t1 = sample_ray_chunks(segments, chunk_length, gap)
        
        # Print info
        print(f"Scene {i + 1}:")
        print(f"  Origin: ({origin[0]:.1f}, {origin[1]:.1f})")
        print(f"  Direction: ({direction[0]:.3f}, {direction[1]:.3f})")
        print(f"  Path length: {path_length:.1f} pixels")
        print(f"  Exit point: ({segments[-1][1][0]:.1f}, {segments[-1][1][1]:.1f})")
        print(f"  Chunk t0: {len(chunk_t0)} segment(s)")
        print(f"  Chunk t1: {len(chunk_t1)} segment(s)")
        print()
        
        # Visualize
        visualize_single_scene(
            axes[i], i, origin, direction, segments,
            chunk_t0, chunk_t1, width, height
        )
    
    # Add column titles at the top
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=11, fontweight='bold', pad=10)
    
    plt.tight_layout()
    
    # Save
    save_path = Path("no_wall_scenes_visualization.png")
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='white')
    print(f"Saved visualization to {save_path}")
    plt.close()
    
    # Also create a combined view showing all masks overlaid
    print("\nGenerating combined overlay view...")
    
    fig2, axes2 = plt.subplots(2, 5, figsize=(20, 8))
    
    rng2 = np.random.default_rng(42)  # Same seed for reproducibility
    
    for i in range(10):
        row = i // 5
        col = i % 5
        ax = axes2[row, col]
        
        # Sample with Gaussian-centered origin and min path length
        origin, direction = sample_no_wall_scene_gaussian(
            width=width, height=height, 
            sigma_fraction=0.25,
            margin=10.0,
            min_path_length=min_path_length,
            rng=rng2
        )
        segments = trace_ray(origin, direction, wall=None, width=width, height=height)
        chunk_t0, chunk_t1 = sample_ray_chunks(segments, chunk_length, gap)
        
        # Create RGB overlay
        full_mask = ray_path_to_mask(segments, width, height, thickness=1)
        t0_mask = segments_to_mask(chunk_t0, width, height, thickness=3) if chunk_t0 else np.zeros((height, width), dtype=np.uint8)
        t1_mask = segments_to_mask(chunk_t1, width, height, thickness=3) if chunk_t1 else np.zeros((height, width), dtype=np.uint8)
        
        # Combine: t0 = Red, t1 = Green, full path = Blue (faint)
        combined = np.zeros((height, width, 3), dtype=np.uint8)
        combined[:, :, 0] = np.clip(t0_mask * 255, 0, 255)  # Red channel
        combined[:, :, 1] = np.clip(t1_mask * 255, 0, 255)  # Green channel
        combined[:, :, 2] = np.clip(full_mask * 100, 0, 255)  # Blue channel (faint)
        
        ax.imshow(combined, origin='upper')
        ax.plot(origin[0], origin[1], 'wo', markersize=6, markeredgecolor='black')
        ax.set_title(f'Scene {i + 1}', fontsize=10)
        ax.axis('off')
    
    plt.suptitle('10 No-Wall Scenes: t₀ (Red) | t₁ (Green) | Full Path (Blue)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path2 = Path("no_wall_scenes_overlay.png")
    plt.savefig(save_path2, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved overlay to {save_path2}")
    plt.close()
    
    print("\nDone!")


if __name__ == "__main__":
    main()

