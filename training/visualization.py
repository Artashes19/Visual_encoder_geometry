"""
Visualization utilities for TensorBoard logging during training.

Creates labeled, easy-to-read visualizations with:
- Panel labels (Wall, t₀, t₁, GT, Pred)
- IoU-based colored borders (green=good, red=poor)
- Reflection status indicators
- Grid layout for multiple samples
"""

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from typing import Optional
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec


def compute_iou(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    """
    Compute Intersection over Union between prediction and target.
    
    Args:
        pred: Predicted mask (H, W), values in [0, 1]
        target: Ground truth mask (H, W), values in [0, 1]
        threshold: Threshold for binarizing predictions
        
    Returns:
        IoU score in [0, 1]
    """
    pred_bin = (pred > threshold).astype(np.float32)
    target_bin = (target > threshold).astype(np.float32)
    
    intersection = (pred_bin * target_bin).sum()
    union = pred_bin.sum() + target_bin.sum() - intersection
    
    if union < 1e-6:
        return 1.0 if intersection < 1e-6 else 0.0
    
    return intersection / union


def has_reflection(walls_mask: np.ndarray) -> bool:
    """
    Check if a sample has a wall (and thus potentially a reflection).
    
    Args:
        walls_mask: Wall mask (H, W)
        
    Returns:
        True if wall is present (sum > 0)
    """
    return walls_mask.sum() > 0


def create_labeled_panel(
    ax: plt.Axes,
    image: np.ndarray,
    title: str,
    border_color: Optional[str] = None,
    cmap: str = 'gray',
) -> None:
    """
    Create a labeled image panel with optional colored border.
    
    Args:
        ax: Matplotlib axes
        image: Image to display (H, W)
        title: Title for the panel
        border_color: Border color ('green', 'red', or None)
        cmap: Colormap to use
    """
    ax.imshow(image, cmap=cmap, vmin=0, vmax=1)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.axis('off')
    
    if border_color:
        # Add colored border
        rect = patches.Rectangle(
            (0, 0), image.shape[1]-1, image.shape[0]-1,
            linewidth=4, edgecolor=border_color, facecolor='none'
        )
        ax.add_patch(rect)


def create_sample_visualization(
    walls: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    sample_idx: int = 0,
    show_iou_border: bool = True,
) -> plt.Figure:
    """
    Create a single sample visualization with labels and IoU border.
    
    Args:
        walls: Wall mask (H, W)
        t0: t₀ chunk mask (H, W)
        t1: t₁ chunk mask (H, W)
        gt: Ground truth mask (H, W)
        pred: Prediction mask (H, W)
        sample_idx: Sample index for title
        show_iou_border: Whether to add IoU-based border
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    # Compute IoU for border color
    iou = compute_iou(pred, gt)
    border_color = 'green' if iou > 0.5 else 'red'
    
    # Check if this sample has a wall (reflection)
    has_wall = has_reflection(walls)
    reflection_text = "Reflection: YES" if has_wall else "Reflection: NO"
    
    # Create panels
    panels = [
        (walls, 'Wall', 'Reds'),
        (t0, 't₀ (input)', 'Blues'),
        (t1, 't₁ (input)', 'Blues'),
        (gt, 'Ground Truth', 'gray'),
        (pred, f'Prediction\nIoU: {iou:.2f}', 'gray'),
    ]
    
    for ax, (img, title, cmap) in zip(axes, panels):
        # Add border only to prediction panel
        bc = border_color if title.startswith('Prediction') and show_iou_border else None
        create_labeled_panel(ax, img, title, border_color=bc, cmap=cmap)
    
    # Add reflection status as super title
    fig.suptitle(f'Sample {sample_idx} | {reflection_text}', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    return fig


def create_grid_visualization(
    x: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_images: int = 4,
) -> plt.Figure:
    """
    Create a grid visualization with multiple samples stacked vertically.
    
    Args:
        x: Input array (B, 3, H, W)
        y_true: Ground truth (B, 1, H, W)
        y_pred: Predictions (B, 1, H, W)
        max_images: Maximum number of samples to show
        
    Returns:
        Matplotlib figure with grid layout
    """
    B = min(max_images, x.shape[0])
    
    fig = plt.figure(figsize=(20, 4 * B + 1))
    gs = GridSpec(B, 5, figure=fig, hspace=0.3, wspace=0.05)
    
    # Column titles
    col_titles = ['Wall', 't₀ (input)', 't₁ (input)', 'Ground Truth', 'Prediction']
    
    for row in range(B):
        walls = x[row, 0]
        t0 = x[row, 1]
        t1 = x[row, 2]
        gt = y_true[row, 0]
        pred = y_pred[row, 0]
        
        # Compute IoU
        iou = compute_iou(pred, gt)
        border_color = 'green' if iou > 0.5 else 'red'
        has_wall = has_reflection(walls)
        
        panels = [walls, t0, t1, gt, pred]
        cmaps = ['Reds', 'Blues', 'Blues', 'gray', 'gray']
        
        for col, (img, cmap) in enumerate(zip(panels, cmaps)):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
            ax.axis('off')
            
            # Add column title on first row
            if row == 0:
                ax.set_title(col_titles[col], fontsize=11, fontweight='bold')
            
            # Add border to prediction panel
            if col == 4:
                rect = patches.Rectangle(
                    (0, 0), img.shape[1]-1, img.shape[0]-1,
                    linewidth=4, edgecolor=border_color, facecolor='none'
                )
                ax.add_patch(rect)
                
                # Add IoU text
                ax.text(
                    5, 15, f'IoU: {iou:.2f}',
                    fontsize=9, color='white', fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7)
                )
            
            # Add reflection status on first column
            if col == 0:
                status_text = "✓ Refl" if has_wall else "✗ No Refl"
                status_color = 'lime' if has_wall else 'orange'
                ax.text(
                    5, 15, status_text,
                    fontsize=9, color=status_color, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7)
                )
    
    return fig


def visualize_and_log_batch(
    x: torch.Tensor,
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    writer: SummaryWriter,
    tag_prefix: str,
    step: int,
    max_images: int = 4,
) -> None:
    """
    Create grid visualization and log to TensorBoard.
    
    Args:
        x: Input tensor (B, 3, H, W)
        y_true: Ground truth (B, 1, H, W)
        y_pred: Predictions (B, 1, H, W), sigmoid outputs
        writer: TensorBoard SummaryWriter
        tag_prefix: Tag prefix (e.g., "stage1" or "stage2")
        step: Current training step
        max_images: Maximum samples to show
    """
    x_np = x.detach().cpu().numpy()
    y_true_np = y_true.detach().cpu().numpy()
    y_pred_np = y_pred.detach().cpu().numpy()
    
    # Create grid visualization
    fig = create_grid_visualization(x_np, y_true_np, y_pred_np, max_images)
    
    # Convert figure to image array for TensorBoard
    fig.canvas.draw()
    
    # Use buffer_rgba() which works with newer matplotlib versions
    buf = fig.canvas.buffer_rgba()
    img_array = np.asarray(buf)[:, :, :3]  # Drop alpha channel, keep RGB
    
    # Log to TensorBoard (CHW format)
    img_tensor = torch.from_numpy(img_array.copy()).permute(2, 0, 1)
    writer.add_image(f"{tag_prefix}/grid", img_tensor, global_step=step)
    
    plt.close(fig)


def save_prediction_images(
    x: torch.Tensor,
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    save_dir: str,
    step: int,
    max_images: int = 4,
) -> None:
    """
    Save prediction visualizations to disk as high-quality PNG files.
    
    Args:
        x: Input tensor (B, 3, H, W)
        y_true: Ground truth (B, 1, H, W)
        y_pred: Predictions (B, 1, H, W)
        save_dir: Directory to save images
        step: Current training step
        max_images: Maximum samples to save
    """
    os.makedirs(save_dir, exist_ok=True)
    
    x_np = x.detach().cpu().numpy()
    y_true_np = y_true.detach().cpu().numpy()
    y_pred_np = y_pred.detach().cpu().numpy()
    
    # Save grid visualization
    fig = create_grid_visualization(x_np, y_true_np, y_pred_np, max_images)
    grid_path = os.path.join(save_dir, f"step_{step}_grid.png")
    fig.savefig(grid_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    # Also save individual sample visualizations
    B = min(max_images, x_np.shape[0])
    for i in range(B):
        fig = create_sample_visualization(
            walls=x_np[i, 0],
            t0=x_np[i, 1],
            t1=x_np[i, 2],
            gt=y_true_np[i, 0],
            pred=y_pred_np[i, 0],
            sample_idx=i,
        )
        sample_path = os.path.join(save_dir, f"step_{step}_sample_{i}.png")
        fig.savefig(sample_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)


def log_scalar_metrics(
    writer: SummaryWriter,
    tag_prefix: str,
    step: int,
    loss: float,
    **kwargs,
) -> None:
    """
    Log scalar metrics to TensorBoard.
    
    Args:
        writer: TensorBoard SummaryWriter
        tag_prefix: Prefix for metric tags
        step: Current training step
        loss: Training loss value
        **kwargs: Additional metrics to log
    """
    writer.add_scalar(f"{tag_prefix}/train_loss", loss, step)
    
    for name, value in kwargs.items():
        writer.add_scalar(f"{tag_prefix}/{name}", value, step)
