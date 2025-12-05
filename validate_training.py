#!/usr/bin/env python
"""
Validation script for the training pipeline.

Runs several checks before full training:
1. Sample Diversity: Verify training samples are different each time
2. Overfitting Test: Model can memorize a single sample
3. Tensor Shapes & Values: Input/output shapes and value ranges
4. Gradient Flow: No dead neurons, gradients flowing properly
5. Sample Visualization: Save example samples as PNG
6. TensorBoard Setup: Provide instructions for monitoring

Run with: python validate_training.py
"""

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from networks.unet.unet import UNetModel
from training.data_generator import (
    build_sample_no_wall,
    build_sample_one_wall,
    sample_stage1_batch,
    sample_stage2_batch,
)


def check_sample_diversity():
    """
    CHECK 1: Verify that training samples are different each time.
    """
    print("\n" + "=" * 60)
    print("CHECK 1: Sample Diversity")
    print("=" * 60)
    
    rng = np.random.default_rng(42)
    
    # Generate 5 samples and check they're all different
    samples = []
    for i in range(5):
        x, y = build_sample_no_wall(rng=rng)
        samples.append((x.copy(), y.copy()))
    
    # Check pairwise differences
    all_different = True
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            x_diff = np.abs(samples[i][0] - samples[j][0]).sum()
            y_diff = np.abs(samples[i][1] - samples[j][1]).sum()
            
            if x_diff < 1.0 or y_diff < 1.0:
                print(f"  WARNING: Samples {i} and {j} are very similar!")
                print(f"    x_diff: {x_diff:.2f}, y_diff: {y_diff:.2f}")
                all_different = False
    
    if all_different:
        print("  ✓ All 5 samples are different")
    
    # Also check that batches from different calls are different
    rng1 = np.random.default_rng()
    rng2 = np.random.default_rng()
    
    x1, y1 = sample_stage1_batch(batch_size=2, rng=rng1)
    x2, y2 = sample_stage1_batch(batch_size=2, rng=rng2)
    
    batch_diff = torch.abs(x1 - x2).sum().item()
    if batch_diff > 10.0:
        print("  ✓ Consecutive batches are different")
        print(f"    Batch difference: {batch_diff:.2f}")
    else:
        print(f"  WARNING: Consecutive batches are too similar (diff={batch_diff:.2f})")
    
    # Check stage2 generates both wall and no-wall samples
    wall_count = 0
    no_wall_count = 0
    for _ in range(20):
        x, y = sample_stage2_batch(batch_size=1, prob_no_wall=0.5)
        has_wall = x[0, 0].sum() > 0  # Channel 0 is wall mask
        if has_wall:
            wall_count += 1
        else:
            no_wall_count += 1
    
    print(f"  Stage 2 mix (20 samples): {wall_count} with wall, {no_wall_count} without")
    if wall_count > 0 and no_wall_count > 0:
        print("  ✓ Stage 2 generates both wall and no-wall samples")
    else:
        print("  WARNING: Stage 2 not generating proper mix!")
    
    return all_different


def check_tensor_shapes_and_values():
    """
    CHECK 2: Verify tensor shapes and value ranges.
    """
    print("\n" + "=" * 60)
    print("CHECK 2: Tensor Shapes & Value Ranges")
    print("=" * 60)
    
    rng = np.random.default_rng(123)
    
    # Check no-wall sample
    x_nw, y_nw = build_sample_no_wall(rng=rng)
    print(f"  No-wall sample:")
    print(f"    Input shape: {x_nw.shape} (expected: (3, 224, 224))")
    print(f"    Target shape: {y_nw.shape} (expected: (1, 224, 224))")
    print(f"    Input dtype: {x_nw.dtype}")
    print(f"    Input range: [{x_nw.min():.2f}, {x_nw.max():.2f}] (expected: [0, 1])")
    print(f"    Target range: [{y_nw.min():.2f}, {y_nw.max():.2f}] (expected: [0, 1])")
    print(f"    Wall channel (ch0) sum: {x_nw[0].sum():.0f} (expected: 0 for no-wall)")
    print(f"    t0 channel (ch1) sum: {x_nw[1].sum():.0f}")
    print(f"    t1 channel (ch2) sum: {x_nw[2].sum():.0f}")
    
    assert x_nw.shape == (3, 224, 224), f"Wrong input shape: {x_nw.shape}"
    assert y_nw.shape == (1, 224, 224), f"Wrong target shape: {y_nw.shape}"
    assert x_nw.min() >= 0 and x_nw.max() <= 1, "Input values out of [0,1] range"
    assert y_nw.min() >= 0 and y_nw.max() <= 1, "Target values out of [0,1] range"
    assert x_nw[0].sum() == 0, "No-wall sample should have zero wall mask"
    print("  ✓ No-wall sample shapes and values OK")
    
    # Check one-wall sample with guaranteed hit
    x_w, y_w = build_sample_one_wall(require_hit=True, rng=rng)
    print(f"\n  One-wall sample (with reflection):")
    print(f"    Input shape: {x_w.shape}")
    print(f"    Target shape: {y_w.shape}")
    print(f"    Wall channel (ch0) sum: {x_w[0].sum():.0f} (should be > 0)")
    print(f"    t0 channel (ch1) sum: {x_w[1].sum():.0f}")
    print(f"    t1 channel (ch2) sum: {x_w[2].sum():.0f}")
    
    assert x_w[0].sum() > 0, "Wall sample should have non-zero wall mask"
    print("  ✓ One-wall sample shapes and values OK")
    
    # Check batch dimensions
    x_batch, y_batch = sample_stage1_batch(batch_size=4)
    print(f"\n  Batch shapes:")
    print(f"    Input batch: {x_batch.shape} (expected: (4, 3, 224, 224))")
    print(f"    Target batch: {y_batch.shape} (expected: (4, 1, 224, 224))")
    print(f"    Input dtype: {x_batch.dtype}")
    
    assert x_batch.shape == (4, 3, 224, 224), f"Wrong batch input shape"
    assert y_batch.shape == (4, 1, 224, 224), f"Wrong batch target shape"
    print("  ✓ Batch shapes OK")
    
    return True


def check_overfitting_single_sample():
    """
    CHECK 3: Verify model can overfit on a single sample.
    """
    print("\n" + "=" * 60)
    print("CHECK 3: Overfitting on Single Sample")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Using device: {device}")
    
    # Build model
    model = UNetModel(n_channels=3, resnet_size=18)  # Use smaller model for speed
    model.to(device)
    
    # Generate a single fixed sample
    rng = np.random.default_rng(42)
    x_np, y_np = build_sample_no_wall(rng=rng)
    x = torch.from_numpy(x_np).unsqueeze(0).to(device)  # (1, 3, H, W)
    y = torch.from_numpy(y_np).unsqueeze(0).to(device)  # (1, 1, H, W)
    
    print(f"  Single sample - input pixels: {(x > 0).sum().item()}, target pixels: {(y > 0).sum().item()}")
    
    # Setup training
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCEWithLogitsLoss()
    
    # Train for 100 steps on this single sample
    losses = []
    model.train()
    
    print("  Training on single sample for 100 steps...")
    for step in range(100):
        optimizer.zero_grad()
        y_pred = model(x).unsqueeze(1)  # (1, 1, H, W)
        loss = criterion(y_pred, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        
        if step % 20 == 0:
            print(f"    Step {step:3d}: loss = {loss.item():.4f}")
    
    initial_loss = losses[0]
    final_loss = losses[-1]
    
    print(f"\n  Initial loss: {initial_loss:.4f}")
    print(f"  Final loss: {final_loss:.4f}")
    print(f"  Loss reduction: {(1 - final_loss/initial_loss)*100:.1f}%")
    
    # Check if model learned (loss should decrease significantly)
    if final_loss < initial_loss * 0.3:
        print("  ✓ Model successfully overfits on single sample")
        success = True
    else:
        print("  WARNING: Model failed to overfit - check model/loss setup")
        success = False
    
    # Check final prediction
    model.eval()
    with torch.no_grad():
        y_pred = torch.sigmoid(model(x).unsqueeze(1))
        pred_sum = (y_pred > 0.5).sum().item()
        target_sum = (y > 0.5).sum().item()
        print(f"  Predicted pixels (>0.5): {pred_sum}")
        print(f"  Target pixels: {target_sum}")
    
    return success, losses


def check_gradient_flow():
    """
    CHECK 4: Verify gradients flow through all layers.
    """
    print("\n" + "=" * 60)
    print("CHECK 4: Gradient Flow")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = UNetModel(n_channels=3, resnet_size=18)
    model.to(device)
    
    # Generate sample
    x, y = sample_stage1_batch(batch_size=2)
    x = x.to(device)
    y = y.to(device)
    
    # Forward + backward
    model.train()
    y_pred = model(x).unsqueeze(1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(y_pred, y)
    loss.backward()
    
    # Check gradients
    zero_grad_layers = []
    nan_grad_layers = []
    grad_stats = []
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            grad_stats.append((name, grad_norm))
            
            if grad_norm == 0:
                zero_grad_layers.append(name)
            if torch.isnan(param.grad).any():
                nan_grad_layers.append(name)
    
    # Print summary
    print(f"  Total layers with gradients: {len(grad_stats)}")
    
    if zero_grad_layers:
        print(f"  WARNING: {len(zero_grad_layers)} layers have zero gradients:")
        for name in zero_grad_layers[:5]:
            print(f"    - {name}")
    else:
        print("  ✓ No layers with zero gradients")
    
    if nan_grad_layers:
        print(f"  ERROR: {len(nan_grad_layers)} layers have NaN gradients!")
        for name in nan_grad_layers[:5]:
            print(f"    - {name}")
    else:
        print("  ✓ No NaN gradients")
    
    # Show gradient magnitude distribution
    grad_norms = [g[1] for g in grad_stats]
    print(f"  Gradient norm stats:")
    print(f"    Min: {min(grad_norms):.6f}")
    print(f"    Max: {max(grad_norms):.6f}")
    print(f"    Mean: {np.mean(grad_norms):.6f}")
    
    return len(zero_grad_layers) == 0 and len(nan_grad_layers) == 0


def visualize_training_samples():
    """
    CHECK 5: Visualize training samples and save as PNG.
    """
    print("\n" + "=" * 60)
    print("CHECK 5: Visualize Training Samples")
    print("=" * 60)
    
    save_dir = Path("validation_samples")
    save_dir.mkdir(exist_ok=True)
    
    rng = np.random.default_rng(456)
    
    # Generate 5 samples (mix of no-wall and wall)
    fig, axes = plt.subplots(5, 5, figsize=(15, 15))
    
    for i in range(5):
        if i < 2:
            # No-wall samples
            x, y = build_sample_no_wall(rng=rng)
            title_prefix = "No-wall"
        else:
            # Wall samples with guaranteed hit
            x, y = build_sample_one_wall(require_hit=True, rng=rng)
            title_prefix = "Wall+Refl"
        
        # Plot: walls, t0, t1, target, overlay
        axes[i, 0].imshow(x[0], cmap='Reds', vmin=0, vmax=1)
        axes[i, 0].set_title(f"{title_prefix} - Wall" if i >= 2 else "Wall (empty)")
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(x[1], cmap='Greens', vmin=0, vmax=1)
        axes[i, 1].set_title("t₀ chunk")
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(x[2], cmap='Blues', vmin=0, vmax=1)
        axes[i, 2].set_title("t₁ chunk")
        axes[i, 2].axis('off')
        
        axes[i, 3].imshow(y[0], cmap='gray', vmin=0, vmax=1)
        axes[i, 3].set_title("Target (full path)")
        axes[i, 3].axis('off')
        
        # Overlay: RGB = (wall, t0+t1, target)
        overlay = np.zeros((224, 224, 3))
        overlay[:, :, 0] = x[0]  # Red = wall
        overlay[:, :, 1] = np.clip(x[1] + x[2], 0, 1)  # Green = chunks
        overlay[:, :, 2] = y[0] * 0.5  # Blue = target (faint)
        axes[i, 4].imshow(overlay)
        axes[i, 4].set_title("Overlay (R:wall, G:chunks, B:path)")
        axes[i, 4].axis('off')
    
    plt.tight_layout()
    save_path = save_dir / "training_samples.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved visualization to: {save_path}")
    print(f"    Row 0-1: No-wall samples")
    print(f"    Row 2-4: Wall samples with reflections")
    
    return save_path


def print_tensorboard_instructions():
    """
    CHECK 6: Print TensorBoard setup instructions.
    """
    print("\n" + "=" * 60)
    print("CHECK 6: TensorBoard Setup")
    print("=" * 60)
    
    print("""
  To monitor training with TensorBoard:
  
  1. Start TensorBoard in a new terminal:
     
     conda activate dev
     tensorboard --logdir runs/ --port 6006 --bind_all
  
  2. Access TensorBoard:
     - Local: http://localhost:6006
     - Remote: http://<server-ip>:6006
  
  3. You will see:
     - stage1/train_loss: Loss during Stage 1 (no-wall only)
     - stage2/train_loss: Loss during Stage 2 (mixed)
     - stage1/sample_X: Visualization images [walls|t0|t1|gt|pred]
     - stage2/sample_X: Visualization images
  
  4. To start training in background and monitor:
     
     nohup python train_geoex_unet.py --run_dir runs/exp1 > train.log 2>&1 &
     tail -f train.log
  
  ✓ TensorBoard instructions provided
""")
    return True


def main():
    """Run all validation checks."""
    print("\n" + "#" * 60)
    print("# TRAINING PIPELINE VALIDATION")
    print("#" * 60)
    
    results = {}
    
    # Check 1: Sample diversity
    results['diversity'] = check_sample_diversity()
    
    # Check 2: Tensor shapes and values
    results['shapes'] = check_tensor_shapes_and_values()
    
    # Check 3: Overfitting test
    success, losses = check_overfitting_single_sample()
    results['overfit'] = success
    
    # Check 4: Gradient flow
    results['gradients'] = check_gradient_flow()
    
    # Check 5: Visualize samples
    results['visualization'] = visualize_training_samples()
    
    # Check 6: TensorBoard instructions
    results['tensorboard'] = print_tensorboard_instructions()
    
    # Summary
    print("\n" + "#" * 60)
    print("# VALIDATION SUMMARY")
    print("#" * 60)
    
    all_passed = True
    for check_name, result in results.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        if not result:
            all_passed = False
        print(f"  {check_name}: {status}")
    
    if all_passed:
        print("\n  ====================================")
        print("  ALL CHECKS PASSED - Ready to train!")
        print("  ====================================")
        print("\n  To start full training:")
        print("    python train_geoex_unet.py --run_dir runs/exp1")
    else:
        print("\n  WARNING: Some checks failed. Review above before training.")
    
    return all_passed


if __name__ == "__main__":
    main()






