#!/usr/bin/env python
"""
Training script for the U-Net ray tracing experiment.

Two-stage online training:
1. Stage 1: Train on no-wall scenes only (100k samples)
2. Stage 2: Train on 50/50 mix of no-wall and one-wall scenes (100k samples)

Usage:
    python train_geoex_unet.py --run_dir runs/exp1
    python train_geoex_unet.py --run_dir runs/exp2 --batch_size 32 --lr 5e-4
    python train_geoex_unet.py --resume runs/exp1/checkpoints/ckpt_step_5000.pt
"""

import argparse
import os
import sys

import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from networks.unet.unet import UNetModel
from training.config import TrainingConfig
from training.trainer import Trainer


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train U-Net on ray tracing task (two-stage online training)"
    )
    
    # Run settings
    parser.add_argument(
        "--run_dir",
        type=str,
        default="runs/geoex_unet",
        help="Directory for logs, checkpoints, and outputs",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use for training",
    )
    
    # Model settings
    parser.add_argument(
        "--resnet_size",
        type=int,
        default=34,
        choices=[18, 34, 50],
        help="ResNet encoder size for U-Net",
    )
    
    # Training hyperparameters
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for training",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    
    # Sample counts
    parser.add_argument(
        "--stage1_samples",
        type=int,
        default=5_000,
        help="Number of samples for Stage 1 (no-wall)",
    )
    parser.add_argument(
        "--stage2_samples",
        type=int,
        default=1_000_000,
        help="Number of samples for Stage 2 (mixed)",
    )
    parser.add_argument(
        "--prob_require_hit",
        type=float,
        default=1.0,
        help="Probability that wall scenes have guaranteed reflection (0-1)",
    )
    parser.add_argument(
        "--prob_no_wall",
        type=float,
        default=0.1,
        help="Probability of no-wall scene in Stage 2 (0-1)",
    )
    
    # Geometry settings
    parser.add_argument(
        "--chunk_length",
        type=float,
        default=15.0,
        help="Chunk length in pixels",
    )
    parser.add_argument(
        "--gap",
        type=float,
        default=10.0,
        help="Gap between chunks in pixels",
    )
    parser.add_argument(
        "--ray_thickness",
        type=int,
        default=2,
        help="Ray line thickness in pixels",
    )
    parser.add_argument(
        "--wall_thickness",
        type=int,
        default=2,
        help="Wall line thickness in pixels",
    )
    
    # Logging settings
    parser.add_argument(
        "--log_every",
        type=int,
        default=100,
        help="Log loss every N steps",
    )
    parser.add_argument(
        "--vis_every",
        type=int,
        default=1000,
        help="Visualize predictions every N steps",
    )
    parser.add_argument(
        "--ckpt_every",
        type=int,
        default=50_000,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--save_predictions_every",
        type=int,
        default=100_000,
        help="Save prediction images to disk every N steps",
    )
    parser.add_argument(
        "--max_checkpoints",
        type=int,
        default=3,
        help="Maximum number of checkpoints to keep (older ones are deleted)",
    )
    
    # Resume training
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    
    return parser.parse_args()


def build_model(config: TrainingConfig) -> torch.nn.Module:
    """
    Build the U-Net model.
    
    Args:
        config: Training configuration
        
    Returns:
        U-Net model instance
    """
    model = UNetModel(
        n_channels=config.in_channels,
        resnet_size=config.resnet_size,
    )
    return model


def main():
    """Main entry point for training."""
    args = parse_args()
    
    # Build configuration from arguments
    config = TrainingConfig(
        run_dir=args.run_dir,
        device=args.device,
        resnet_size=args.resnet_size,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_stage1_samples=args.stage1_samples,
        num_stage2_samples=args.stage2_samples,
        prob_no_wall_stage2=args.prob_no_wall,
        prob_require_hit=args.prob_require_hit,
        chunk_length=args.chunk_length,
        gap=args.gap,
        ray_thickness=args.ray_thickness,
        wall_thickness=args.wall_thickness,
        log_every=args.log_every,
        vis_every=args.vis_every,
        save_predictions_every=args.save_predictions_every,
        ckpt_every=args.ckpt_every,
        max_checkpoints_to_keep=args.max_checkpoints,
        resume_from=args.resume,
    )
    
    # Print configuration
    print("\n" + "=" * 60)
    print("Training Configuration")
    print("=" * 60)
    print(f"Run directory: {config.run_dir}")
    print(f"Device: {config.device}")
    print(f"ResNet size: {config.resnet_size}")
    print(f"Batch size: {config.batch_size}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Stage 1 samples: {config.num_stage1_samples:,}")
    print(f"Stage 2 samples: {config.num_stage2_samples:,}")
    print(f"Stage 2 prob_no_wall: {config.prob_no_wall_stage2:.0%}")
    print(f"Stage 2 prob_require_hit: {config.prob_require_hit:.0%}")
    print(f"Stage 1 steps: {config.stage1_steps:,}")
    print(f"Stage 2 steps: {config.stage2_steps:,}")
    print(f"Total steps: {config.total_steps:,}")
    print(f"Checkpoint every: {config.ckpt_every:,} steps")
    print(f"Save predictions every: {config.save_predictions_every:,} steps")
    print(f"Max checkpoints to keep: {config.max_checkpoints_to_keep}")
    print(f"Chunk length: {config.chunk_length} px")
    print(f"Gap: {config.gap} px")
    print(f"Ray thickness: {config.ray_thickness} px")
    print(f"Wall thickness: {config.wall_thickness} px")
    if config.resume_from:
        print(f"Resuming from: {config.resume_from}")
    print("=" * 60 + "\n")
    
    # Build model
    print("Building U-Net model...")
    model = build_model(config)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {num_params:,}")
    print(f"Trainable parameters: {num_trainable:,}")
    
    # Create trainer
    trainer = Trainer(model=model, config=config)
    
    # Run training
    trainer.run()


if __name__ == "__main__":
    main()

