"""
Training configuration for the U-Net ray tracing experiment.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    """Configuration for two-stage U-Net training."""
    
    # Run settings
    run_dir: str = "runs/geoex_unet"
    device: str = "cuda"  # "cuda" or "cpu"
    
    # Model settings
    resnet_size: int = 34  # ResNet encoder size (18, 34, 50)
    in_channels: int = 3   # walls, t0, t1
    
    # Training hyperparameters
    batch_size: int = 16
    learning_rate: float = 1e-3
    
    # Stage 1: no-wall scenes only
    num_stage1_samples: int = 100_000
    
    # Stage 2: 50/50 mix of no-wall and one-wall scenes
    num_stage2_samples: int = 100_000
    prob_no_wall_stage2: float = 0.5  # probability of no-wall in stage 2
    
    # For wall scenes in stage 2: probability that ray is guaranteed to hit wall
    prob_require_hit: float = 0.5
    
    # Image and geometry settings
    width: int = 224
    height: int = 224
    chunk_length: float = 15.0  # pixels
    gap: float = 10.0  # pixels between chunks
    ray_thickness: int = 2
    wall_thickness: int = 2
    
    # Minimum path length to ensure both chunks fit
    min_path_length: float = 45.0  # 2 * chunk_length + gap + buffer
    
    # Wall sampling parameters
    min_wall_length: float = 50.0
    max_wall_length: float = 120.0
    wall_margin: float = 20.0
    origin_margin: float = 15.0
    
    # Logging and checkpointing
    log_every: int = 100  # log loss every N steps
    vis_every: int = 1000  # visualize predictions to TensorBoard every N steps
    save_predictions_every: int = 100_000  # save prediction images to disk every N steps
    ckpt_every: int = 50_000  # save checkpoint every N steps
    max_checkpoints_to_keep: int = 3  # keep only last N checkpoints to save disk space
    max_vis_images: int = 4  # max images to log per visualization
    
    # Resume from checkpoint
    resume_from: Optional[str] = None
    
    def __post_init__(self):
        """Compute derived values."""
        # Ensure min_path_length is sufficient for chunks
        required_length = 2 * self.chunk_length + self.gap
        if self.min_path_length < required_length:
            self.min_path_length = required_length + 5.0
    
    @property
    def stage1_steps(self) -> int:
        """Number of training steps for stage 1."""
        return (self.num_stage1_samples + self.batch_size - 1) // self.batch_size
    
    @property
    def stage2_steps(self) -> int:
        """Number of training steps for stage 2."""
        return (self.num_stage2_samples + self.batch_size - 1) // self.batch_size
    
    @property
    def total_steps(self) -> int:
        """Total number of training steps."""
        return self.stage1_steps + self.stage2_steps

