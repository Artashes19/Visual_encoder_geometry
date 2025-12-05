"""
Two-stage U-Net trainer for ray tracing experiment.

Stage 1: Train on no-wall scenes only (100k samples)
Stage 2: Train on 50/50 mix of no-wall and one-wall scenes (100k samples)
"""

import os
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from typing import Optional
from tqdm import tqdm

from .config import TrainingConfig
from .data_generator import sample_stage1_batch, sample_stage2_batch
from .visualization import visualize_and_log_batch, log_scalar_metrics, save_prediction_images


class Trainer:
    """
    Two-stage online trainer for U-Net on ray tracing task.
    
    Trains with fresh random samples at each iteration (no pre-saved dataset).
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the trainer.
        
        Args:
            model: U-Net model to train
            config: Training configuration
            device: Device to use (cuda or cpu). If None, uses config.device
        """
        self.config = config
        
        # Setup device
        if device is None:
            self.device = torch.device(
                config.device if torch.cuda.is_available() or config.device == "cpu" 
                else "cpu"
            )
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Model
        self.model = model.to(self.device)
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
        )
        
        # Loss function (BCEWithLogitsLoss since model outputs logits)
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Training state
        self.global_step = 0
        self.current_stage = 0  # 0 = not started, 1 = stage1, 2 = stage2
        
        # Setup directories
        os.makedirs(config.run_dir, exist_ok=True)
        os.makedirs(os.path.join(config.run_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(config.run_dir, "predictions"), exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(log_dir=os.path.join(config.run_dir, "tb"))
        
        # Random number generator for reproducibility
        self.rng = np.random.default_rng()
        
        # Resume from checkpoint if specified
        if config.resume_from is not None:
            self.load_checkpoint(config.resume_from)
    
    def train_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> float:
        """
        Execute a single training step.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            y: Target tensor of shape (B, 1, H, W)
            
        Returns:
            Loss value for this step
        """
        self.model.train()
        
        x = x.to(self.device)
        y = y.to(self.device)
        
        self.optimizer.zero_grad()
        
        # Forward pass
        # Model outputs (B, H, W), need to unsqueeze to (B, 1, H, W)
        y_pred_logits = self.model(x).unsqueeze(1)
        
        # Compute loss
        loss = self.criterion(y_pred_logits, y)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def train_stage1(self) -> None:
        """
        Execute Stage 1 training: no-wall scenes only.
        
        Trains for config.num_stage1_samples samples.
        """
        self.current_stage = 1
        num_steps = self.config.stage1_steps
        
        print(f"\n{'='*60}")
        print(f"Stage 1: Training on no-wall scenes")
        print(f"Samples: {self.config.num_stage1_samples:,}")
        print(f"Steps: {num_steps:,}")
        print(f"{'='*60}\n")
        
        pbar = tqdm(range(num_steps), desc="Stage 1")
        
        for step in pbar:
            # Generate fresh batch
            x, y = sample_stage1_batch(
                batch_size=self.config.batch_size,
                width=self.config.width,
                height=self.config.height,
                chunk_length=self.config.chunk_length,
                gap=self.config.gap,
                ray_thickness=self.config.ray_thickness,
                min_path_length=self.config.min_path_length,
                rng=self.rng,
            )
            
            # Train step
            loss = self.train_step(x, y)
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({"loss": f"{loss:.4f}"})
            
            # Logging
            if self.global_step % self.config.log_every == 0:
                log_scalar_metrics(
                    self.writer,
                    tag_prefix="stage1",
                    step=self.global_step,
                    loss=loss,
                )
            
            # Visualization to TensorBoard
            if self.global_step % self.config.vis_every == 0:
                self._visualize_predictions(x, y, tag_prefix="stage1")
            
            # Save predictions to disk
            if self.global_step % self.config.save_predictions_every == 0:
                self._save_predictions_to_disk(x, y, tag_prefix="stage1")
            
            # Checkpoint
            if self.global_step % self.config.ckpt_every == 0:
                self.save_checkpoint()
        
        print(f"\nStage 1 complete. Total steps so far: {self.global_step}")
    
    def train_stage2(self) -> None:
        """
        Execute Stage 2 training: 50/50 mix of no-wall and one-wall scenes.
        
        Trains for config.num_stage2_samples samples.
        """
        self.current_stage = 2
        num_steps = self.config.stage2_steps
        
        print(f"\n{'='*60}")
        print(f"Stage 2: Training on 50/50 no-wall / one-wall mix")
        print(f"Samples: {self.config.num_stage2_samples:,}")
        print(f"Steps: {num_steps:,}")
        print(f"{'='*60}\n")
        
        pbar = tqdm(range(num_steps), desc="Stage 2")
        
        for step in pbar:
            # Generate fresh batch (50/50 mix)
            x, y = sample_stage2_batch(
                batch_size=self.config.batch_size,
                width=self.config.width,
                height=self.config.height,
                chunk_length=self.config.chunk_length,
                gap=self.config.gap,
                ray_thickness=self.config.ray_thickness,
                wall_thickness=self.config.wall_thickness,
                min_path_length=self.config.min_path_length,
                min_wall_length=self.config.min_wall_length,
                max_wall_length=self.config.max_wall_length,
                wall_margin=self.config.wall_margin,
                origin_margin=self.config.origin_margin,
                prob_no_wall=self.config.prob_no_wall_stage2,
                prob_require_hit=self.config.prob_require_hit,
                rng=self.rng,
            )
            
            # Train step
            loss = self.train_step(x, y)
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({"loss": f"{loss:.4f}"})
            
            # Logging
            if self.global_step % self.config.log_every == 0:
                log_scalar_metrics(
                    self.writer,
                    tag_prefix="stage2",
                    step=self.global_step,
                    loss=loss,
                )
            
            # Visualization to TensorBoard
            if self.global_step % self.config.vis_every == 0:
                self._visualize_predictions(x, y, tag_prefix="stage2")
            
            # Save predictions to disk
            if self.global_step % self.config.save_predictions_every == 0:
                self._save_predictions_to_disk(x, y, tag_prefix="stage2")
            
            # Checkpoint
            if self.global_step % self.config.ckpt_every == 0:
                self.save_checkpoint()
        
        print(f"\nStage 2 complete. Total steps: {self.global_step}")
    
    def _visualize_predictions(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        tag_prefix: str,
    ) -> None:
        """
        Generate predictions and log visualizations.
        
        Args:
            x: Input batch
            y: Target batch
            tag_prefix: Tag prefix for TensorBoard
        """
        self.model.eval()
        
        with torch.no_grad():
            x_device = x.to(self.device)
            y_pred_logits = self.model(x_device).unsqueeze(1)
            y_pred = torch.sigmoid(y_pred_logits)
        
        visualize_and_log_batch(
            x=x,
            y_true=y,
            y_pred=y_pred.cpu(),
            writer=self.writer,
            tag_prefix=tag_prefix,
            step=self.global_step,
            max_images=self.config.max_vis_images,
        )
        
        self.model.train()
    
    def _save_predictions_to_disk(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        tag_prefix: str,
    ) -> None:
        """
        Generate predictions and save visualizations to disk as PNG.
        
        Args:
            x: Input batch
            y: Target batch
            tag_prefix: Tag prefix for filename
        """
        self.model.eval()
        
        with torch.no_grad():
            x_device = x.to(self.device)
            y_pred_logits = self.model(x_device).unsqueeze(1)
            y_pred = torch.sigmoid(y_pred_logits)
        
        save_dir = os.path.join(self.config.run_dir, "predictions")
        save_prediction_images(
            x=x,
            y_true=y,
            y_pred=y_pred.cpu(),
            save_dir=save_dir,
            step=self.global_step,
            max_images=self.config.max_vis_images,
        )
        
        print(f"  Saved predictions to {save_dir}/step_{self.global_step}_*.png")
        
        self.model.train()
    
    def save_checkpoint(self, filename: Optional[str] = None, is_final: bool = False) -> str:
        """
        Save model checkpoint and clean up old ones.
        
        Args:
            filename: Optional custom filename. If None, uses step number.
            is_final: If True, this is the final checkpoint (don't delete it)
            
        Returns:
            Path to saved checkpoint
        """
        if filename is None:
            filename = f"ckpt_step_{self.global_step}.pt"
        
        ckpt_path = os.path.join(
            self.config.run_dir, "checkpoints", filename
        )
        
        torch.save(
            {
                "step": self.global_step,
                "stage": self.current_stage,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
            },
            ckpt_path,
        )
        
        print(f"Saved checkpoint: {ckpt_path}")
        
        # Clean up old checkpoints (keep only last N)
        if not is_final:
            self._cleanup_old_checkpoints()
        
        return ckpt_path
    
    def _cleanup_old_checkpoints(self) -> None:
        """
        Delete old checkpoints, keeping only the last N.
        
        Preserves 'final_model.pt' and keeps max_checkpoints_to_keep regular checkpoints.
        """
        import glob
        
        ckpt_dir = os.path.join(self.config.run_dir, "checkpoints")
        
        # Find all step checkpoints (not final_model.pt)
        pattern = os.path.join(ckpt_dir, "ckpt_step_*.pt")
        checkpoints = glob.glob(pattern)
        
        if len(checkpoints) <= self.config.max_checkpoints_to_keep:
            return
        
        # Sort by step number (extract from filename)
        def get_step(path):
            basename = os.path.basename(path)
            # ckpt_step_12345.pt -> 12345
            try:
                return int(basename.replace("ckpt_step_", "").replace(".pt", ""))
            except ValueError:
                return 0
        
        checkpoints.sort(key=get_step)
        
        # Delete oldest checkpoints
        num_to_delete = len(checkpoints) - self.config.max_checkpoints_to_keep
        for ckpt_path in checkpoints[:num_to_delete]:
            os.remove(ckpt_path)
            print(f"  Deleted old checkpoint: {ckpt_path}")
    
    def load_checkpoint(self, ckpt_path: str, reset_steps: bool = True) -> None:
        """
        Load model checkpoint.
        
        Args:
            ckpt_path: Path to checkpoint file
            reset_steps: If True, reset step count to 0 (for continued training with new data)
        """
        print(f"Loading checkpoint: {ckpt_path}")
        
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if reset_steps:
            # Reset for continued training with new config
            self.global_step = 0
            self.current_stage = 0
            print(f"Loaded model weights, reset step count to 0")
        else:
            # Resume from exact point
            self.global_step = checkpoint["step"]
            self.current_stage = checkpoint.get("stage", 0)
            print(f"Resumed from step {self.global_step}, stage {self.current_stage}")
    
    def run(self) -> None:
        """
        Execute the full two-stage training pipeline.
        
        1. Stage 1: Train on no-wall scenes
        2. Stage 2: Train on 50/50 mix
        3. Save final checkpoint
        """
        print(f"\n{'#'*60}")
        print(f"# Two-Stage U-Net Training")
        print(f"# Run directory: {self.config.run_dir}")
        print(f"# Device: {self.device}")
        print(f"# Batch size: {self.config.batch_size}")
        print(f"# Learning rate: {self.config.learning_rate}")
        print(f"{'#'*60}\n")
        
        # Stage 1
        if self.current_stage < 1:
            self.train_stage1()
        elif self.current_stage == 1:
            # Resuming mid-stage1 not fully supported, restart stage1
            print("Resuming from stage 1...")
            self.train_stage1()
        
        # Stage 2
        if self.current_stage < 2:
            self.train_stage2()
        
        # Final checkpoint
        self.save_checkpoint("final_model.pt", is_final=True)
        
        # Close TensorBoard writer
        self.writer.close()
        
        print(f"\n{'#'*60}")
        print(f"# Training complete!")
        print(f"# Final model saved to: {self.config.run_dir}/checkpoints/final_model.pt")
        print(f"{'#'*60}\n")

