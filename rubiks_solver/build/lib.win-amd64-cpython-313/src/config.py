"""
Hyperparameter configuration for DQN training.
Optimized for laptop GPU (4-8GB VRAM).
"""

from dataclasses import dataclass, field
from typing import List, Dict
import torch


@dataclass
class Config:
    """Training configuration with all hyperparameters."""
    
    # Device
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    
    # Network architecture
    n_actions: int = 18  # 12 face + 6 slice moves
    n_stickers: int = 54
    n_colors: int = 6
    n_faces: int = 6
    
    # Learning
    learning_rate: float = 1e-4
    gamma: float = 0.99  # Discount factor
    
    # Exploration (epsilon-greedy)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.9995
    
    # Training
    batch_size: int = 64  # Reduced for laptop GPU
    replay_buffer_size: int = 100_000
    min_buffer_size: int = 1000  # Start training after this many experiences
    target_update_freq: int = 500  # Episodes between target network updates
    total_episodes: int = 1_000_000
    max_steps_per_episode: int = 50  # Maximum moves per solve attempt
    
    # Rewards
    reward_solved: float = 100.0
    reward_per_move: float = -1.0
    
    # Curriculum learning phases
    curriculum: List[Dict] = field(default_factory=lambda: [
        {"episodes": 50_000,  "min_depth": 1, "max_depth": 2},
        {"episodes": 150_000, "min_depth": 3, "max_depth": 5},
        {"episodes": 350_000, "min_depth": 6, "max_depth": 10},
        {"episodes": 650_000, "min_depth": 11, "max_depth": 15},
        {"episodes": 1_000_000, "min_depth": 16, "max_depth": 20},
    ])
    
    # Checkpointing and logging
    save_every: int = 10_000  # Save checkpoint every N episodes
    log_every: int = 100  # Log stats every N episodes
    eval_every: int = 1000  # Evaluate on test scrambles every N episodes
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    
    # Mixed precision (for GPU memory efficiency)
    use_mixed_precision: bool = True
    
    # Gradient clipping
    max_grad_norm: float = 10.0
    
    def get_scramble_depth(self, episode: int) -> tuple:
        """
        Get scramble depth range based on curriculum phase.
        
        Returns:
            (min_depth, max_depth) tuple
        """
        for phase in self.curriculum:
            if episode < phase["episodes"]:
                return phase["min_depth"], phase["max_depth"]
        # After all phases, use final difficulty
        return self.curriculum[-1]["min_depth"], self.curriculum[-1]["max_depth"]
    
    def get_current_phase(self, episode: int) -> int:
        """Get current curriculum phase (0-indexed)."""
        for i, phase in enumerate(self.curriculum):
            if episode < phase["episodes"]:
                return i
        return len(self.curriculum) - 1


# Quick configs for different scenarios
def get_quick_test_config() -> Config:
    """Config for quick testing (5 minutes)."""
    config = Config()
    config.total_episodes = 5_000
    config.curriculum = [
        {"episodes": 1_000, "min_depth": 1, "max_depth": 2},
        {"episodes": 3_000, "min_depth": 2, "max_depth": 4},
        {"episodes": 5_000, "min_depth": 4, "max_depth": 6},
    ]
    config.save_every = 1_000
    config.log_every = 50
    config.eval_every = 500
    return config


def get_medium_config() -> Config:
    """Config for medium training run (2-4 hours)."""
    config = Config()
    config.total_episodes = 100_000
    config.curriculum = [
        {"episodes": 10_000, "min_depth": 1, "max_depth": 3},
        {"episodes": 30_000, "min_depth": 3, "max_depth": 6},
        {"episodes": 60_000, "min_depth": 6, "max_depth": 10},
        {"episodes": 100_000, "min_depth": 10, "max_depth": 15},
    ]
    return config


def get_full_config() -> Config:
    """Config for full training run (12-48 hours)."""
    return Config()  # Default is already the full config
