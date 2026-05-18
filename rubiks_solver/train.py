#!/usr/bin/env python3
"""
Training entry point for Rubik's Cube DQN Solver.

Usage:
    python train.py                     # Full training with default config
    python train.py --quick             # Quick test (5k episodes)
    python train.py --medium            # Medium run (100k episodes)
    python train.py --resume checkpoint.pt  # Resume from checkpoint
    
Examples:
    # Quick test to verify setup
    python train.py --quick
    
    # Full training run (12-48 hours)
    python train.py
    
    # Resume interrupted training
    python train.py --resume checkpoints/checkpoint_ep50000.pt
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config, get_quick_test_config, get_medium_config, get_full_config
from src.trainer import DQNTrainer


def main():
    parser = argparse.ArgumentParser(
        description="Train DQN agent to solve Rubik's Cube",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Config selection
    config_group = parser.add_mutually_exclusive_group()
    config_group.add_argument(
        "--quick", action="store_true",
        help="Quick test run (5k episodes, ~5 minutes)"
    )
    config_group.add_argument(
        "--medium", action="store_true",
        help="Medium training run (100k episodes, ~2-4 hours)"
    )
    config_group.add_argument(
        "--full", action="store_true",
        help="Full training run (1M episodes, ~12-48 hours)"
    )
    
    # Resume
    parser.add_argument(
        "--resume", type=str, metavar="PATH",
        help="Resume training from checkpoint"
    )
    
    # Overrides
    parser.add_argument(
        "--episodes", type=int,
        help="Override total episodes"
    )
    parser.add_argument(
        "--batch-size", type=int,
        help="Override batch size"
    )
    parser.add_argument(
        "--lr", type=float,
        help="Override learning rate"
    )
    parser.add_argument(
        "--device", type=str, choices=["cuda", "cpu"],
        help="Force device (default: auto)"
    )
    parser.add_argument(
        "--no-mixed-precision", action="store_true",
        help="Disable mixed precision training"
    )
    
    args = parser.parse_args()
    
    # Select config
    if args.quick:
        config = get_quick_test_config()
        print("Using QUICK test configuration")
    elif args.medium:
        config = get_medium_config()
        print("Using MEDIUM configuration")
    else:
        config = get_full_config()
        print("Using FULL configuration")
    
    # Apply overrides
    if args.episodes:
        config.total_episodes = args.episodes
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    if args.device:
        config.device = args.device
    if args.no_mixed_precision:
        config.use_mixed_precision = False
    
    # Print config summary
    print(f"\nConfiguration:")
    print(f"  Episodes: {config.total_episodes:,}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Device: {config.device}")
    print(f"  Mixed precision: {config.use_mixed_precision}")
    print(f"  Curriculum phases: {len(config.curriculum)}")
    print()
    
    # Check for cube_core
    try:
        import cube_core
        print(f"cube_core loaded: {cube_core.N_MOVES} moves available")
    except ImportError:
        print("ERROR: cube_core not found!")
        print("Please build the C++ module first:")
        print("  pip install -e .")
        sys.exit(1)
    
    # Create trainer and start
    trainer = DQNTrainer(config)
    trainer.train(resume_from=args.resume)


if __name__ == "__main__":
    main()
