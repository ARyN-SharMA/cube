#!/bin/bash
# Installation script for Rubik's Cube DQN Solver

set -e  # Exit on error

echo "=== Rubik's Cube DQN Solver Installation ==="
echo ""

# Step 1: Install pybind11 first (required for C++ compilation)
echo "[1/3] Installing pybind11..."
pip install pybind11>=2.11.0

# Step 2: Install other dependencies
echo "[2/3] Installing Python dependencies..."
pip install torch>=2.0.0 numpy>=1.24.0 tqdm>=4.65.0 tensorboard>=2.13.0 matplotlib>=3.7.0

# Step 3: Build and install the C++ extension
echo "[3/3] Building C++ cube_core module..."
pip install -e .

echo ""
echo "=== Installation Complete ==="
echo ""
echo "Test the installation with:"
echo "  python -c \"import cube_core; print('cube_core loaded successfully!')\""
echo ""
echo "Start training with:"
echo "  python train.py --quick    # Quick test (~5 min)"
echo "  python train.py --medium   # Real training (~2-4 hours)"
