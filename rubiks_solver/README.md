# Rubik's Cube DQN Solver

A Deep Q-Network (DQN) reinforcement learning agent that learns to solve a Rubik's cube.

## Features

- **Fast C++ cube simulation** via pybind11 bindings
- **18 moves**: 12 face moves + 6 slice moves (M, E, S)
- **Dueling DQN** architecture with Double DQN training
- **6x3x3x6 one-hot state encoding** (spatial + categorical)
- **Curriculum learning** - gradual difficulty increase
- **Mixed precision training** for GPU efficiency
- **Beam search solver** for better solutions

## Installation

### Prerequisites

- Python 3.8+
- C++ compiler (g++ or clang)
- CMake 3.14+
- CUDA (optional, for GPU training)

### Setup

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Build C++ cube module
pip install -e .

# 3. Verify installation
python -c "import cube_core; c = cube_core.Cube(); print(c)"
```

## Usage

### Training

```bash
# Quick test (5 minutes)
python train.py --quick

# Medium run (2-4 hours)  
python train.py --medium

# Full training (12-48 hours)
python train.py

# Resume from checkpoint
python train.py --resume checkpoints/checkpoint_ep50000.pt
```

### Solving

```bash
# Solve a random scramble
python solve.py checkpoints/best_model.pt

# Solve harder scramble with beam search
python solve.py checkpoints/best_model.pt --scramble 20 --beam 10

# Interactive mode
python solve.py checkpoints/best_model.pt --interactive

# Benchmark solve rate
python solve.py checkpoints/best_model.pt --scramble 15 --count 100
```

### Monitor Training

```bash
# Start TensorBoard
tensorboard --logdir logs/
```

## Project Structure

```
rubiks_solver/
├── cpp/
│   ├── cube.hpp          # Cube class header
│   ├── cube.cpp          # Cube implementation (18 moves)
│   └── bindings.cpp      # pybind11 Python bindings
├── src/
│   ├── config.py         # Hyperparameters
│   ├── environment.py    # Gym-like env + state encoding
│   ├── model.py          # Dueling DQN architecture
│   ├── replay_buffer.py  # Experience replay
│   ├── trainer.py        # Training loop
│   └── solver.py         # Inference / solving
├── train.py              # Training entry point
├── solve.py              # Solver entry point
├── setup.py              # Package build config
└── requirements.txt      # Python dependencies
```

## Algorithm Details

### State Encoding

The cube state is encoded as a (6, 3, 3, 6) tensor:
- **6 faces**: Up, Down, Front, Back, Left, Right
- **3x3 stickers** per face
- **6-dimensional one-hot** color encoding

This preserves spatial structure while avoiding ordinal bias in color representation.

### Network Architecture

```
Input: (batch, 6, 3, 3, 6)
    ↓
Reshape to (batch, 36, 3, 3)  [face × color as channels]
    ↓
Conv2d(36→64, k=2) + ReLU + BatchNorm
Conv2d(64→128, k=2) + ReLU + BatchNorm
    ↓
Flatten → Linear(3200→512→256)
    ↓
    ├→ Value Head: Linear(256→1)
    └→ Advantage Head: Linear(256→18)
    ↓
Q(s,a) = V(s) + A(s,a) - mean(A)
```

### Training

- **Double DQN**: Policy net selects actions, target net evaluates
- **Curriculum Learning**: Scramble depth increases over training
- **Reward**: +100 for solving, -1 per move
- **Exploration**: ε-greedy with decay (1.0 → 0.01)

### Expected Performance

| Scramble Depth | Solve Rate (after full training) |
|----------------|----------------------------------|
| 1-5 moves      | ~95%+ |
| 6-10 moves     | ~80-90% |
| 11-15 moves    | ~60-80% |
| 16-20 moves    | ~40-60% |

Note: Results depend on training time and hyperparameters.

## License

MIT
