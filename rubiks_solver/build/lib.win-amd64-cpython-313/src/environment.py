"""
Gym-like environment wrapper for the Rubik's Cube.
Uses the C++ cube_core module for fast simulation, with Python fallback.
"""

import random
from typing import Tuple, List, Optional

import torch
import numpy as np

# Try to import the C++ module, fallback to pure Python
USING_CPP = False
try:
    import cube_core
    USING_CPP = True
    print("Using C++ cube_core module (fast)")
except ImportError:
    from .cube_python import Cube as PythonCube
    print("Using pure Python cube implementation (C++ not available)")


# Constants
N_MOVES = 18
MOVE_NAMES = [
    "U", "U'", "D", "D'", "F", "F'", "B", "B'",
    "L", "L'", "R", "R'", "M", "M'", "E", "E'", "S", "S'"
]


class CubeEnvironment:
    """
    Gym-like environment for Rubik's Cube.
    
    Observation: 54 sticker values (0-5)
    Action: 18 moves (0-17)
    Reward: +100 for solving, -1 per move
    """
    
    def __init__(self, reward_solved: float = 100.0, reward_per_move: float = -1.0):
        if USING_CPP:
            self.cube = cube_core.Cube()
        else:
            self.cube = PythonCube()
        
        self.reward_solved = reward_solved
        self.reward_per_move = reward_per_move
        self.n_actions = N_MOVES  # 18
        self.steps = 0
        self.scramble_depth = 0
        
    def reset(self, scramble_depth: Optional[int] = None) -> List[int]:
        """
        Reset environment with optional scramble.
        
        Args:
            scramble_depth: Number of random moves to scramble.
                           If None, uses a random depth 1-20.
        
        Returns:
            Initial state as list of 54 sticker values.
        """
        self.cube.reset()
        
        if scramble_depth is None:
            scramble_depth = random.randint(1, 20)
        
        self.scramble_depth = scramble_depth
        self.cube.scramble(scramble_depth)
        self.steps = 0
        
        return self.cube.get_state()
    
    def reset_with_range(self, min_depth: int, max_depth: int) -> List[int]:
        """Reset with scramble depth uniformly sampled from range."""
        depth = random.randint(min_depth, max_depth)
        return self.reset(depth)
    
    def step(self, action: int) -> Tuple[List[int], float, bool]:
        """
        Take an action in the environment.
        
        Args:
            action: Move ID (0-17)
        
        Returns:
            (next_state, reward, done)
        """
        self.cube.apply_move(action)
        self.steps += 1
        
        done = self.cube.is_solved()
        
        if done:
            reward = self.reward_solved
        else:
            reward = self.reward_per_move
        
        return self.cube.get_state(), reward, done
    
    def get_state(self) -> List[int]:
        """Get current state."""
        return self.cube.get_state()
    
    def is_solved(self) -> bool:
        """Check if cube is solved."""
        return self.cube.is_solved()
    
    def render(self) -> str:
        """Get string representation of cube."""
        return str(self.cube)
    
    @staticmethod
    def action_name(action: int) -> str:
        """Get human-readable name for action."""
        return MOVE_NAMES[action]


def encode_state(stickers: List[int], device: str = "cpu") -> torch.Tensor:
    """
    Convert 54 sticker values to (6, 3, 3, 6) one-hot tensor.
    
    Args:
        stickers: List of 54 integers (0-5), representing colors
                  Ordered as: face0[0-8], face1[0-8], ..., face5[0-8]
        device: Target device for tensor
    
    Returns:
        Tensor of shape (6, 3, 3, 6) where:
        - Dim 0: Face index (Up, Down, Front, Back, Left, Right)
        - Dim 1: Row (0-2)
        - Dim 2: Column (0-2)
        - Dim 3: One-hot color encoding
    """
    state = torch.zeros(6, 3, 3, 6, device=device)
    
    for face in range(6):
        for row in range(3):
            for col in range(3):
                sticker_idx = face * 9 + row * 3 + col
                color = stickers[sticker_idx]
                state[face, row, col, color] = 1.0
    
    return state


def encode_state_batch(sticker_batch: List[List[int]], device: str = "cpu") -> torch.Tensor:
    """
    Vectorized batch encoding for efficient GPU training.
    
    Args:
        sticker_batch: List of N cube states, each with 54 stickers
        device: Target device for tensor
    
    Returns:
        Tensor of shape (N, 6, 3, 3, 6)
    """
    batch_size = len(sticker_batch)
    states = torch.zeros(batch_size, 6, 3, 3, 6, device=device)
    
    # Convert to tensor for indexing
    sticker_tensor = torch.tensor(sticker_batch, dtype=torch.long, device=device)  # (N, 54)
    
    # Vectorized encoding
    batch_indices = torch.arange(batch_size, device=device)
    
    for face in range(6):
        for row in range(3):
            for col in range(3):
                idx = face * 9 + row * 3 + col
                colors = sticker_tensor[:, idx]  # (N,)
                states[batch_indices, face, row, col, colors] = 1.0
    
    return states


def decode_state(encoded: torch.Tensor) -> List[int]:
    """
    Convert (6, 3, 3, 6) one-hot tensor back to 54 sticker values.
    
    Args:
        encoded: Tensor of shape (6, 3, 3, 6)
    
    Returns:
        List of 54 integers (0-5)
    """
    stickers = []
    for face in range(6):
        for row in range(3):
            for col in range(3):
                color = encoded[face, row, col].argmax().item()
                stickers.append(color)
    return stickers


def count_correct_stickers(stickers: List[int]) -> int:
    """
    Count stickers that match the center color of their face.
    Used for reward shaping.
    
    Args:
        stickers: List of 54 sticker values
    
    Returns:
        Number of correctly positioned stickers (0-54)
    """
    correct = 0
    for face in range(6):
        center_color = stickers[face * 9 + 4]  # Center of each face
        for i in range(9):
            if stickers[face * 9 + i] == center_color:
                correct += 1
    return correct


class VectorizedCubeEnv:
    """
    Vectorized environment for parallel cube simulations.
    Useful for batch data collection during training.
    """
    
    def __init__(self, n_envs: int, reward_solved: float = 100.0, reward_per_move: float = -1.0):
        self.n_envs = n_envs
        
        if USING_CPP:
            self.cubes = [cube_core.Cube() for _ in range(n_envs)]
        else:
            self.cubes = [PythonCube() for _ in range(n_envs)]
        
        self.reward_solved = reward_solved
        self.reward_per_move = reward_per_move
        
    def reset_all(self, min_depth: int, max_depth: int) -> List[List[int]]:
        """Reset all environments with random scrambles in range."""
        states = []
        for cube in self.cubes:
            cube.reset()
            depth = random.randint(min_depth, max_depth)
            cube.scramble(depth)
            states.append(cube.get_state())
        return states
    
    def step_all(self, actions: List[int]) -> Tuple[List[List[int]], List[float], List[bool]]:
        """Take actions in all environments."""
        assert len(actions) == self.n_envs
        
        next_states = []
        rewards = []
        dones = []
        
        for cube, action in zip(self.cubes, actions):
            cube.apply_move(action)
            done = cube.is_solved()
            reward = self.reward_solved if done else self.reward_per_move
            
            next_states.append(cube.get_state())
            rewards.append(reward)
            dones.append(done)
        
        return next_states, rewards, dones
    
    def get_states(self) -> List[List[int]]:
        """Get all current states."""
        return [cube.get_state() for cube in self.cubes]
