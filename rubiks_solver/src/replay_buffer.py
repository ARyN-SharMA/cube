"""
Experience Replay Buffer for DQN training.

Stores transitions (state, action, reward, next_state, done) and
provides random sampling for training batches.
"""

import random
from collections import deque
from typing import List, Tuple, Optional

import torch
import numpy as np


class ReplayBuffer:
    """
    Fixed-size replay buffer for storing and sampling transitions.
    
    Uses deque for O(1) append and automatic size limiting.
    Stores raw sticker lists to save memory, encodes on-demand during sampling.
    """
    
    def __init__(self, capacity: int = 100_000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
    
    def push(
        self,
        state: List[int],
        action: int,
        reward: float,
        next_state: List[int],
        done: bool
    ):
        """
        Add a transition to the buffer.
        
        Args:
            state: Current state (54 sticker values)
            action: Action taken (0-17)
            reward: Reward received
            next_state: Next state (54 sticker values)
            done: Whether episode ended
        """
        # Store as tuples to save memory
        self.buffer.append((
            tuple(state),
            action,
            reward,
            tuple(next_state),
            done
        ))
    
    def sample(self, batch_size: int) -> Tuple[List, List, List, List, List]:
        """
        Sample a random batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
        
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
            Each is a list of batch_size elements
        """
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            [list(s) for s in states],
            list(actions),
            list(rewards),
            [list(s) for s in next_states],
            list(dones)
        )
    
    def sample_tensors(
        self,
        batch_size: int,
        device: str = "cpu"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample and return as PyTorch tensors with one-hot encoding.
        
        Args:
            batch_size: Number of transitions to sample
            device: Target device for tensors
        
        Returns:
            Tuple of tensors:
            - states: (batch, 6, 3, 3, 6)
            - actions: (batch,) long
            - rewards: (batch,) float
            - next_states: (batch, 6, 3, 3, 6)
            - dones: (batch,) float
        """
        from .environment import encode_state_batch
        
        states, actions, rewards, next_states, dones = self.sample(batch_size)
        
        return (
            encode_state_batch(states, device),
            torch.tensor(actions, dtype=torch.long, device=device),
            torch.tensor(rewards, dtype=torch.float32, device=device),
            encode_state_batch(next_states, device),
            torch.tensor(dones, dtype=torch.float32, device=device),
        )
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, min_size: int) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.buffer) >= min_size


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay buffer.
    
    Samples transitions with probability proportional to their TD error.
    This focuses learning on surprising/difficult transitions.
    
    Note: More complex and slower than uniform replay.
    Use only if uniform replay is not working well.
    """
    
    def __init__(
        self,
        capacity: int = 100_000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100_000
    ):
        """
        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling weight
            beta_frames: Frames over which to anneal beta to 1.0
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 0
        
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.max_priority = 1.0
    
    def push(
        self,
        state: List[int],
        action: int,
        reward: float,
        next_state: List[int],
        done: bool
    ):
        """Add transition with max priority."""
        transition = (tuple(state), action, reward, tuple(next_state), done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        
        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(
        self,
        batch_size: int,
        device: str = "cpu"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        """
        Sample with prioritization.
        
        Returns:
            (states, actions, rewards, next_states, dones, indices, weights)
        """
        from .environment import encode_state_batch
        
        n = len(self.buffer)
        
        # Calculate sampling probabilities
        probs = self.priorities[:n] ** self.alpha
        probs /= probs.sum()
        
        # Sample indices
        indices = np.random.choice(n, batch_size, p=probs, replace=False)
        
        # Calculate importance sampling weights
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        self.frame += 1
        
        weights = (n * probs[indices]) ** (-beta)
        weights /= weights.max()
        
        # Get transitions
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            encode_state_batch([list(s) for s in states], device),
            torch.tensor(actions, dtype=torch.long, device=device),
            torch.tensor(rewards, dtype=torch.float32, device=device),
            encode_state_batch([list(s) for s in next_states], device),
            torch.tensor(dones, dtype=torch.float32, device=device),
            indices,
            torch.tensor(weights, dtype=torch.float32, device=device),
        )
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """Update priorities based on TD errors."""
        for idx, td_error in zip(indices, td_errors):
            priority = abs(td_error) + 1e-6  # Small constant to avoid zero priority
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, min_size: int) -> bool:
        return len(self.buffer) >= min_size


if __name__ == "__main__":
    # Test the replay buffer
    buffer = ReplayBuffer(capacity=1000)
    
    # Add some dummy transitions
    for i in range(100):
        state = [i % 6] * 54
        action = i % 18
        reward = -1.0 if i < 99 else 100.0
        next_state = [(i + 1) % 6] * 54
        done = i == 99
        buffer.push(state, action, reward, next_state, done)
    
    print(f"Buffer size: {len(buffer)}")
    print(f"Ready for training: {buffer.is_ready(64)}")
    
    # Sample a batch
    states, actions, rewards, next_states, dones = buffer.sample(8)
    print(f"\nSample batch:")
    print(f"  States: {len(states)} x {len(states[0])}")
    print(f"  Actions: {actions}")
    print(f"  Rewards: {rewards}")
    print(f"  Dones: {dones}")
