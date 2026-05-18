"""
DQN Training Loop with Curriculum Learning.

Features:
- Double DQN (use policy net to select actions, target net to evaluate)
- Curriculum learning (gradually increase scramble depth)
- Mixed precision training for GPU efficiency
- Checkpointing and TensorBoard logging
"""

import os
import random
import time
from typing import Optional
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

from .config import Config
from .model import DuelingDQN
from .replay_buffer import ReplayBuffer
from .environment import CubeEnvironment, encode_state


class DQNTrainer:
    """
    Trainer class for DQN with curriculum learning.
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration. Uses default if None.
        """
        self.config = config or Config()
        self.device = torch.device(self.config.device)
        
        print(f"Using device: {self.device}")
        if self.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Initialize environment
        self.env = CubeEnvironment(
            reward_solved=self.config.reward_solved,
            reward_per_move=self.config.reward_per_move
        )
        
        # Initialize networks
        self.policy_net = DuelingDQN(n_actions=self.config.n_actions).to(self.device)
        self.target_net = DuelingDQN(n_actions=self.config.n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target net is never trained directly
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=self.config.learning_rate
        )
        
        # Learning rate scheduler (optional)
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=200_000,
            gamma=0.5
        )
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=self.config.replay_buffer_size)
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.config.use_mixed_precision and self.device.type == "cuda" else None
        
        # Exploration parameter
        self.epsilon = self.config.epsilon_start
        
        # Tracking
        self.episode = 0
        self.total_steps = 0
        self.best_solve_rate = 0.0
        
        # TensorBoard
        self.writer = None
        if TENSORBOARD_AVAILABLE:
            log_dir = Path(self.config.log_dir) / f"run_{int(time.time())}"
            self.writer = SummaryWriter(log_dir)
            print(f"TensorBoard logs: {log_dir}")
        
        # Create checkpoint directory
        Path(self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    def select_action(self, state: list, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state (54 sticker values)
            training: If True, use epsilon-greedy. If False, greedy.
        
        Returns:
            Action index (0-17)
        """
        if training and random.random() < self.epsilon:
            return random.randint(0, self.config.n_actions - 1)
        
        with torch.no_grad():
            state_tensor = encode_state(state, self.device).unsqueeze(0)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax(dim=1).item()
    
    def train_step(self) -> float:
        """
        Perform one training step on a batch from replay buffer.
        
        Returns:
            Loss value
        """
        if not self.replay_buffer.is_ready(self.config.min_buffer_size):
            return 0.0
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample_tensors(
            self.config.batch_size,
            self.device
        )
        
        if self.scaler is not None:
            # Mixed precision training
            with autocast():
                loss = self._compute_loss(states, actions, rewards, next_states, dones)
            
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.config.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Standard training
            loss = self._compute_loss(states, actions, rewards, next_states, dones)
            
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
        
        return loss.item()
    
    def _compute_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Double DQN loss.
        
        Double DQN: Use policy net to select best action, target net to evaluate.
        This reduces overestimation bias of standard DQN.
        """
        # Current Q values: Q(s, a)
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))
        
        # Target Q values using Double DQN
        with torch.no_grad():
            # Select best action using policy net
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            # Evaluate using target net
            next_q = self.target_net(next_states).gather(1, next_actions)
            # Bellman target: r + gamma * Q(s', argmax_a Q_policy(s', a))
            target_q = rewards.unsqueeze(1) + (1 - dones.unsqueeze(1)) * self.config.gamma * next_q
        
        # Huber loss (smooth L1) - more robust to outliers than MSE
        loss = F.smooth_l1_loss(current_q, target_q)
        
        return loss
    
    def update_target_network(self):
        """Copy policy network weights to target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(
            self.config.epsilon_end,
            self.epsilon * self.config.epsilon_decay
        )
    
    def run_episode(self, scramble_depth: int) -> dict:
        """
        Run one episode of training.
        
        Args:
            scramble_depth: Number of scramble moves
        
        Returns:
            Episode statistics dict
        """
        state = self.env.reset(scramble_depth)
        episode_reward = 0.0
        episode_loss = 0.0
        steps = 0
        solved = False
        
        for step in range(self.config.max_steps_per_episode):
            # Select and take action
            action = self.select_action(state, training=True)
            next_state, reward, done = self.env.step(action)
            
            # Store transition
            self.replay_buffer.push(state, action, reward, next_state, done)
            
            # Train
            loss = self.train_step()
            episode_loss += loss
            
            episode_reward += reward
            state = next_state
            steps += 1
            self.total_steps += 1
            
            if done:
                solved = True
                break
        
        return {
            "reward": episode_reward,
            "loss": episode_loss / max(steps, 1),
            "steps": steps,
            "solved": solved,
            "scramble_depth": scramble_depth
        }
    
    def evaluate(self, n_episodes: int = 100) -> dict:
        """
        Evaluate current policy without exploration.
        
        Args:
            n_episodes: Number of evaluation episodes
        
        Returns:
            Evaluation statistics
        """
        self.policy_net.eval()
        
        results = {
            "solved": 0,
            "total_steps": 0,
            "by_depth": {}
        }
        
        # Test on various scramble depths
        depths = [1, 2, 3, 5, 7, 10, 15, 20]
        episodes_per_depth = n_episodes // len(depths)
        
        for depth in depths:
            depth_solved = 0
            depth_steps = 0
            
            for _ in range(episodes_per_depth):
                state = self.env.reset(depth)
                
                for step in range(self.config.max_steps_per_episode):
                    action = self.select_action(state, training=False)
                    state, _, done = self.env.step(action)
                    depth_steps += 1
                    
                    if done:
                        depth_solved += 1
                        break
            
            results["by_depth"][depth] = {
                "solve_rate": depth_solved / episodes_per_depth,
                "avg_steps": depth_steps / episodes_per_depth
            }
            results["solved"] += depth_solved
            results["total_steps"] += depth_steps
        
        results["overall_solve_rate"] = results["solved"] / n_episodes
        results["avg_steps"] = results["total_steps"] / n_episodes
        
        self.policy_net.train()
        return results
    
    def save_checkpoint(self, filename: str = None):
        """Save training checkpoint."""
        if filename is None:
            filename = f"checkpoint_ep{self.episode}.pt"
        
        path = Path(self.config.checkpoint_dir) / filename
        
        torch.save({
            "episode": self.episode,
            "total_steps": self.total_steps,
            "epsilon": self.epsilon,
            "policy_net_state": self.policy_net.state_dict(),
            "target_net_state": self.target_net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "best_solve_rate": self.best_solve_rate,
            "config": self.config,
        }, path)
        
        print(f"Saved checkpoint: {path}")
    
    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.episode = checkpoint["episode"]
        self.total_steps = checkpoint["total_steps"]
        self.epsilon = checkpoint["epsilon"]
        self.policy_net.load_state_dict(checkpoint["policy_net_state"])
        self.target_net.load_state_dict(checkpoint["target_net_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.best_solve_rate = checkpoint.get("best_solve_rate", 0.0)
        
        print(f"Loaded checkpoint: {path}")
        print(f"  Episode: {self.episode}, Epsilon: {self.epsilon:.4f}")
    
    def train(self, resume_from: str = None):
        """
        Main training loop.
        
        Args:
            resume_from: Path to checkpoint to resume from
        """
        if resume_from:
            self.load_checkpoint(resume_from)
        
        print(f"\nStarting training from episode {self.episode}")
        print(f"Total episodes: {self.config.total_episodes}")
        print(f"Curriculum phases: {len(self.config.curriculum)}")
        print()
        
        # Statistics tracking
        recent_rewards = []
        recent_solved = []
        recent_losses = []
        
        start_time = time.time()
        
        pbar = tqdm(
            range(self.episode, self.config.total_episodes),
            desc="Training",
            initial=self.episode,
            total=self.config.total_episodes
        )
        
        for episode in pbar:
            self.episode = episode
            
            # Get scramble depth from curriculum
            min_depth, max_depth = self.config.get_scramble_depth(episode)
            scramble_depth = random.randint(min_depth, max_depth)
            
            # Run episode
            stats = self.run_episode(scramble_depth)
            
            # Track statistics
            recent_rewards.append(stats["reward"])
            recent_solved.append(float(stats["solved"]))
            recent_losses.append(stats["loss"])
            
            # Keep only recent stats
            if len(recent_rewards) > 100:
                recent_rewards.pop(0)
                recent_solved.pop(0)
                recent_losses.pop(0)
            
            # Update target network
            if episode % self.config.target_update_freq == 0:
                self.update_target_network()
            
            # Decay epsilon
            self.decay_epsilon()
            
            # Update learning rate
            self.scheduler.step()
            
            # Logging
            if episode % self.config.log_every == 0:
                avg_reward = sum(recent_rewards) / len(recent_rewards)
                solve_rate = sum(recent_solved) / len(recent_solved)
                avg_loss = sum(recent_losses) / len(recent_losses)
                phase = self.config.get_current_phase(episode)
                
                pbar.set_postfix({
                    "reward": f"{avg_reward:.1f}",
                    "solve": f"{solve_rate:.1%}",
                    "loss": f"{avg_loss:.4f}",
                    "eps": f"{self.epsilon:.3f}",
                    "phase": phase,
                    "depth": f"{min_depth}-{max_depth}"
                })
                
                if self.writer:
                    self.writer.add_scalar("train/reward", avg_reward, episode)
                    self.writer.add_scalar("train/solve_rate", solve_rate, episode)
                    self.writer.add_scalar("train/loss", avg_loss, episode)
                    self.writer.add_scalar("train/epsilon", self.epsilon, episode)
                    self.writer.add_scalar("train/phase", phase, episode)
                    self.writer.add_scalar("train/scramble_depth", scramble_depth, episode)
            
            # Evaluation
            if episode > 0 and episode % self.config.eval_every == 0:
                eval_results = self.evaluate(n_episodes=80)
                
                if self.writer:
                    self.writer.add_scalar("eval/solve_rate", eval_results["overall_solve_rate"], episode)
                    for depth, depth_stats in eval_results["by_depth"].items():
                        self.writer.add_scalar(f"eval/solve_rate_d{depth}", depth_stats["solve_rate"], episode)
                
                # Save best model
                if eval_results["overall_solve_rate"] > self.best_solve_rate:
                    self.best_solve_rate = eval_results["overall_solve_rate"]
                    self.save_checkpoint("best_model.pt")
                
                tqdm.write(f"\nEval @ ep {episode}: Solve rate = {eval_results['overall_solve_rate']:.1%}")
                for depth, ds in eval_results["by_depth"].items():
                    tqdm.write(f"  Depth {depth:2d}: {ds['solve_rate']:.1%}")
            
            # Checkpointing
            if episode > 0 and episode % self.config.save_every == 0:
                self.save_checkpoint()
        
        # Final save
        self.save_checkpoint("final_model.pt")
        
        elapsed = time.time() - start_time
        print(f"\nTraining complete!")
        print(f"Total time: {elapsed / 3600:.1f} hours")
        print(f"Best solve rate: {self.best_solve_rate:.1%}")
        
        if self.writer:
            self.writer.close()


def train_dqn(config: Config = None, resume_from: str = None):
    """
    Convenience function to start training.
    
    Args:
        config: Training configuration
        resume_from: Checkpoint path to resume from
    """
    trainer = DQNTrainer(config)
    trainer.train(resume_from)
    return trainer


if __name__ == "__main__":
    # Quick test
    from .config import get_quick_test_config
    
    config = get_quick_test_config()
    trainer = DQNTrainer(config)
    trainer.train()
