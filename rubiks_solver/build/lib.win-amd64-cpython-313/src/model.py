"""
Dueling DQN Network Architecture for Rubik's Cube.

The network processes (6, 3, 3, 6) one-hot encoded cube states
and outputs Q-values for 18 possible moves.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DuelingDQN(nn.Module):
    """
    Dueling Deep Q-Network for Rubik's Cube.
    
    Architecture:
    - Input: (batch, 6, 3, 3, 6) one-hot cube state
    - Reshape to (batch, 36, 3, 3) treating face x color as channels
    - 2 Conv2D layers for spatial feature extraction
    - Fully connected layers
    - Dueling heads: Value stream + Advantage stream
    - Output: Q-values for 18 actions
    
    Dueling DQN decomposes Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
    This helps the network learn state values faster since many states
    have similar values (equally far from solved).
    """
    
    def __init__(self, n_actions: int = 18):
        super().__init__()
        self.n_actions = n_actions
        
        # Convolutional feature extractor
        # Input: (batch, 36, 3, 3) - 36 channels (6 faces x 6 colors)
        self.conv = nn.Sequential(
            nn.Conv2d(36, 64, kernel_size=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, kernel_size=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
        )
        
        # Calculate flattened size after convolutions
        # Input 3x3 with kernel=2, padding=1 -> 4x4 -> 5x5
        self.fc_input_size = 128 * 5 * 5  # 3200
        
        # Shared feature layer
        self.fc = nn.Sequential(
            nn.Linear(self.fc_input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        
        # Dueling heads
        # Value head: estimates V(s) - how good is this state?
        self.value_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Advantage head: estimates A(s,a) - how much better is action a?
        self.advantage_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier/He initialization."""
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Tensor of shape (batch, 6, 3, 3, 6) - one-hot encoded cube states
        
        Returns:
            Q-values tensor of shape (batch, n_actions)
        """
        batch_size = x.size(0)
        
        # Reshape: (batch, 6, 3, 3, 6) -> (batch, 36, 3, 3)
        # Permute to (batch, 6, 6, 3, 3) then reshape
        x = x.permute(0, 1, 4, 2, 3)  # (batch, 6, 6, 3, 3)
        x = x.reshape(batch_size, 36, 3, 3)  # (batch, 36, 3, 3)
        
        # Convolutional layers
        x = self.conv(x)  # (batch, 128, 5, 5)
        x = x.reshape(batch_size, -1)  # (batch, 3200)
        
        # Fully connected layers
        features = self.fc(x)  # (batch, 256)
        
        # Dueling streams
        value = self.value_head(features)  # (batch, 1)
        advantage = self.advantage_head(features)  # (batch, n_actions)
        
        # Combine using dueling formula: Q = V + (A - mean(A))
        # Subtracting mean ensures identifiability of V and A
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values  # (batch, n_actions)
    
    def get_action(self, state: torch.Tensor) -> int:
        """
        Get greedy action for a single state.
        
        Args:
            state: Tensor of shape (6, 3, 3, 6) or (1, 6, 3, 3, 6)
        
        Returns:
            Action index (0-17)
        """
        if state.dim() == 4:
            state = state.unsqueeze(0)
        
        with torch.no_grad():
            q_values = self.forward(state)
            return q_values.argmax(dim=1).item()
    
    def get_q_values(self, state: torch.Tensor) -> torch.Tensor:
        """
        Get Q-values for a single state.
        
        Args:
            state: Tensor of shape (6, 3, 3, 6) or (1, 6, 3, 3, 6)
        
        Returns:
            Q-values tensor of shape (n_actions,)
        """
        if state.dim() == 4:
            state = state.unsqueeze(0)
        
        with torch.no_grad():
            q_values = self.forward(state)
            return q_values.squeeze(0)


class SimpleDQN(nn.Module):
    """
    Simpler DQN without dueling architecture.
    Useful for comparison or if dueling proves unstable.
    """
    
    def __init__(self, n_actions: int = 18):
        super().__init__()
        self.n_actions = n_actions
        
        # Flatten input: 6*3*3*6 = 324
        self.fc = nn.Sequential(
            nn.Linear(324, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, n_actions),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        x = x.reshape(batch_size, -1)  # (batch, 324)
        return self.fc(x)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_summary(model: nn.Module) -> str:
    """Get a summary of the model architecture."""
    lines = [
        f"Model: {model.__class__.__name__}",
        f"Total parameters: {count_parameters(model):,}",
        "",
        "Architecture:",
    ]
    
    for name, module in model.named_children():
        if isinstance(module, nn.Sequential):
            lines.append(f"  {name}:")
            for i, layer in enumerate(module):
                lines.append(f"    {i}: {layer}")
        else:
            lines.append(f"  {name}: {module}")
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Test the network
    model = DuelingDQN(n_actions=18)
    print(get_model_summary(model))
    
    # Test forward pass
    batch = torch.randn(4, 6, 3, 3, 6)  # Random batch
    q_values = model(batch)
    print(f"\nInput shape: {batch.shape}")
    print(f"Output shape: {q_values.shape}")
    print(f"Q-values range: [{q_values.min():.3f}, {q_values.max():.3f}]")
