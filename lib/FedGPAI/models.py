import torch
import torch.nn as nn
from copy import deepcopy

# Check if GPU is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class MLPFeatureExtractor(nn.Module):
    """
    Multi-Layer Perceptron (MLP) feature extractor
    Supports up to 7 layers of MLP
    """
    def __init__(self, input_dim, output_dim, hidden_dims=[64, 32], activation=nn.ReLU()):
        super(MLPFeatureExtractor, self).__init__()
        
        # Ensure maximum of 6 hidden layers (plus output layer makes 7)
        if len(hidden_dims) > 6:
            print(f"Warning: Feature extractor specified {len(hidden_dims)} layers, exceeding maximum 6 hidden layers limit. Will only use the first 6 layers.")
            hidden_dims = hidden_dims[:6]
        
        # Build multi-layer neural network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activation)
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        # Combine all layers into sequential model
        self.model = nn.Sequential(*layers)
        self.to(device)
    
    def forward(self, x):
        # x shape: [batch_size, input_dim]
        return self.model(x)

class MLPRegressor(nn.Module):
    """
    Multi-Layer Perceptron (MLP) regressor
    """
    def __init__(self, input_dim, hidden_dims=[64, 32], output_dim=1, activation=nn.ReLU()):
        super(MLPRegressor, self).__init__()
        
        # Ensure maximum of 6 hidden layers
        if len(hidden_dims) > 6:
            print(f"Warning: Regressor specified {len(hidden_dims)} layers, exceeding maximum 6 hidden layers limit. Will only use the first 6 layers.")
            hidden_dims = hidden_dims[:6]
        
        # Build multi-layer neural network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activation)
            prev_dim = hidden_dim
        
        # Output layer (no activation function for regression task)
        layers.append(nn.Linear(prev_dim, output_dim))
        
        # Combine all layers into sequential model
        self.model = nn.Sequential(*layers)
        self.to(device)
    
    def forward(self, x):
        # x shape: [batch_size, input_dim]
        return self.model(x)
