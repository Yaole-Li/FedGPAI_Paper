class FedGPAIConfig:
    """Configuration parameters for FedGPAI algorithm"""
    
    # Dataset and task related parameters
    dataset = 'Air'
    task = 'regression'
    
    # Client related parameters
    num_clients = 4  # Air dataset has 4 clients
    num_samples = 300
    test_ratio = 0.2
    batch_size = 32
    
    # Learning rate related parameters
    lr = 0.01
    eta = lr  # Unified learning rate parameter name
    weight_decay = 1e-4
    
    # Training rounds related parameters
    global_rounds = 20
    local_rounds = 5
    
    # Model related parameters (aligned with FedRep)
    extractor_hidden_dims = "256,128"
    regressor_hidden_dims = "64,32"
    output_dim = 64
    
    def __init__(self):
        """Initialize configuration"""
        pass
    
    def to_dict(self):
        """Convert to dictionary format for logging"""
        return {key: value for key, value in self.__class__.__dict__.items() 
                if not key.startswith('_') and not callable(value)} 