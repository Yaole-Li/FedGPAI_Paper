import numpy as np
import torch
import time
import os
import gc
from lib.FedGPAI.models import MLPFeatureExtractor, MLPRegressor
from lib.datasets.air.data_processor import data_processing_air
from copy import deepcopy
from torch.optim import Adam
from config.fedgpai_config import FedGPAIConfig

# Load configuration
args = FedGPAIConfig()

# Set device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load and split Air dataset
print(f"Loading {args.dataset} dataset...")
X, Y = data_processing_air(args)
X_train, Y_train, X_test, Y_test = {}, {}, {}, {}
for client_id in range(args.num_clients):
    total_samples = len(Y[client_id])
    test_size = int(total_samples * args.test_ratio)
    train_size = total_samples - test_size
    indices = np.random.permutation(total_samples)
    train_indices, test_indices = indices[:train_size], indices[train_size:]
    X_train[client_id], Y_train[client_id] = X[client_id][train_indices], Y[client_id][train_indices]
    X_test[client_id], Y_test[client_id] = X[client_id][test_indices], Y[client_id][test_indices]
print(f"Data split completed. Training samples per client: {train_size}, Test samples per client: {test_size}")
args.num_samples = train_size
input_dim = X_train[0].shape[1]

# Logging and checkpoint setup
current_time = time.strftime('%Y%m%d_%H%M%S')
checkpoint_dir = os.path.join("checkpoints", f"FedGPAI_as_FedRep_{args.dataset}_{args.num_clients}_{args.global_rounds}_{current_time}")
os.makedirs(checkpoint_dir, exist_ok=True)
log_file_path = os.path.join(checkpoint_dir, f"log.txt")
with open(log_file_path, 'w') as log_file:
    log_file.write(f"===== Training Started: FedGPAI as FedRep =====\n")
    # Record configuration parameters
    config_dict = args.to_dict()
    for key, value in config_dict.items():
        log_file.write(f"{key}: {value}\n")
    log_file.write("\n")
print(f"Checkpoints and logs will be saved to: {checkpoint_dir}")

def parse_hidden_dims(dims_str):
    if not dims_str: return []
    return [int(dim) for dim in dims_str.split(',')]

def get_models(input_dim, args, device):
    """
    Modified model initialization:
    - Global model is feature extractor (Body)
    - Local model contains a feature extractor and a private regressor (Head)
    """
    extractor_dims = parse_hidden_dims(args.extractor_hidden_dims)
    regressor_dims = parse_hidden_dims(args.regressor_hidden_dims)
    
    global_extractor = MLPFeatureExtractor(input_dim, args.output_dim, extractor_dims).to(device)
    
    local_models = []
    for _ in range(args.num_clients):
        model = torch.nn.Module()
        model.feature_extractor = MLPFeatureExtractor(input_dim, args.output_dim, extractor_dims).to(device)
        model.feature_extractor.load_state_dict(deepcopy(global_extractor.state_dict()))
        model.regressor = MLPRegressor(args.output_dim, regressor_dims).to(device)
        local_models.append(model)
        
    return local_models, global_extractor

def get_gradient_magnitudes(model, x, y, device):
    """Calculate gradient magnitudes of all parameters in the model on data (x, y)"""
    model.zero_grad()
    features = model.feature_extractor(x)
    predictions = model.regressor(features)
    loss = torch.mean((predictions - y)**2)
    loss.backward()
    
    grad_mag = {}
    with torch.no_grad():
        # Only calculate gradients for feature extractor
        for name, param in model.feature_extractor.named_parameters():
            if param.grad is not None:
                grad_mag[name] = torch.norm(param.grad.data)
            else:
                grad_mag[name] = torch.tensor(0.0).to(device)
    return grad_mag

def create_averaged_regressor(local_models, args, device):
    """Create an averaged regressor for global model evaluation"""
    regressor_dims = parse_hidden_dims(args.regressor_hidden_dims)
    averaged_regressor = MLPRegressor(args.output_dim, regressor_dims).to(device)
    
    avg_state_dict = deepcopy(averaged_regressor.state_dict())
    for key in avg_state_dict.keys():
        avg_state_dict[key] = torch.stack([model.regressor.state_dict()[key] for model in local_models]).mean(0)
    averaged_regressor.load_state_dict(avg_state_dict)
    return averaged_regressor

def calculate_cumulative_mse_for_round(models, X_data, Y_data, args, is_global_model, global_extractor=None, averaged_regressor=None, device='cpu'):
    num_clients = args.num_clients
    batch_size = args.batch_size
    num_samples = len(Y_data[0]) if len(Y_data) > 0 else 0
    if num_samples == 0: return torch.zeros(0, 1).to(device)

    num_batches = (num_samples + batch_size - 1) // batch_size
    e = []

    for k in range(num_clients):
        X_set, Y_set = X_data[k], Y_data[k]
        e_client = torch.zeros(num_batches).to(device)

        for batch_idx in range(num_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, len(Y_set))
            x_batch = torch.tensor(X_set[start:end], dtype=torch.float32).to(device)
            y_batch = torch.tensor(Y_set[start:end], dtype=torch.float32).to(device).view(-1, 1)
            if x_batch.shape[0] == 0: continue

            with torch.no_grad():
                if is_global_model:
                    global_extractor.eval()
                    averaged_regressor.eval()
                    features = global_extractor(x_batch)
                    predictions = averaged_regressor(features)
                else:
                    local_model = models[k]
                    local_model.eval()
                    features = local_model.feature_extractor(x_batch)
                    predictions = local_model.regressor(features)
            
            mse = torch.mean((predictions - y_batch)**2)
            if batch_idx == 0:
                e_client[batch_idx] = mse
            else:
                e_client[batch_idx] = (1/(batch_idx+1)) * ((batch_idx * e_client[batch_idx-1]) + mse)
        e.append(e_client)

    e_stacked = torch.stack(e, dim=1)
    return torch.reshape(torch.mean(e_stacked, dim=1), (-1, 1))

def save_models(global_extractor, local_models, round_num, checkpoint_dir):
    """Save models to checkpoint directory"""
    models_dir = os.path.join(checkpoint_dir, f"models_round_{round_num}")
    os.makedirs(models_dir, exist_ok=True)
    
    # Save global feature extractor
    torch.save(global_extractor.state_dict(), os.path.join(models_dir, "global_extractor.pth"))
    
    # Save all local models
    for i, local_model in enumerate(local_models):
        client_dir = os.path.join(models_dir, f"client_{i}")
        os.makedirs(client_dir, exist_ok=True)
        torch.save(local_model.feature_extractor.state_dict(), os.path.join(client_dir, "feature_extractor.pth"))
        torch.save(local_model.regressor.state_dict(), os.path.join(client_dir, "regressor.pth"))
    
    print(f"Models saved to: {models_dir}")

# --- Main Training Loop ---

# Initialize models
local_models, global_extractor = get_models(input_dim, args, device)

# Initialize MSE trackers and history
trackers = {name: torch.zeros(0, 1).to(device) for name in ['local_train', 'local_test', 'global_train', 'global_test']}
histories = {name: [] for name in trackers}
rounds_history = []

print(f"Starting training ({args.global_rounds} rounds)...")

# Save initial models
save_models(global_extractor, local_models, 0, checkpoint_dir)

for cc in range(args.global_rounds):
    print(f"\nGlobal round {cc+1}/{args.global_rounds}")

    all_extractor_states = []
    
    # --- Client local training ---
    for j in range(args.num_clients):
        local_model = local_models[j]
        
        # 1. GPAI-style personalized feature extractor (Body)
        # Prepare a temporary global model for calculating g_g
        temp_global_model = torch.nn.Module()
        temp_global_model.feature_extractor = deepcopy(global_extractor)
        temp_global_model.regressor = local_model.regressor # Use local head

        # Prepare data
        num_train_samples = len(Y_train[j])
        batch_start = np.random.randint(0, max(1, num_train_samples - args.batch_size))
        batch_end = min(batch_start + args.batch_size, num_train_samples)
        x_j = torch.tensor(X_train[j][batch_start:batch_end, :], dtype=torch.float32).to(device)
        y_j = torch.tensor(Y_train[j][batch_start:batch_end], dtype=torch.float32).to(device).view(-1, 1)
        if x_j.shape[0] == 0: continue

        # Calculate g_g and g_i
        g_g = get_gradient_magnitudes(temp_global_model, x_j, y_j, device)
        g_i = get_gradient_magnitudes(local_model, x_j, y_j, device)

        # Parameter-wise interpolation
        personalized_extractor_state = deepcopy(local_model.feature_extractor.state_dict())
        L_g = torch.sqrt(sum(v**2 for v in g_g.values()))
        L_i = torch.sqrt(sum(v**2 for v in g_i.values()))
        epsilon = 1e-8

        for name in personalized_extractor_state.keys():
            if name in g_g and name in g_i:
                g_g_norm = g_g[name] / (L_g + epsilon)
                g_i_norm = g_i[name] / (L_i + epsilon)
                alpha_j = 1 - (g_g_norm / (g_i_norm + g_g_norm + epsilon))
                global_param = global_extractor.state_dict()[name]
                local_param = local_model.feature_extractor.state_dict()[name]
                personalized_extractor_state[name] = alpha_j * local_param + (1 - alpha_j) * global_param
        
        local_model.feature_extractor.load_state_dict(personalized_extractor_state)

        # 2. FedRep-style local training
        local_model.train()
        optimizer = Adam(local_model.parameters(), lr=args.eta, weight_decay=args.weight_decay)
        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.tensor(X_train[j]), torch.tensor(Y_train[j])),
            batch_size=args.batch_size, shuffle=True
        )
        for _ in range(args.local_rounds):
            for x_batch, y_batch in train_loader:
                x_batch, y_batch = x_batch.to(device).float(), y_batch.to(device).float().view(-1, 1)
                optimizer.zero_grad()
                features = local_model.feature_extractor(x_batch)
                predictions = local_model.regressor(features)
                loss = torch.mean((predictions - y_batch)**2)
                loss.backward()
                optimizer.step()
        
        all_extractor_states.append(deepcopy(local_model.feature_extractor.state_dict()))

    # --- Global model aggregation (Body) ---
    if all_extractor_states:
        avg_extractor_state = deepcopy(global_extractor.state_dict())
        for key in avg_extractor_state:
            avg_extractor_state[key] = torch.stack([state[key] for state in all_extractor_states]).mean(0)
        global_extractor.load_state_dict(avg_extractor_state)

    # --- Evaluation ---
    rounds_history.append(cc + 1)
    averaged_regressor = create_averaged_regressor(local_models, args, device)
    
    eval_configs = {
        'local_train': (local_models, X_train, Y_train, False, None, None),
        'local_test': (local_models, X_test, Y_test, False, None, None),
        'global_train': (None, X_train, Y_train, True, global_extractor, averaged_regressor),
        'global_test': (None, X_test, Y_test, True, global_extractor, averaged_regressor)
    }
    
    log_str = f"Round {cc+1}/{args.global_rounds}"
    for name, (models_eval, X, Y, is_global, glob_ext, avg_reg) in eval_configs.items():
        tracker = trackers[name]
        error_round = calculate_cumulative_mse_for_round(models_eval, X, Y, args, is_global, glob_ext, avg_reg, device)
        
        # Ensure tracker and current round error shapes match
        if tracker.size(0) != error_round.size(0):
            tracker = torch.zeros_like(error_round)
        
        tracker = (1/(cc+1)) * ((cc * tracker) + error_round)
        final_mse = tracker[-1].item() if tracker.numel() > 0 else 0
        histories[name].append(final_mse)
        trackers[name] = tracker
        log_str += f" | {name}_MSE: {final_mse:.6f}"
    
    print(log_str)
    with open(log_file_path, 'a') as f: f.write(log_str + "\n")
    
    # Save models every 5 rounds
    if (cc + 1) % 5 == 0:
        save_models(global_extractor, local_models, cc + 1, checkpoint_dir)
    
    # Clean up GPU memory
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    gc.collect()

# Save final models
save_models(global_extractor, local_models, args.global_rounds, checkpoint_dir)

# Record final results
labels = {
    'local_train': 'Local Model - Train Set', 'local_test': 'Local Model - Test Set',
    'global_train': 'Global Model - Train Set', 'global_test': 'Global Model - Test Set'
}

with open(log_file_path, 'a') as log_file:
    log_file.write(f"\n===== Training Completed =====\n")
    for name, history in histories.items():
        if history:
            final_val = history[-1]
            best_val = min(history)
            msg = f"Final {labels[name]} MSE: {final_val:.6f}, Best: {best_val:.6f}"
            print(msg)
            log_file.write(msg + "\n")
    log_file.write(f"Models saved to: {checkpoint_dir}/models_round_*\n")
print(f"Training completed. Models saved to {checkpoint_dir}")
