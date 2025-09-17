# Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run training**:
   ```bash
   python fedgpai.py
   ```

3. **View results**: Check the `checkpoints/` directory for training logs and saved models.

# Configuration

Edit `config/fedgpai_config.py` to modify parameters like learning rate, number of rounds, etc.

# Output

- Training logs with MSE metrics
- Saved models every 5 rounds
- Final results summary 