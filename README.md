# Car Ball Game - AI Training Project

A 2D car simulation game with AI training capabilities using Stable Baselines3 and reinforcement learning.

## 🎮 Game Modes

### Manual Mode
Play the game with keyboard controls:
```bash
python run_game.py --mode manual
```

**Controls:**
- ↑ - Accelerate
- ↓ - Brake  
- ← - Turn left
- → - Turn right
- ESC - Quit

### AI Mode
Watch a trained AI agent play:
```bash
python run_game.py --mode ai --episodes 5
```

**Options:**
- `--keep_open` - Keep window open after episode ends
- `--episodes N` - Number of episodes to run

## 🤖 AI Training

### Quick Start
```bash
# Train a new AI agent
python train_ai.py --mode new --timesteps 200000

# Continue training from existing model
python train_ai.py --mode continue --timesteps 100000

# Evaluate a trained model
python train_ai.py --mode eval --episodes 10
```

### Movement-Required Reward System

**Key Feature: NO POSITIVE REWARDS WHEN STATIONARY!**

**Ball-Focused Rewards (Current):**
- ✅ Ball collection: +1000 × (1 + score) points (MASSIVE REWARD - PRIMARY OBJECTIVE)
- ✅ X-distance reward: 25 × exp(-x_distance/20) (ONLY when moving, 0-25 points)
- ✅ Y-distance reward: 25 × exp(-y_distance/20) (ONLY when moving, 0-25 points)
- ✅ X-improvement: +2.5 × x_improvement × exp(min(x_improvement,2)) (ONLY when moving)
- ✅ Y-improvement: +2.5 × y_improvement × exp(min(y_improvement,2)) (ONLY when moving)
- ✅ Acceleration reward: +1 × acceleration_input (ONLY when getting closer to ball)
- ✅ Braking reward: +0.8 × brake_input (ONLY when getting closer to ball)
- ✅ Getting unstuck: +1.5 points (reversing when stuck at walls)
- ❌ X/Y getting farther: -1 × loss × exp(min(loss,2)) (ONLY when moving)
- ❌ Stationary penalty: -2.0 - 0.1 × steps (strong increasing penalty)
- ❌ Out of bounds: -5 points

**Why This Works:**
- AI must move to get positive rewards
- Exponential distance rewards encourage getting closer
- Strong penalties prevent stationary behavior
- Ball collection remains the ultimate goal

### Training Parameters

- **Timesteps**: 200,000+ recommended
- **Parallel Environments**: 4-8 recommended
- **Learning Rate**: 1e-3
- **Entropy Coefficient**: 0.3 (encourages exploration)

## 📊 Monitoring Training

### TensorBoard
Monitor training progress:
```bash
# Start TensorBoard
source venv/bin/activate
tensorboard --logdir=./tensorboard_logs/ --port=6006

# Open browser to: http://localhost:6006
```

**Key Metrics to Watch:**
- `rollout/ep_rew_mean` - Average episode reward
- `rollout/ep_len_mean` - Average episode length
- `train/entropy_loss` - Exploration level
- `train/explained_variance` - How well AI understands environment

## 🎯 Success Criteria

- **Ball Collection Rate**: >50% is good, >70% is excellent
- **Average Reward**: Should increase over time
- **Closest Distance**: Should decrease (getting closer to balls)

## 📁 Project Structure

```
car_ball_game/
├── run_game.py                   # Main game runner (manual & AI modes)
├── train_ai.py                   # AI training script (new, continue, eval)
├── car_ball_env.py               # Gymnasium environment
├── game.py                       # Core game logic
├── car.py                        # Car physics
├── visualization.py              # Manual mode visualization
├── models/                       # Trained AI models
├── tensorboard_logs/             # Training logs
└── requirements.txt              # Dependencies
```

## 🚀 Installation

1. **Clone and setup:**
```bash
git clone <your-repo>
cd car_ball_game
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Run the game:**
```bash
python run_game.py --mode manual
```

## 🔧 Troubleshooting

### AI Not Learning?
1. **Check reward structure** - Use ball-focused rewards
2. **Increase training time** - Try 500K+ timesteps
3. **Monitor TensorBoard** - Look for learning curves
4. **Check movement** - AI should be moving around

### TensorBoard Not Found?
```bash
source venv/bin/activate
pip install tensorboard
```

### Model Not Found?
```bash
# Train a new model
python train_ai.py --mode new --timesteps 50000

# Continue training existing model
python train_ai.py --mode continue --timesteps 100000
```

## 📈 Training Tips

1. **Use movement-required rewards** - Prevents AI from exploiting stationary behavior
2. **Start with 50K timesteps** - Quick test to see if AI is learning
3. **Continue training** - Use `--mode continue` to build on existing models
4. **Monitor TensorBoard** - Watch for increasing rewards and movement
5. **Be patient** - RL training takes time, but movement-required rewards help

## 🎉 Success!

When your AI is working well, you should see:
- **Movement**: AI actively moving around the arena
- **Positive Rewards**: Getting rewards from movement and distance
- **Closest Distance**: Getting closer to balls (under 20 units is good)
- **Ball Collection**: Eventually collecting balls consistently

## 🚀 Quick Commands

```bash
# Play manually
python run_game.py --mode manual

# Watch AI play
python run_game.py --mode ai --episodes 3

# Train new AI
python train_ai.py --mode new --timesteps 50000

# Continue training
python train_ai.py --mode continue --timesteps 100000

# Evaluate AI
python train_ai.py --mode eval --episodes 5

# Monitor training
tensorboard --logdir=./tensorboard_logs/ --port=6006
```

Happy training! 🚗⚽🤖
