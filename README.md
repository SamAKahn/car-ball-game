# Car Ball Game - AI Training Project

A 2D car simulation game with AI training capabilities using Stable Baselines3 and reinforcement learning.

## ⚡ Recent Improvements

- **Enhanced Acceleration**: Car now accelerates 2x faster (4x vs 2x) for more responsive gameplay
- **Faster Braking**: Braking speed doubled (1.5 → 3.0) for better control
- **Higher Top Speed**: Increased maximum speed from 20 to 25 for faster movement
- **Improved Steering**: Maximum steering angle increased (16° → 20°) for sharper turns
- **Larger Ball**: Ball size doubled (radius 0.5 → 1.0) for easier collection
- **Window Close Handling**: Game now properly exits when you close the window
- **Balanced Rewards**: Most rewards scaled down 10x, ball collection restored to 10,000 for optimal learning
- **AI Window Close**: AI mode now properly exits when you close the window

## 🎮 Game Modes

### Manual Mode
Play the game with keyboard controls:
```bash
source venv/bin/activate && python run_game.py --mode manual
```

**Controls:**
- ↑ - Accelerate forward
- ↓ - Brake/Reverse
- ← - Turn left
- → - Turn right
- ESC - Quit

### AI Mode
Watch a trained AI agent play:
```bash
source venv/bin/activate && python run_game.py --mode ai --episodes 5
```

**Options:**
- `--episodes N` - Number of episodes to run
- `--model_path PATH` - Specify which model to use
- `--no_render` - Disable visualization (faster)
- `--keep_open` - Keep window open after episode ends

## 🤖 AI Training

### Quick Start
```bash
# Train a new AI agent
source venv/bin/activate && python train_ai.py --mode new --timesteps 200000

# Continue training from existing model
source venv/bin/activate && python train_ai.py --mode continue --timesteps 100000

# Evaluate a trained model
source venv/bin/activate && python train_ai.py --mode eval --n_episodes 10
```

### Balanced Positive Reward System

**Key Feature: ENCOURAGING REWARDS WITH BALL COLLECTION PRIORITY!**

**Ball-Focused Rewards (Current):**
- ✅ Ball collection: +10,000 + time_bonus (MASSIVE REWARD - PRIMARY OBJECTIVE)
- ✅ Ball distance: +0.75/distance (small reward for being close to ball)
- ✅ Wall distance: -0.25/distance (very small penalty for being close to walls)
- ✅ Wall escape: +0.375 × distance_moved_away (when <3 units from wall)
- ✅ Velocity toward ball: +0.225 × velocity_component (bonus for moving toward ball)
- ❌ Velocity away from ball: -0.25 × velocity_component (penalty for moving away)
- ✅ Orientation: +0.15 × alignment (reward for pointing toward ball, <60°)
- ❌ Poor orientation: -0.025 × misalignment (penalty for pointing away, >120°)
- ✅ Speed bonus: +0.0375 × speed (when moving toward ball)
- ✅ Anti-stuck: +25 points (reversing when stuck near walls)
- ✅ Movement: +0.0375 points (reward for any movement)
- ❌ Stationary penalty: -0.1 to -0.25 points (penalty for not moving)
- ❌ Control penalty: -0.15 × (accel + steering + brake)
- ❌ Time penalty: -0.05 points per step
- ❌ Out of bounds: -300 points (strong penalty)

**Why This Works:**
- Ball collection is overwhelmingly the primary objective
- All other rewards are scaled proportionally and encouraging
- AI gets positive feedback for good behaviors
- Balanced learning without any single reward dominating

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
source venv/bin/activate && python run_game.py --mode manual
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
source venv/bin/activate && python train_ai.py --mode new --timesteps 50000

# Continue training existing model
source venv/bin/activate && python train_ai.py --mode continue --timesteps 100000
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
source venv/bin/activate && python run_game.py --mode manual

# Watch AI play
source venv/bin/activate && python run_game.py --mode ai --episodes 5

# Watch AI with specific model
source venv/bin/activate && python run_game.py --mode ai --episodes 5 --model_path models/ball_focused_model.zip

# Train new AI
source venv/bin/activate && python train_ai.py --mode new --timesteps 50000

# Continue training
source venv/bin/activate && python train_ai.py --mode continue --timesteps 100000

# Evaluate AI
source venv/bin/activate && python train_ai.py --mode eval --n_episodes 5

# Monitor training
source venv/bin/activate && tensorboard --logdir=./tensorboard_logs/ --port=6006
```

Happy training! 🚗⚽🤖
