#!/usr/bin/env python3
"""
Test script to verify AI visualization works
"""

import matplotlib
matplotlib.use('MacOSX')
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from train_ai import BallFocusedCarBallEnv

# Create environment with human rendering
env = BallFocusedCarBallEnv(render_mode="human", max_episode_steps=100)

# Load model
model = PPO.load("models/continued_ball_focused_model.zip")

print("Testing AI visualization...")
print("You should see a window with the car and ball!")

# Run one episode with rendering
obs, info = env.reset()
for step in range(100):  # Run for 100 steps
    action, _ = model.predict(obs, deterministic=False)
    obs, reward, terminated, truncated, info = env.step(action)
    
    # Render the environment
    env.render()
    
    if terminated or truncated:
        break

print("Test completed!")
env.close()
