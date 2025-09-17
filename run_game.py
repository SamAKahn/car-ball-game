"""
Consolidated Game Runner for Car Ball Game
Single script to run the game in any mode: manual, AI, or training.
"""

import os
import argparse
import numpy as np
from stable_baselines3 import SAC

from game import Game
from visualization import Visualizer
from car_ball_env import CarBallEnv
from train_ai import BallFocusedCarBallEnv


def run_manual_mode():
    """Run the game in manual mode with keyboard controls."""
    print("🎮 MANUAL MODE - Use arrow keys to control the car")
    print("Controls:")
    print("  ↑ - Accelerate")
    print("  ↓ - Brake")
    print("  ← - Turn left")
    print("  → - Turn right")
    print("  ESC - Quit")
    print()
    
    game = Game()
    visualization = Visualizer(game)
    visualization.run()


def run_ai_mode(model_path=None, n_episodes=5, render=True, keep_open=False):
    """Run the game in AI mode using a trained model."""
    print("🤖 AI MODE - AI agent plays the game")
    print("=" * 50)
    
    # Find model if not specified
    if model_path is None or not os.path.exists(model_path):
        print("Looking for available models...")
        if os.path.exists("models/"):
            models = [f for f in os.listdir("models/") if f.endswith('.zip')]
            if models:
                # Sort by modification time, newest first
                models.sort(key=lambda x: os.path.getmtime(f"models/{x}"), reverse=True)
                model_path = f"models/{models[0]}"
                print(f"Using model: {model_path}")
            else:
                print("No models found. Train a model first:")
                print("  python train_ai_consolidated.py --mode new")
                return
        else:
            print("No models directory found. Train a model first:")
            print("  python train_ai_consolidated.py --mode new")
            return
    
    # Load model
    print(f"Loading model: {model_path}")
    model = SAC.load(model_path)
    
    # Create environment
    render_mode = "human" if render else None
    from train_ai import BallFocusedCarBallEnv
    env = BallFocusedCarBallEnv(render_mode=render_mode, max_episode_steps=7200)
    
    # Set up global exit flag
    exit_requested = False
    
    # Run episodes
    for episode in range(n_episodes):
        if exit_requested:
            print("Exiting early...")
            break
            
        print(f"\n🎯 Episode {episode + 1}/{n_episodes}")
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        
        # Simple approach - no event handlers during episode
        
        while True:
            # Check if window was closed (game_over set by close event handler)
            if hasattr(env, 'game') and env.game.game_over:
                print("\n🛑 Window closed - Episode ended")
                break
                
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Render the environment if rendering is enabled
            if render:
                env.render()
            
            episode_reward += reward
            episode_length += 1
            
            if terminated or truncated:
                # Simple window handling
                if render:
                    import matplotlib.pyplot as plt
                    if keep_open:
                        print("Episode completed! Close the window to continue...")
                        plt.show(block=True)
                    else:
                        plt.pause(1.0)  # Brief pause to see result
                break
        
        print(f"Episode {episode + 1} completed:")
        print(f"  Score: {info['score']}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Length: {episode_length}")
    
    env.close()
    print(f"\n✅ Completed {n_episodes} episodes")


def run_training_mode(timesteps=200000, n_envs=4, reward_type="ball_focused"):
    """Run AI training."""
    print("🚀 TRAINING MODE - Training AI agent")
    print("=" * 50)
    
    from train_ai import train_agent, evaluate_model
    
    # Train the agent
    model = train_agent(
        total_timesteps=timesteps,
        n_envs=n_envs,
        reward_type=reward_type,
        save_path="models/"
    )
    
    # Evaluate the trained model
    print("\n🔍 Evaluating trained model...")
    model_path = f"models/{reward_type}_model.zip"
    evaluate_model(model_path, n_episodes=5, render=True, reward_type=reward_type)


def list_available_models():
    """List all available trained models."""
    print("📁 Available Models:")
    print("=" * 30)
    
    if not os.path.exists("models/"):
        print("No models directory found.")
        return
    
    models = [f for f in os.listdir("models/") if f.endswith('.zip')]
    
    if not models:
        print("No trained models found.")
        print("Train a model with:")
        print("  python run_game_consolidated.py --mode training")
        return
    
    for i, model in enumerate(models, 1):
        model_path = f"models/{model}"
        print(f"{i}. {model}")
        
        # Try to get model info
        try:
            model_obj = SAC.load(model_path)
            print(f"   - Policy: {model_obj.policy}")
            print(f"   - Learning rate: {model_obj.learning_rate}")
        except:
            print(f"   - Could not load model info")


def main():
    """Main function for consolidated game runner."""
    parser = argparse.ArgumentParser(description='Consolidated Car Ball Game Runner')
    parser.add_argument('--mode', type=str, 
                       choices=['manual', 'ai', 'training', 'list'], 
                       default='manual',
                       help='Game mode: manual (keyboard), ai (AI agent), training (train AI), list (show models)')
    
    # AI mode arguments
    parser.add_argument('--model_path', type=str, 
                       help='Path to AI model (for AI mode)')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of episodes to run (for AI mode)')
    parser.add_argument('--no_render', action='store_true',
                       help='Disable rendering (for AI mode)')
    parser.add_argument('--keep_open', action='store_true',
                       help='Keep visualization window open after each episode (for AI mode)')
    
    # Training mode arguments
    parser.add_argument('--timesteps', type=int, default=200000,
                       help='Training timesteps (for training mode)')
    parser.add_argument('--n_envs', type=int, default=4,
                       help='Number of parallel environments (for training mode)')
    parser.add_argument('--reward_type', type=str, 
                       choices=['ball_focused', 'standard'], 
                       default='ball_focused',
                       help='Reward structure type (for training mode)')
    
    args = parser.parse_args()
    
    print("🎮 Car Ball Game - Consolidated Runner")
    print("=" * 40)
    
    if args.mode == 'manual':
        run_manual_mode()
    
    elif args.mode == 'ai':
        run_ai_mode(
            model_path=args.model_path,
            n_episodes=args.episodes,
            render=not args.no_render,
            keep_open=args.keep_open
        )
    
    elif args.mode == 'training':
        run_training_mode(
            timesteps=args.timesteps,
            n_envs=args.n_envs,
            reward_type=args.reward_type
        )
    
    elif args.mode == 'list':
        list_available_models()


if __name__ == "__main__":
    main()
