"""
Consolidated AI Training Script for Car Ball Game
All-in-one training solution with multiple modes and reward structures.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

from car_ball_env import CarBallEnv


class BallFocusedCarBallEnv(CarBallEnv):
    """Ball-focused environment where ball collection is ESSENTIAL for high scores."""
    
    def __init__(self, render_mode=None, max_episode_steps=1800):
        super().__init__(render_mode, max_episode_steps)
        
        # Track states for rewards
        self._prev_car_pos = None
        self._prev_distance = None
        self._prev_score = 0
        self._steps_since_movement = 0
        self._total_movement = 0.0
        self._closest_distance = float('inf')
        self._ball_collection_attempts = 0
        self._total_steps = 0
        
    def _calculate_reward(self) -> float:
        """Balanced reward structure focused on finding and collecting balls quickly."""
        reward = 0.0
        
        # Current state
        car_x, car_y = self.game.car.x, self.game.car.y
        car_theta = self.game.car.theta
        ball_x, ball_y = self.game.ball_x, self.game.ball_y
        distance_to_ball = np.sqrt((car_x - ball_x)**2 + (car_y - ball_y)**2)
        speed = abs(self.game.car.v)  # Absolute speed
        velocity_x = self.game.car.v * np.cos(car_theta)
        velocity_y = self.game.car.v * np.sin(car_theta)
        
        # Track movement and position history
        is_moving = False
        movement = 0.0
        distance_improvement = 0.0
        
        if self._prev_car_pos is not None:
            movement = np.sqrt((car_x - self._prev_car_pos[0])**2 + 
                             (car_y - self._prev_car_pos[1])**2)
            self._total_movement += movement
            
            if movement > 0.01:  # Actually moving
                is_moving = True
                self._steps_since_movement = 0
            else:
                self._steps_since_movement += 1
        
        # Track distance improvement
        if self._prev_distance is not None:
            distance_improvement = self._prev_distance - distance_to_ball  # Positive = getting closer
        
        self._prev_car_pos = (car_x, car_y)
        self._prev_distance = distance_to_ball
        self._total_steps += 1
        
        # 1. BALL COLLECTION REWARD (Primary objective - MASSIVE reward)
        if self.game.score > self._prev_score:
            # Time-based bonus for quick collection (using step count)
            time_bonus = max(0, 1000.0 - (self._total_steps * 0.1))  # Bonus decreases over time
            ball_reward = 10000.0 + time_bonus  # 10,000+ points for collecting
            reward += ball_reward
            print(f"🎯 BALL COLLECTED! Score: {self.game.score}, Reward: +{ball_reward}")
        self._prev_score = self.game.score
        
        # 2. DISTANCE IMPROVEMENT REWARD (Reward for getting closer to ball)
        if distance_improvement > 0:  # Getting closer to ball
            # Reward proportional to how much closer we got
            improvement_reward = distance_improvement * 50.0  # 50 points per unit closer
            reward += improvement_reward
        
        # 3. DISTANCE REWARD (Only when close to ball - prevents circular spinning)
        if distance_to_ball < 30.0:  # Reward when reasonably close
            # Linear reward that increases as distance decreases
            distance_reward = 15.0 * (30.0 - distance_to_ball) / 30.0  # 0-15 points
            reward += distance_reward
        
        # 4. HEADING BONUS (Only when close and pointing toward ball)
        if distance_to_ball < 20.0 and distance_to_ball > 1.0:  # Only when close
            ball_direction = np.arctan2(ball_y - car_y, ball_x - car_x)
            heading_diff = abs(car_theta - ball_direction)
            # Normalize to [0, π]
            heading_diff = min(heading_diff, 2 * np.pi - heading_diff)
            
            # Reward for pointing toward ball (only when close)
            heading_alignment = 1.0 - (heading_diff / np.pi)
            heading_bonus = heading_alignment * 8.0  # 0-8 points
            reward += heading_bonus
        
        # 5. VELOCITY TOWARD BALL BONUS (Only when close to ball)
        if distance_to_ball < 30.0 and distance_to_ball > 1.0:  # Only when reasonably close
            # Calculate velocity component toward ball
            ball_direction = np.arctan2(ball_y - car_y, ball_x - car_x)
            velocity_toward_ball = (velocity_x * np.cos(ball_direction) + 
                                  velocity_y * np.sin(ball_direction))
            
            if velocity_toward_ball > 0:  # Moving toward ball
                # Reward proportional to speed toward ball
                toward_bonus = velocity_toward_ball * 8.0  # Up to 8 points
                reward += toward_bonus
        
        # 6. MINIMAL MOVEMENT REWARD (Prevent circular spinning)
        if is_moving:
            # Small reward for movement (not exploration)
            movement_reward = 2.0  # Small reward for movement
            reward += movement_reward
        else:
            # Penalty for being stationary
            stationary_penalty = 1.0 + (self._steps_since_movement * 0.1)  # Escalating penalty
            reward -= min(stationary_penalty, 8.0)  # Cap at 8 points
        
        # 7. ANTI-STUCK MECHANISM (Reward for reversing when near walls)
        wall_threshold = 20.0  # Distance from wall to consider "stuck"
        near_wall = (abs(car_x) > self.arena_size - wall_threshold or 
                    abs(car_y) > self.arena_size - wall_threshold)
        
        # Check if car is stuck (not moving for several steps near wall)
        is_stuck = near_wall and self._steps_since_movement > 10
        
        if is_stuck and self.game.car.v < -0.1:  # Reversing when stuck near wall
            reverse_reward = 25.0  # Higher reward for getting unstuck
            reward += reverse_reward
            print(f"🔄 REVERSING OUT OF WALL! Reward: +{reverse_reward}")
        elif near_wall and self.game.car.v < -0.05:  # General reverse near wall
            reverse_reward = 10.0  # Smaller reward for reversing near wall
            reward += reverse_reward
        
        # 8. CONTROL PENALTY (Penalty for excessive control inputs)
        acceleration_input = abs(self.game.car.acceleration_input)
        steering_input = abs(self.game.car.steering_input)
        brake_input = self.game.car.brake_input
        
        control_penalty = (acceleration_input + steering_input + brake_input) * 0.15
        reward -= control_penalty
        
        # 9. TIME PENALTY (Encourage efficiency)
        time_penalty = 0.05  # Smaller penalty per step
        reward -= time_penalty
        
        # 10. BOUNDARY PENALTY (Stay in arena)
        if abs(car_x) > self.arena_size or abs(car_y) > self.arena_size:
            reward -= 300.0  # Strong penalty for going out of bounds
        
        return reward


def create_training_environment(render_mode=None, n_envs=4, reward_type="ball_focused"):
    """Create training environment with specified reward type."""
    def make_env():
        if reward_type == "ball_focused":
            env = BallFocusedCarBallEnv(render_mode=render_mode, max_episode_steps=1800)
        else:
            env = CarBallEnv(render_mode=render_mode, max_episode_steps=18000)
        env = Monitor(env)
        return env
    
    if n_envs > 1:
        env = make_vec_env(make_env, n_envs=n_envs)
    else:
        env = make_env()
    
    return env


def create_evaluation_environment(render_mode="human", reward_type="ball_focused"):
    """Create evaluation environment."""
    if reward_type == "ball_focused":
        env = BallFocusedCarBallEnv(render_mode=render_mode, max_episode_steps=1800)
    else:
        env = CarBallEnv(render_mode=render_mode, max_episode_steps=18000)
    return env


def train_agent(total_timesteps=200000, n_envs=4, reward_type="ball_focused", save_path="models/"):
    """Train PPO agent with specified reward type."""
    print(f"🚀 AI TRAINING - {reward_type.upper().replace('_', ' ')} MODE")
    print("=" * 60)
    
    if reward_type == "ball_focused":
        print("Reward structure:")
        print("🎯 IMPROVED REWARD STRUCTURE:")
        print("✅ Ball collection: +10,000 + time_bonus (MASSIVE reward, bonus for quick collection)")
        print("✅ Distance improvement: +50 × distance_closer (REWARD for getting closer to ball)")
        print("✅ Distance reward: +15 × (30-distance)/30 (when <30 units)")
        print("✅ Heading bonus: +8 × alignment (when <20 units, pointing toward ball)")
        print("✅ Velocity toward ball: +8 × velocity_component (when <30 units)")
        print("✅ Anti-stuck: +25 points (reversing when stuck near walls)")
        print("✅ Movement: +2.0 points (small reward for movement)")
        print("❌ Stationary penalty: -1 to -8 points (escalating for being stuck)")
        print("❌ Control penalty: -0.15 × (accel + steering + brake)")
        print("❌ Time penalty: -0.05 points per step")
        print("❌ Out of bounds: -300 points (strong penalty)")
        print("")
        print("🎯 GOAL: Learn to approach balls and reverse out of walls!")
    else:
        print("Using standard reward structure")
    
    print()
    
    print("Creating training environment...")
    env = create_training_environment(n_envs=n_envs, reward_type=reward_type)
    
    print("Creating evaluation environment...")
    eval_env = create_evaluation_environment(render_mode=None, reward_type=reward_type)
    
    # Create models directory
    os.makedirs(save_path, exist_ok=True)
    
    # SAC model
    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,  # SAC typically uses lower learning rate
        buffer_size=100000,  # Replay buffer size
        learning_starts=1000,  # Start learning after this many steps
        batch_size=256,  # Larger batch size for SAC
        tau=0.005,  # Soft update coefficient
        gamma=0.99,
        train_freq=1,  # Update every step
        gradient_steps=1,  # Number of gradient steps per update
        ent_coef='auto',  # Automatic entropy tuning
        target_update_interval=1,  # Update target network every step
        target_entropy='auto',  # Automatic target entropy
        use_sde=False,  # Don't use state-dependent exploration
        sde_sample_freq=-1,  # Not using SDE
        use_sde_at_warmup=False,  # Not using SDE
        tensorboard_log="./tensorboard_logs/"
    )
    
    # Setup callbacks
    threshold = 2000.0 if reward_type == "ball_focused" else 200.0
    stop_callback = StopTrainingOnRewardThreshold(reward_threshold=threshold, verbose=1)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_path,
        log_path=save_path,
        eval_freq=15000,
        deterministic=True,
        render=False,
        callback_on_new_best=stop_callback
    )
    
    print(f"Training SAC for {total_timesteps} timesteps...")
    print(f"Using {n_envs} parallel environments")
    print(f"Learning rate: {model.learning_rate}")
    print(f"Buffer size: {model.buffer_size}")
    print(f"Batch size: {model.batch_size}")
    print(f"Learning starts: {model.learning_starts}")
    print(f"Reward threshold: {threshold}")
    
    # Train the model
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True
    )
    
    # Save the final model
    model_name = f"{reward_type}_model"
    final_model_path = os.path.join(save_path, model_name)
    model.save(final_model_path)
    print(f"Model saved to: {final_model_path}")
    
    # Close environments
    env.close()
    eval_env.close()
    
    return model


def evaluate_model(model_path, n_episodes=10, render=True, reward_type="ball_focused"):
    """Evaluate a trained model."""
    print(f"🔍 Evaluating model: {model_path}")
    print("=" * 50)
    
    model = SAC.load(model_path)
    
    # Create evaluation environment
    render_mode = "human" if render else None
    env = create_evaluation_environment(render_mode=render_mode, reward_type=reward_type)
    
    episode_rewards = []
    episode_scores = []
    episode_lengths = []
    episode_movements = []
    episode_closest_distances = []
    
    print(f"Running {n_episodes} evaluation episodes...")
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        episode_movement = 0
        closest_distance = float('inf')
        prev_pos = None
        
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1
            
            # Track movement and closest distance
            if prev_pos is not None:
                movement = np.sqrt((env.game.car.x - prev_pos[0])**2 + 
                                 (env.game.car.y - prev_pos[1])**2)
                episode_movement += movement
            
            distance_to_ball = np.sqrt((env.game.car.x - env.game.ball_x)**2 + 
                                     (env.game.car.y - env.game.ball_y)**2)
            closest_distance = min(closest_distance, distance_to_ball)
            
            prev_pos = (env.game.car.x, env.game.car.y)
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        episode_scores.append(info['score'])
        episode_lengths.append(episode_length)
        episode_movements.append(episode_movement)
        episode_closest_distances.append(closest_distance)
        
        print(f"Episode {episode + 1}:")
        print(f"  Score: {info['score']}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Movement: {episode_movement:.2f}")
        print(f"  Closest Distance: {closest_distance:.2f}")
        print(f"  Length: {episode_length}")
        print()
    
    env.close()
    
    # Print comprehensive statistics
    print("📊 Evaluation Results:")
    print("-" * 40)
    print(f"Average Score: {np.mean(episode_scores):.2f} ± {np.std(episode_scores):.2f}")
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Movement: {np.mean(episode_movements):.2f} ± {np.std(episode_movements):.2f}")
    print(f"Average Closest Distance: {np.mean(episode_closest_distances):.2f} ± {np.std(episode_closest_distances):.2f}")
    print(f"Average Length: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
    
    # Success analysis
    success_rate = sum(1 for s in episode_scores if s > 0) / len(episode_scores)
    close_attempts = sum(1 for d in episode_closest_distances if d < 2.0) / len(episode_closest_distances)
    
    print(f"\n🎯 Success Analysis:")
    print(f"Ball Collection Rate: {success_rate:.1%}")
    print(f"Close Attempts Rate: {close_attempts:.1%}")
    
    if success_rate > 0.7:
        print("🎉 EXCELLENT! AI is successfully collecting balls!")
    elif success_rate > 0.3:
        print("📈 GOOD! AI is improving significantly!")
    elif success_rate > 0.1:
        print("📊 FAIR! AI is making progress!")
    elif close_attempts > 0.5:
        print("🔍 PROMISING! AI is getting close to balls!")
    else:
        print("❌ AI still needs more training")
    
    return episode_rewards, episode_scores, episode_lengths, episode_movements


def continue_training(model_path, additional_timesteps=50000, n_envs=4, reward_type="ball_focused", save_path="models/"):
    """Continue training an existing model."""
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return None
    
    print(f"🔄 CONTINUING TRAINING from: {model_path}")
    print("=" * 50)
    
    model = SAC.load(model_path)
    print("Model loaded successfully!")
    
    print("Creating training environment...")
    env = create_training_environment(n_envs=n_envs, reward_type=reward_type)
    
    print("Creating evaluation environment...")
    eval_env = create_evaluation_environment(render_mode=None, reward_type=reward_type)
    
    # Set the environment for the model (handle different n_envs)
    try:
        model.set_env(env)
    except AssertionError:
        # If n_envs don't match, reload the model with the new environment
        print("Adjusting environment for model...")
        model = PPO.load(model_path, env=env)
    
    # Setup callbacks
    threshold = 2000.0 if reward_type == "ball_focused" else 200.0
    stop_callback = StopTrainingOnRewardThreshold(reward_threshold=threshold, verbose=1)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_path,
        log_path=save_path,
        eval_freq=15000,
        deterministic=True,
        render=False,
        callback_on_new_best=stop_callback
    )
    
    print(f"Continuing training for {additional_timesteps} more timesteps...")
    print(f"Using reward threshold: {threshold}")
    
    # Continue training
    model.learn(
        total_timesteps=additional_timesteps,
        callback=eval_callback,
        progress_bar=True,
        reset_num_timesteps=False  # Don't reset timestep counter
    )
    
    # Save the continued model
    continued_model_path = os.path.join(save_path, f"continued_{reward_type}_model")
    model.save(continued_model_path)
    print(f"Continued model saved to: {continued_model_path}")
    
    # Close environments
    env.close()
    eval_env.close()
    
    return model


def main():
    """Main function for consolidated training."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Consolidated AI Training for Car Ball Game')
    parser.add_argument('--mode', type=str, choices=['new', 'continue', 'eval'], 
                       default='new', help='Mode: new (train from scratch), continue (from existing), eval (evaluate)')
    parser.add_argument('--reward_type', type=str, choices=['ball_focused', 'standard'], 
                       default='ball_focused', help='Reward structure type')
    parser.add_argument('--timesteps', type=int, default=200000, help='Total training timesteps')
    parser.add_argument('--n_envs', type=int, default=4, help='Number of parallel environments')
    parser.add_argument('--model_path', type=str, default='models/ball_focused_model.zip', 
                       help='Path to existing model (for continue/eval modes)')
    parser.add_argument('--n_episodes', type=int, default=10, help='Number of episodes for evaluation')
    parser.add_argument('--no_render', action='store_true', help='Disable rendering during evaluation')
    
    args = parser.parse_args()
    
    if args.mode == 'eval':
        # Evaluation mode
        if not os.path.exists(args.model_path):
            print(f"Model not found at: {args.model_path}")
            print("Available models:")
            if os.path.exists("models/"):
                for file in os.listdir("models/"):
                    if file.endswith('.zip'):
                        print(f"  - models/{file}")
            return
        
        evaluate_model(args.model_path, args.n_episodes, not args.no_render, args.reward_type)
    
    elif args.mode == 'continue':
        # Continue training mode
        model = continue_training(
            model_path=args.model_path,
            additional_timesteps=args.timesteps,
            n_envs=args.n_envs,
            reward_type=args.reward_type,
            save_path="models/"
        )
        
        if model is not None:
            # Evaluate the continued model
            print("\n🔍 Evaluating continued model...")
            continued_model_path = f"models/continued_{args.reward_type}_model.zip"
            evaluate_model(continued_model_path, n_episodes=5, render=True, reward_type=args.reward_type)
    
    else:
        # New training mode
        model = train_agent(
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            reward_type=args.reward_type,
            save_path="models/"
        )
        
        # Evaluate the trained model
        print("\n🔍 Evaluating trained model...")
        model_path = f"models/{args.reward_type}_model.zip"
        evaluate_model(model_path, n_episodes=5, render=True, reward_type=args.reward_type)


if __name__ == "__main__":
    main()
