"""
Car Ball Game Environment for Gymnasium/Stable Baselines3
This module provides a Gymnasium-compatible environment wrapper for the car ball game.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Any, Optional
import matplotlib
try:
    matplotlib.use('MacOSX')  # Try MacOSX first (works on macOS)
except ImportError:
    try:
        matplotlib.use('Qt5Agg')  # Try Qt5Agg
    except ImportError:
        try:
            matplotlib.use('TkAgg')  # Fall back to TkAgg
        except ImportError:
            matplotlib.use('Agg')  # Fall back to non-interactive
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import matplotlib.animation as animation

from car import Car
from game import Game


class CarBallEnv(gym.Env):
    """
    Gymnasium environment wrapper for the Car Ball Game.
    
    Observation Space:
        - Car position (x, y) - normalized to [-1, 1]
        - Car velocity (v) - normalized to [-1, 1] 
        - Car orientation (theta) - normalized to [-1, 1]
        - Ball position (x, y) - normalized to [-1, 1]
        - Distance to ball - normalized to [0, 1]
        - Car angular velocity (omega) - normalized to [-1, 1]
    
    Action Space:
        - Steering angle: continuous [-1, 1] -> maps to [-16, 16] degrees
        - Acceleration: continuous [0, 1] -> maps to [0, 2] m/s²
        - Brake: continuous [0, 1] -> maps to [0, 1.5] m/s²
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}
    
    def __init__(self, render_mode: Optional[str] = None, max_episode_steps: int = 18000):
        super().__init__()
        
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.current_step = 0
        
        # Initialize the game
        self.game = Game()
        
        # Define observation space (16D vector - improved for better learning)
        # [car_x, car_y, car_v, car_theta, ball_x, ball_y, distance_to_ball, car_omega,
        #  relative_ball_x, relative_ball_y, ball_direction, velocity_toward_ball,
        #  wall_distances, time_remaining, prev_distance, prev_velocity]
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.0, -1.0,
                         -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                          1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Define action space (3D vector: [steering, acceleration, brake])
        # acceleration: -1 to 1 (negative = reverse, positive = forward)
        # brake: 0 to 1 (braking force)
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Normalization constants
        self.arena_size = 40.0  # Half-width of arena
        self.max_velocity = 10.0  # Maximum expected velocity
        self.max_distance = np.sqrt(2) * self.arena_size  # Maximum possible distance
        self.max_angular_velocity = 2.0  # Maximum expected angular velocity
        
        # Rendering setup
        self.fig = None
        self.ax = None
        self.car_patch = None
        self.ball_patch = None
        self.front_left_wheel = None
        self.front_right_wheel = None
        self.rear_left_wheel = None
        self.rear_right_wheel = None
        
        # Episode tracking
        self.episode_reward = 0.0
        self.episode_length = 0
        self.episode_scores = []
        self.car_path = []
        
    def _normalize_observation(self) -> np.ndarray:
        """Convert game state to normalized observation vector with improved features."""
        # Get current game state
        car_x = self.game.car.x
        car_y = self.game.car.y
        car_v = self.game.car.v
        car_theta = self.game.car.theta
        ball_x = self.game.ball_x
        ball_y = self.game.ball_y
        
        # Calculate distance to ball
        distance_to_ball = np.sqrt((car_x - ball_x)**2 + (car_y - ball_y)**2)
        
        # Get angular velocity (approximate from previous theta)
        if hasattr(self, '_prev_theta'):
            dt = 1.0 / 60.0  # Assuming 60 FPS
            car_omega = (car_theta - self._prev_theta) / dt
        else:
            car_omega = 0.0
        self._prev_theta = car_theta
        
        # NEW: Calculate relative ball position (from car's perspective)
        relative_ball_x = (ball_x - car_x) / self.arena_size
        relative_ball_y = (ball_y - car_y) / self.arena_size
        
        # NEW: Calculate direction to ball (normalized angle)
        ball_direction = np.arctan2(ball_y - car_y, ball_x - car_x)
        ball_direction_norm = ball_direction / np.pi  # Normalize to [-1, 1]
        
        # NEW: Calculate velocity component toward ball
        velocity_x = car_v * np.cos(car_theta)
        velocity_y = car_v * np.sin(car_theta)
        velocity_toward_ball = (velocity_x * np.cos(ball_direction) + 
                               velocity_y * np.sin(ball_direction))
        velocity_toward_ball_norm = np.clip(velocity_toward_ball / self.max_velocity, -1, 1)
        
        # NEW: Calculate distances to walls
        wall_distances = np.array([
            (self.arena_size - car_x) / self.arena_size,  # Distance to right wall
            (car_x + self.arena_size) / self.arena_size,  # Distance to left wall
            (self.arena_size - car_y) / self.arena_size,  # Distance to top wall
            (car_y + self.arena_size) / self.arena_size   # Distance to bottom wall
        ])
        wall_distance_norm = np.min(wall_distances)  # Closest wall distance
        
        # NEW: Time remaining (normalized)
        time_remaining = self.game.game_time / 30.0  # Normalize to [0, 1]
        
        # NEW: Previous distance and velocity for trend analysis
        prev_distance = getattr(self, '_prev_distance', None)
        prev_velocity = getattr(self, '_prev_velocity', None)
        
        if prev_distance is not None:
            prev_distance = prev_distance / self.max_distance
        else:
            prev_distance = distance_to_ball / self.max_distance
            
        if prev_velocity is not None:
            prev_velocity = prev_velocity / self.max_velocity
        else:
            prev_velocity = car_v / self.max_velocity
            
        self._prev_distance = distance_to_ball
        self._prev_velocity = car_v
        
        # Build comprehensive observation vector
        obs = np.array([
            # Original 8 dimensions
            car_x / self.arena_size,  # Car X position
            car_y / self.arena_size,  # Car Y position
            np.clip(car_v / self.max_velocity, -1, 1),  # Car velocity
            np.clip(car_theta / np.pi, -1, 1),  # Car heading
            ball_x / self.arena_size,  # Ball X position
            ball_y / self.arena_size,  # Ball Y position
            np.clip(distance_to_ball / self.max_distance, 0, 1),  # Distance to ball
            np.clip(car_omega / self.max_angular_velocity, -1, 1),  # Angular velocity
            
            # NEW: 8 additional dimensions for better learning
            np.clip(relative_ball_x, -1, 1),  # Relative ball X position
            np.clip(relative_ball_y, -1, 1),  # Relative ball Y position
            np.clip(ball_direction_norm, -1, 1),  # Direction to ball
            velocity_toward_ball_norm,  # Velocity toward ball
            wall_distance_norm,  # Distance to closest wall
            time_remaining,  # Time remaining
            np.clip(prev_distance, 0, 1),  # Previous distance to ball
            np.clip(prev_velocity, -1, 1)  # Previous velocity
        ], dtype=np.float32)
        
        return obs
    
    def _denormalize_action(self, action: np.ndarray) -> Tuple[float, float, float]:
        """Convert normalized action to game controls."""
        steering = action[0] * 16.0  # Map [-1, 1] to [-16, 16] degrees
        acceleration = action[1] * 2.0  # Map [-1, 1] to [-2, 2] m/s² (negative = reverse)
        brake = action[2] * 1.5  # Map [0, 1] to [0, 1.5] m/s²
        
        return steering, acceleration, brake
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        # Reset the game
        self.game = Game()
        self.current_step = 0
        self.episode_reward = 0.0
        self.episode_length = 0
        self.car_path = []
        self._prev_theta = self.game.car.theta
        
        # Get initial observation
        observation = self._normalize_observation()
        info = {"score": self.game.score, "time": self.game.game_time}
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        # Denormalize action
        steering, acceleration, brake = self._denormalize_action(action)
        
        # Apply action to car directly
        steering_input = steering / 16.0  # Convert to [-1, 1] range
        acceleration_input = acceleration
        brake_input = brake
        
        # Update car physics
        self.game.car.update(self.game.dt, acceleration_input, steering_input, brake_input)
        
        # Update game timer
        if not self.game.game_over:
            self.game.game_time -= self.game.dt
            if self.game.game_time <= 0:
                self.game.game_time = 0
                self.game.game_over = True
        
        # Update game state (for ball collision, scoring, etc.)
        self.game.update_game_state()
        self.current_step += 1
        self.episode_length += 1
        
        # Track car path
        self.car_path.append((self.game.car.x, self.game.car.y))
        
        # Calculate reward
        reward = self._calculate_reward()
        self.episode_reward += reward
        
        # Check termination conditions
        terminated = self.game.game_over or self.current_step >= self.max_episode_steps
        truncated = False  # We don't use truncation in this environment
        
        # Get observation
        observation = self._normalize_observation()
        
        # Prepare info
        info = {
            "score": self.game.score,
            "time": self.game.game_time,
            "car_position": (self.game.car.x, self.game.car.y),
            "ball_position": (self.game.ball_x, self.game.ball_y),
            "velocity": self.game.car.v,
            "episode_reward": self.episode_reward,
            "episode_length": self.episode_length
        }
        
        if terminated:
            self.episode_scores.append(self.game.score)
        
        return observation, reward, terminated, truncated, info
    
    def _calculate_reward(self) -> float:
        """Calculate reward for current state."""
        reward = 0.0
        
        # Distance-based reward (closer to ball = higher reward)
        distance_to_ball = np.sqrt((self.game.car.x - self.game.ball_x)**2 + 
                                 (self.game.car.y - self.game.ball_y)**2)
        max_distance = self.max_distance
        
        # Stronger distance reward with exponential decay
        distance_reward = np.exp(-distance_to_ball / 10.0)  # Exponential reward for being close
        reward += distance_reward * 2.0  # Increased weight
        
        # Progress reward (getting closer to ball)
        if hasattr(self, '_prev_distance'):
            distance_improvement = self._prev_distance - distance_to_ball
            reward += distance_improvement * 5.0  # Reward for getting closer
        self._prev_distance = distance_to_ball
        
        # Ball collection reward (much higher)
        if hasattr(self, '_prev_score'):
            if self.game.score > self._prev_score:
                reward += 50.0  # Much bigger reward for collecting ball
        self._prev_score = self.game.score
        
        # Speed bonus (encourage movement, but not too fast)
        speed = abs(self.game.car.v)
        if 0.5 < speed < 3.0:  # Optimal speed range
            reward += 0.1
        elif speed > 5.0:  # Too fast penalty
            reward -= 0.05
        
        # Time penalty (encourage quick completion)
        reward -= 0.01
        
        # Boundary penalty (stay within arena)
        if abs(self.game.car.x) > self.arena_size or abs(self.game.car.y) > self.arena_size:
            reward -= 5.0  # Stronger penalty for going out of bounds
        
        # Bonus for staying in center area (more balls spawn there)
        center_distance = np.sqrt(self.game.car.x**2 + self.game.car.y**2)
        if center_distance < 20:  # Within center area
            reward += 0.05
        
        return reward
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            self._render_human()
        elif self.render_mode == "rgb_array":
            return self._render_rgb_array()
    
    def _render_human(self):
        """Render for human viewing."""
        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(10, 10))
            self.ax.set_xlim(-45, 45)
            self.ax.set_ylim(-45, 45)
            self.ax.set_aspect('equal')
            self.ax.grid(True, alpha=0.3)
            
            # Draw arena boundaries
            self.ax.plot([-40, 40, 40, -40, -40], [-40, -40, 40, 40, -40], 'k-', linewidth=2)
            
            # Create car visualization
            self.car_patch = Rectangle((0, 0), 3, 1.5, angle=0, 
                                      facecolor='black', edgecolor='red', linewidth=2)
            self.ax.add_patch(self.car_patch)
            
            # Add wheel indicators
            self.front_left_wheel = plt.Circle((0, 0), 0.1, facecolor='gray', edgecolor='black', linewidth=1)
            self.front_right_wheel = plt.Circle((0, 0), 0.1, facecolor='gray', edgecolor='black', linewidth=1)
            self.rear_left_wheel = plt.Circle((0, 0), 0.1, facecolor='gray', edgecolor='black', linewidth=1)
            self.rear_right_wheel = plt.Circle((0, 0), 0.1, facecolor='gray', edgecolor='black', linewidth=1)
            
            self.ax.add_patch(self.front_left_wheel)
            self.ax.add_patch(self.front_right_wheel)
            self.ax.add_patch(self.rear_left_wheel)
            self.ax.add_patch(self.rear_right_wheel)
            
            # Create ball visualization
            self.ball_patch = plt.Circle((self.game.ball_x, self.game.ball_y), self.game.ball_radius, 
                                        facecolor='red', edgecolor='darkred', linewidth=2)
            self.ax.add_patch(self.ball_patch)
            
            plt.title('Car Ball Game - AI Training')
            plt.ion()
            plt.show(block=False)
            
            # Add close event handler
            def on_close(event):
                self.game.game_over = True
                print("\n🛑 Window closed - Game ended")
            
            self.fig.canvas.mpl_connect('close_event', on_close)
            plt.pause(0.01)  # Brief pause for initialization
        
        # Update car position and rotation
        self._update_car_visualization()
        
        # Update ball position
        self.ball_patch.center = (self.game.ball_x, self.game.ball_y)
        
        # Update title with current info
        self.ax.set_title(f'AI Training | Score: {self.game.score} | Time: {self.game.game_time:.1f}s | Reward: {self.episode_reward:.2f}')
        
        plt.draw()
        plt.pause(0.01)
    
    def _update_car_visualization(self):
        """Update car body and wheel positions (same logic as visualization.py)."""
        car_center_x = self.game.car.x
        car_center_y = self.game.car.y
        
        car_length = 3.0
        car_width = 1.5
        
        # Calculate wheel positions
        fl_local_x = car_length / 2
        fl_local_y = car_width / 2
        fr_local_x = car_length / 2
        fr_local_y = -car_width / 2
        rl_local_x = -car_length / 2
        rl_local_y = car_width / 2
        rr_local_x = -car_length / 2
        rr_local_y = -car_width / 2
        
        # Transform to world coordinates
        cos_theta = np.cos(self.game.car.theta)
        sin_theta = np.sin(self.game.car.theta)
        
        # Update wheel positions
        fl_world_x = car_center_x + fl_local_x * cos_theta - fl_local_y * sin_theta
        fl_world_y = car_center_y + fl_local_x * sin_theta + fl_local_y * cos_theta
        fr_world_x = car_center_x + fr_local_x * cos_theta - fr_local_y * sin_theta
        fr_world_y = car_center_y + fr_local_x * sin_theta + fr_local_y * cos_theta
        rl_world_x = car_center_x + rl_local_x * cos_theta - rl_local_y * sin_theta
        rl_world_y = car_center_y + rl_local_x * sin_theta + rl_local_y * cos_theta
        rr_world_x = car_center_x + rr_local_x * cos_theta - rr_local_y * sin_theta
        rr_world_y = car_center_y + rr_local_x * sin_theta + rr_local_y * cos_theta
        
        self.front_left_wheel.center = (fl_world_x, fl_world_y)
        self.front_right_wheel.center = (fr_world_x, fr_world_y)
        self.rear_left_wheel.center = (rl_world_x, rl_world_y)
        self.rear_right_wheel.center = (rr_world_x, rr_world_y)
        
        # Update car body
        bl_local_x = -car_length / 2
        bl_local_y = -car_width / 2
        bl_world_x = car_center_x + bl_local_x * cos_theta - bl_local_y * sin_theta
        bl_world_y = car_center_y + bl_local_x * sin_theta + bl_local_y * cos_theta
        
        self.car_patch.set_x(bl_world_x)
        self.car_patch.set_y(bl_world_y)
        self.car_patch.angle = np.degrees(self.game.car.theta)
    
    def _render_rgb_array(self):
        """Render as RGB array for video recording."""
        # This would return an RGB array for video recording
        # For now, return None as we focus on human rendering
        return None
    
    def close(self):
        """Clean up resources."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
    
    def get_episode_stats(self) -> Dict[str, Any]:
        """Get statistics for the current episode."""
        return {
            "episode_reward": self.episode_reward,
            "episode_length": self.episode_length,
            "final_score": self.game.score,
            "car_path": self.car_path.copy()
        }
