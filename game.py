import random
import numpy as np
from car import Car

class Game:
    def __init__(self):
        """Initialize the game with car, ball, and game state"""
        self.car = Car()
        self.dt = 0.016  # ~60 FPS
        
        # Game state
        self.game_time = 30.0  # 30 seconds countdown
        self.score = 0
        self.game_over = False
        self.game_started = False
        
        # Ball properties
        self.ball_radius = 1.0  # Doubled from 0.5 to 1.0
        self.ball_x = 0
        self.ball_y = 0
        self.spawn_ball()
        
        # Control state
        self.keys_pressed = {
            'up': False,    # Accelerate
            'down': False,  # Brake
            'left': False,  # Turn left
            'right': False  # Turn right
        }
    
    def spawn_ball(self):
        """Spawn ball at random location within arena"""
        # Spawn ball within arena boundaries (with margin for ball radius)
        margin = self.ball_radius + 2
        self.ball_x = random.uniform(-self.car.arena_size + margin, self.car.arena_size - margin)
        self.ball_y = random.uniform(-self.car.arena_size + margin, self.car.arena_size - margin)
    
    def check_collision(self):
        """Check if car collides with ball"""
        # Calculate distance between car center and ball center
        dx = self.car.x - self.ball_x
        dy = self.car.y - self.ball_y
        distance = np.sqrt(dx*dx + dy*dy)
        
        # Collision if distance is less than sum of radii
        return distance < (self.car.car_radius + self.ball_radius)
    
    def update(self):
        """Update game state for one frame (manual mode)"""
        # Start game on first frame
        if not self.game_started:
            self.game_started = True
        
        # Update game timer
        if not self.game_over:
            self.game_time -= self.dt
            if self.game_time <= 0:
                self.game_time = 0
                self.game_over = True
        
        # Get control inputs
        acceleration, steering = self.get_control_inputs()
        
        # Update car physics
        self.car.update(self.dt, acceleration, steering)
        
        # Update game state
        self.update_game_state()
    
    def update_game_state(self):
        """Update game state (ball collision, scoring, etc.) - used by both manual and AI modes"""
        # Check for collision with ball
        if not self.game_over and self.check_collision():
            self.score += 1
            self.spawn_ball()
            print(f"Ball collected! Score: {self.score}")
    
    def get_control_inputs(self):
        """Get current control inputs based on pressed keys"""
        acceleration = 0
        steering = 0
        
        if self.keys_pressed['up']:
            acceleration = 1
        if self.keys_pressed['down']:
            acceleration = -1
        if self.keys_pressed['left']:
            steering = -1
        if self.keys_pressed['right']:
            steering = 1
            
        return acceleration, steering
    
    def on_key_press(self, event):
        """Handle key press events"""
        if event.key == 'up':
            self.keys_pressed['up'] = True
            print("Up pressed - Gas (forward) / Brake (reverse)")
        elif event.key == 'down':
            self.keys_pressed['down'] = True
            print("Down pressed - Brake (forward) / Gas (reverse)")
        elif event.key == 'left':
            self.keys_pressed['left'] = True
            print("Left pressed - Turning left")
        elif event.key == 'right':
            self.keys_pressed['right'] = True
            print("Right pressed - Turning right")
    
    def on_key_release(self, event):
        """Handle key release events"""
        if event.key == 'up':
            self.keys_pressed['up'] = False
        elif event.key == 'down':
            self.keys_pressed['down'] = False
        elif event.key == 'left':
            self.keys_pressed['left'] = False
        elif event.key == 'right':
            self.keys_pressed['right'] = False
    
    def reset_game(self):
        """Reset the game to initial state"""
        self.car = Car()
        self.game_time = 30.0
        self.score = 0
        self.game_over = False
        self.game_started = False
        self.spawn_ball()
        self.keys_pressed = {
            'up': False,
            'down': False,
            'left': False,
            'right': False
        }
