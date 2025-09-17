import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Circle

class Visualizer:
    def __init__(self, game):
        """Initialize the visualizer with game reference"""
        self.game = game
        
        # Setup matplotlib
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.set_xlim(-45, 45)
        self.ax.set_ylim(-45, 45)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        
        # Draw arena boundaries
        self.ax.plot([-40, 40, 40, -40, -40], [-40, -40, 40, 40, -40], 'k-', linewidth=2)
        
        # Create car visualization
        self.setup_car_visualization()
        
        # Create ball visualization
        self.setup_ball_visualization()
        
        # Connect keyboard events
        self.fig.canvas.mpl_connect('key_press_event', self.game.on_key_press)
        self.fig.canvas.mpl_connect('key_release_event', self.game.on_key_release)
        
        # Set title
        self.fig.suptitle('Car Ball Game', fontsize=12)
    
    def setup_car_visualization(self):
        """Setup car body and wheel visualizations"""
        # Create a single car patch that includes body and wheels
        self.car_patch = Rectangle((0, 0), 3, 1.5, angle=0, 
                                  facecolor='black', edgecolor='red', linewidth=2)
        self.ax.add_patch(self.car_patch)
        
        # Add wheel indicators as small circles on the car body
        self.front_left_wheel = plt.Circle((0, 0), 0.1, facecolor='gray', edgecolor='black', linewidth=1)
        self.front_right_wheel = plt.Circle((0, 0), 0.1, facecolor='gray', edgecolor='black', linewidth=1)
        self.rear_left_wheel = plt.Circle((0, 0), 0.1, facecolor='gray', edgecolor='black', linewidth=1)
        self.rear_right_wheel = plt.Circle((0, 0), 0.1, facecolor='gray', edgecolor='black', linewidth=1)
        
        self.ax.add_patch(self.front_left_wheel)
        self.ax.add_patch(self.front_right_wheel)
        self.ax.add_patch(self.rear_left_wheel)
        self.ax.add_patch(self.rear_right_wheel)
    
    def setup_ball_visualization(self):
        """Setup ball visualization"""
        self.ball = plt.Circle((self.game.ball_x, self.game.ball_y), self.game.ball_radius, 
                              facecolor='red', edgecolor='darkred', linewidth=2)
        self.ax.add_patch(self.ball)
    
    def update_visualization(self, frame):
        """Update all visual elements for one frame"""
        # Update game state
        self.game.update()
        
        # Update car body position and rotation
        self.update_car_visualization()
        
        # Update ball position
        self.ball.center = (self.game.ball_x, self.game.ball_y)
        
        # Update title with game status
        self.update_title()
        
        return [self.car_patch, self.ball, self.front_left_wheel, self.front_right_wheel, 
                self.rear_left_wheel, self.rear_right_wheel]
    
    def update_car_visualization(self):
        """Update car body and wheel positions"""
        # Use the car's center as the reference point for both body and wheels
        car_center_x = self.game.car.x
        car_center_y = self.game.car.y
        
        # Car body dimensions
        car_length = 3.0
        car_width = 1.5
        
        # Calculate wheel positions in local coordinates relative to car center
        # Position wheels exactly at the corners of the rectangle
        
        # Front wheels (steering wheels) - positioned at front corners
        fl_local_x = car_length / 2  # Front of car
        fl_local_y = car_width / 2   # Left side
        fr_local_x = car_length / 2  # Front of car
        fr_local_y = -car_width / 2  # Right side
        
        # Rear wheels (fixed) - positioned at rear corners
        rl_local_x = -car_length / 2  # Rear of car
        rl_local_y = car_width / 2    # Left side
        rr_local_x = -car_length / 2  # Rear of car
        rr_local_y = -car_width / 2   # Right side
        
        # Transform to world coordinates
        cos_theta = np.cos(self.game.car.theta)
        sin_theta = np.sin(self.game.car.theta)

        # Apply rotation and translation for each wheel
        fl_world_x = car_center_x + fl_local_x * cos_theta - fl_local_y * sin_theta
        fl_world_y = car_center_y + fl_local_x * sin_theta + fl_local_y * cos_theta
        
        fr_world_x = car_center_x + fr_local_x * cos_theta - fr_local_y * sin_theta
        fr_world_y = car_center_y + fr_local_x * sin_theta + fr_local_y * cos_theta
        
        rl_world_x = car_center_x + rl_local_x * cos_theta - rl_local_y * sin_theta
        rl_world_y = car_center_y + rl_local_x * sin_theta + rl_local_y * cos_theta
        
        rr_world_x = car_center_x + rr_local_x * cos_theta - rr_local_y * sin_theta
        rr_world_y = car_center_y + rr_local_x * sin_theta + rr_local_y * cos_theta
        
        # Update wheel positions (they move with the car body)
        self.front_left_wheel.center = (fl_world_x, fl_world_y)
        self.front_right_wheel.center = (fr_world_x, fr_world_y)
        self.rear_left_wheel.center = (rl_world_x, rl_world_y)
        self.rear_right_wheel.center = (rr_world_x, rr_world_y)
        
        # Update the car body to use the same reference point as the wheels
        # Calculate the car body's bottom-left corner position using the same transformation
        # as the wheels, but for the bottom-left corner of the rectangle
        bl_local_x = -car_length / 2  # Bottom-left corner x
        bl_local_y = -car_width / 2   # Bottom-left corner y
        
        # Transform the bottom-left corner to world coordinates
        bl_world_x = car_center_x + bl_local_x * cos_theta - bl_local_y * sin_theta
        bl_world_y = car_center_y + bl_local_x * sin_theta + bl_local_y * cos_theta
        
        # Position the car body at its transformed bottom-left corner
        self.car_patch.set_x(bl_world_x)
        self.car_patch.set_y(bl_world_y)
        self.car_patch.angle = np.degrees(self.game.car.theta)
    
    def update_title(self):
        """Update the plot title with current game status"""
        if self.game.game_over:
            self.ax.set_title(f'GAME OVER! Final Score: {self.game.score} | Time: 0.0s', 
                            fontsize=14, color='red')
        else:
            self.ax.set_title(f'Car Ball Game | Score: {self.game.score} | Time: {self.game.game_time:.1f}s | Speed: {self.game.car.v:.1f}', 
                            fontsize=12)
    
    def run(self):
        """Run the visualization and game loop"""
        print("Starting Car Ball Game...")
        print("Game Rules:")
        print("  - Collect the red ball to score points!")
        print("  - You have 30 seconds to collect as many balls as possible")
        print("  - Each ball respawns at a random location when collected")
        print("Controls:")
        print("  ↑ - Gas (forward) / Brake (reverse)")
        print("  ↓ - Brake (forward) / Gas (reverse)") 
        print("  ← - Turn left")
        print("  → - Turn right")
        print("  Hold ↓ when stopped to go in reverse")
        print("Close the window to exit")
        
        # Create animation
        self.anim = animation.FuncAnimation(
            self.fig, self.update_visualization, interval=16, blit=False, 
            cache_frame_data=False
        )
        
        # Add close event handler
        def on_close(event):
            self.game.game_over = True
            print("\n🛑 Window closed - Game ended")
        
        self.fig.canvas.mpl_connect('close_event', on_close)
        
        # Try to focus the window (may not work on all platforms)
        try:
            self.fig.canvas.manager.window.raise_()
            self.fig.canvas.manager.window.focus_force()
        except AttributeError:
            # macOS doesn't have window attribute, just continue
            pass
        
        plt.show(block=True)
