import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
import time

class Car:
    def __init__(self, x=0, y=0, theta=0, v=0):
        """
        Initialize car with position, heading, and velocity
        
        Args:
            x (float): Initial x position
            y (float): Initial y position  
            theta (float): Initial heading angle in radians
            v (float): Initial velocity
        """
        # Position and orientation
        self.x = x
        self.y = y
        self.theta = theta  # heading angle in radians
        
        # Velocity
        self.v = v
        
        # Physics parameters
        self.max_speed = 5.0
        self.acceleration = 0.2
        self.brake = 0.3
        self.friction = 0.05
        self.max_steering_angle = np.radians(15)  # 15 degrees in radians
        
        # Arena boundaries
        self.arena_size = 40
        
    def update(self, dt, acceleration_input=0, steering_input=0):
        """
        Update car physics based on inputs
        
        Args:
            dt (float): Time step
            acceleration_input (float): Acceleration input (-1 to 1, where 1 is full throttle, -1 is full brake)
            steering_input (float): Steering input (-1 to 1, where -1 is left, 1 is right)
        """
        # Apply steering (change heading)
        steering_angle = steering_input * self.max_steering_angle
        self.theta += steering_angle
        
        # Normalize angle to [-pi, pi]
        self.theta = np.arctan2(np.sin(self.theta), np.cos(self.theta))
        
        # Apply acceleration/brake
        if acceleration_input > 0:
            # Accelerate
            self.v += acceleration_input * self.acceleration * dt
        elif acceleration_input < 0:
            # Brake
            self.v += acceleration_input * self.brake * dt
        
        # Apply friction
        self.v -= self.friction * self.v * dt
        
        # Limit velocity to max speed
        self.v = np.clip(self.v, 0, self.max_speed)
        
        # Update position based on velocity and heading
        self.x += self.v * np.cos(self.theta) * dt
        self.y += self.v * np.sin(self.theta) * dt
        
        # Keep car within arena boundaries
        self.x = np.clip(self.x, -self.arena_size, self.arena_size)
        self.y = np.clip(self.y, -self.arena_size, self.arena_size)
        
        # If hitting boundary, stop forward motion
        if abs(self.x) >= self.arena_size or abs(self.y) >= self.arena_size:
            self.v = 0

class CarSimulation:
    def __init__(self):
        """Initialize the car simulation"""
        self.car = Car()
        self.dt = 0.016  # ~60 FPS
        
        # Control state
        self.keys_pressed = {
            'w': False,  # Accelerate
            's': False,  # Brake
            'a': False,  # Turn left
            'd': False   # Turn right
        }
        
        # Setup matplotlib
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.set_xlim(-45, 45)
        self.ax.set_ylim(-45, 45)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_title('Car Simulation - Manual Control (W/A/S/D)')
        
        # Draw arena boundaries
        arena = Rectangle((-40, -40), 80, 80, linewidth=2, 
                         edgecolor='black', facecolor='none')
        self.ax.add_patch(arena)
        
        # Car representation
        self.car_patch = Rectangle((0, 0), 2, 1, angle=0, 
                                  facecolor='black', edgecolor='red', linewidth=2)
        self.ax.add_patch(self.car_patch)
        
        # Velocity vector
        self.velocity_arrow = self.ax.arrow(0, 0, 0, 0, head_width=1, 
                                          head_length=1, fc='blue', ec='blue', alpha=0.7)
        
        # Connect keyboard events
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        self.fig.canvas.mpl_connect('key_release_event', self.on_key_release)
        
        # Make sure the figure can receive keyboard input
        self.fig.canvas.set_window_title('Car Simulation - Click to focus for keyboard input')
        
    def on_key_press(self, event):
        """Handle key press events"""
        if event.key == 'w':
            self.keys_pressed['w'] = True
        elif event.key == 's':
            self.keys_pressed['s'] = True
        elif event.key == 'a':
            self.keys_pressed['a'] = True
        elif event.key == 'd':
            self.keys_pressed['d'] = True
    
    def on_key_release(self, event):
        """Handle key release events"""
        if event.key == 'w':
            self.keys_pressed['w'] = False
        elif event.key == 's':
            self.keys_pressed['s'] = False
        elif event.key == 'a':
            self.keys_pressed['a'] = False
        elif event.key == 'd':
            self.keys_pressed['d'] = False
    
    def get_control_inputs(self):
        """Get control inputs based on pressed keys"""
        acceleration = 0
        steering = 0
        
        if self.keys_pressed['w']:
            acceleration = 1
        if self.keys_pressed['s']:
            acceleration = -1
        if self.keys_pressed['a']:
            steering = -1
        if self.keys_pressed['d']:
            steering = 1
            
        return acceleration, steering
    
    def update_simulation(self, frame):
        """Update simulation for one frame"""
        # Get control inputs
        acceleration, steering = self.get_control_inputs()
        
        # Update car physics
        self.car.update(self.dt, acceleration, steering)
        
        # Update car visualization
        self.car_patch.set_x(self.car.x - 1)  # Center the car
        self.car_patch.set_y(self.car.y - 0.5)
        self.car_patch.angle = np.degrees(self.car.theta)
        
        # Update velocity vector
        self.velocity_arrow.remove()
        if self.car.v > 0.1:  # Only show arrow if moving
            self.velocity_arrow = self.ax.arrow(
                self.car.x, self.car.y,
                self.car.v * np.cos(self.car.theta) * 2,
                self.car.v * np.sin(self.car.theta) * 2,
                head_width=1, head_length=1, fc='blue', ec='blue', alpha=0.7
            )
        
        # Update title with current status
        self.ax.set_title(f'Car Simulation - Speed: {self.car.v:.2f} | Position: ({self.car.x:.1f}, {self.car.y:.1f}) | Heading: {np.degrees(self.car.theta):.1f}°')
        
        return self.car_patch, self.velocity_arrow
    
    def run(self):
        """Run the simulation"""
        print("Starting Car Simulation...")
        print("Controls:")
        print("  W - Accelerate")
        print("  S - Brake") 
        print("  A - Turn left")
        print("  D - Turn right")
        print("Click on the window to focus for keyboard input")
        print("Close the window to exit")
        
        # Create animation
        self.anim = animation.FuncAnimation(
            self.fig, self.update_simulation, interval=16, blit=False
        )
        
        plt.show()

def main():
    """Main function to run the car simulation"""
    simulation = CarSimulation()
    simulation.run()

if __name__ == "__main__":
    main()
