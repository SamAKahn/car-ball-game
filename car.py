import numpy as np

class Car:
    def __init__(self):
        """Initialize the car with physics parameters"""
        # Position and orientation
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0  # Heading angle in radians
        self.v = 0.0  # Velocity
        self.omega = 0.0  # Angular velocity
        
        # Physics parameters
        self.max_speed = 25.0  # Increased from 20 to 25 to take advantage of faster acceleration
        self.acceleration = 4  # Increased from 2 to 4 for faster acceleration
        self.brake = 3.0  # Increased from 1.5 to 3.0 for faster braking (2x stronger)
        self.friction = 0.05
        self.max_steering_angle = np.radians(20)  # Increased from 16 to 20 degrees for even sharper turns
        
        # Arena boundaries
        self.arena_size = 40
        
        # Car dimensions for collision detection
        self.wheelbase = 3.0
        self.car_radius = 1.5  # Approximate car radius for collision detection
    
    def update(self, dt, acceleration_input=0, steering_input=0, brake_input=0):
        """Update car physics for one time step"""
        # Store inputs for reward calculation
        self.acceleration_input = acceleration_input
        self.steering_input = steering_input
        self.brake_input = brake_input
        
        # Apply acceleration/braking
        if acceleration_input > 0:
            # Gas pedal - accelerate forward or slow down reverse
            if self.v >= 0:
                self.v += self.acceleration * dt
            else:
                # Slowing down reverse motion
                self.v += self.acceleration * dt
        elif acceleration_input < 0:
            # Brake pedal - brake forward or accelerate reverse
            if self.v > 0:
                # Braking forward motion
                self.v -= self.brake * dt
            else:
                # Accelerating in reverse
                self.v -= self.brake * dt
        
        # Apply friction
        if abs(self.v) > 0.01:
            self.v -= np.sign(self.v) * self.friction * dt
        else:
            self.v = 0
        
        # Limit speed
        self.v = np.clip(self.v, -self.max_speed, self.max_speed)
        
        # Apply steering (front-wheel steering)
        if abs(self.v) > 0.01:  # Only steer when moving
            # Calculate turning radius and angular velocity
            if abs(steering_input) > 0.01:
                # Calculate steering angle
                steering_angle = steering_input * self.max_steering_angle
                # Reverse steering direction when going backwards
                if self.v < 0:
                    steering_angle = -steering_angle
                
                turning_radius = self.wheelbase / np.tan(abs(steering_angle))
                self.omega = -(self.v / turning_radius) * np.sign(steering_angle)
                
                # Apply angular velocity
                self.theta += self.omega * dt
            else:
                # No steering input
                self.omega = 0.0
        
        # Update position
        self.x += self.v * np.cos(self.theta) * dt
        self.y += self.v * np.sin(self.theta) * dt
        
        # Boundary collision detection
        if self.x < -self.arena_size:
            self.x = -self.arena_size
            self.v = 0
        elif self.x > self.arena_size:
            self.x = self.arena_size
            self.v = 0
        elif self.y < -self.arena_size:
            self.y = -self.arena_size
            self.v = 0
        elif self.y > self.arena_size:
            self.y = self.arena_size
            self.v = 0
