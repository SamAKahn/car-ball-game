#!/usr/bin/env python3
"""
Example script demonstrating how to use the modular Car Ball Game components.

This shows how you can create custom game configurations or extend the functionality.
"""

import matplotlib.pyplot as plt
from game import Game
from visualization import Visualizer

def create_custom_game():
    """Create a game with custom parameters"""
    game = Game()
    
    # Customize game parameters
    game.game_time = 60.0  # 60 seconds instead of 30
    game.ball_radius = 0.8  # Larger ball
    
    # Customize car parameters
    game.car.max_speed = 25.0  # Faster car
    game.car.acceleration = 3.0  # More responsive acceleration
    
    return game

def main():
    """Run a custom game configuration"""
    print("Running custom game configuration...")
    print("- 60 second timer")
    print("- Larger ball (radius 0.8)")
    print("- Faster car (max speed 25)")
    print("- More responsive acceleration")
    
    # Create custom game
    game = create_custom_game()
    
    # Create visualizer
    visualizer = Visualizer(game)
    
    # Run the game
    visualizer.run()

if __name__ == "__main__":
    main()
