#!/usr/bin/env python3
"""
Car Ball Game - Main Entry Point

A 2D car simulation game where the player controls a car to collect balls
within a time limit. Built with Python, matplotlib, and numpy.

Author: AI Assistant
"""

import matplotlib.pyplot as plt
from game import Game
from visualization import Visualizer

# Set interactive backend for better keyboard handling
plt.ion()

def main():
    """Main function to run the car ball game"""
    # Initialize game
    game = Game()
    
    # Initialize visualizer
    visualizer = Visualizer(game)
    
    # Run the game
    visualizer.run()

if __name__ == "__main__":
    main()
