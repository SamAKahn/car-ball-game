"""
Car Ball Game Package

A 2D car simulation game with ball collection mechanics.
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

from .car import Car
from .game import Game
from .visualization import Visualizer

__all__ = ['Car', 'Game', 'Visualizer']
