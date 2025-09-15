# Car Ball Game

A 2D car simulation game built with Python and matplotlib. Control a car to collect balls within a time limit!

## Features

### Car Physics
- Realistic car kinematics with position, heading, and velocity
- Front-wheel steering with rear-wheel drive
- Acceleration, braking, and friction simulation
- Reverse gear functionality
- Boundary collision detection

### Game Mechanics
- 30-second countdown timer
- Score tracking system
- Random ball spawning
- Collision detection between car and ball
- Real-time game state updates

### Controls
- **↑** - Gas (forward) / Brake (reverse)
- **↓** - Brake (forward) / Gas (reverse)
- **←** - Turn left
- **→** - Turn right
- Hold **↓** when stopped to go in reverse

### Physics Parameters
- Max Speed: 20 units/second (both forward and reverse)
- Acceleration: 2.0 (increased for faster acceleration)
- Brake: 1.5 (increased for faster deceleration)
- Friction: 0.05
- Max Steering Angle: 16 degrees (increased for sharper turns)
- Wheelbase: 3.0 units (front-wheel steering)

### Visualization
- Real-time display using matplotlib
- Black square represents the car
- Red circle represents the collectible ball
- Arena boundaries (40x40 units)
- Real-time score and timer display

## How to Run

### Option 1: Quick Install (Recommended)
1. **Download or clone the project**
2. **Run the installer:**
   ```bash
   python install.py
   ```
3. **Follow the on-screen instructions**

### Option 2: Manual Installation
1. **Clone or download the project**
2. **Create a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the game:**
   ```bash
   python3 main.py
   ```

### Option 3: Install as Package
```bash
pip install -e .
car-ball-game  # Run the game
```

## Requirements

- Python 3.7+
- numpy >= 1.21.0
- matplotlib >= 3.5.0

## Project Structure

```
car_ball_game/
├── main.py              # Main entry point
├── car.py               # Car physics and kinematics
├── game.py              # Game logic and state management
├── visualization.py     # Matplotlib visualization and rendering
├── __init__.py          # Package initialization
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Modular Architecture

The project is now structured with clear separation of concerns:

- **`car.py`**: Contains the `Car` class with all physics and kinematics logic
- **`game.py`**: Contains the `Game` class with game state, scoring, and collision detection
- **`visualization.py`**: Contains the `Visualizer` class with all matplotlib rendering logic
- **`main.py`**: Entry point that initializes and runs the game

This modular structure makes the code:
- **More maintainable**: Each file has a single responsibility
- **Easier to extend**: New features can be added to specific modules
- **Better organized**: Clear separation between physics, game logic, and visualization
- **More testable**: Individual components can be tested in isolation

## Game Rules

1. **Objective**: Collect as many red balls as possible in 30 seconds
2. **Scoring**: Each ball collected = +1 point
3. **Ball Respawn**: Ball immediately respawns at new random location when collected
4. **End Condition**: Game ends when timer reaches 0
5. **Controls**: Use arrow keys to drive the car

## Future Enhancements

This is Step 2 of a 3-step project:
- ✅ **Step 1**: Manual car control with realistic physics
- ✅ **Step 2**: Interactive game with ball collection (current)
- 🔄 **Step 3**: AI agent training with Stable Baselines 3

## Technical Details

- **Physics Engine**: Custom kinematics simulation
- **Collision Detection**: Distance-based circle collision
- **Animation**: matplotlib FuncAnimation for real-time updates
- **Input Handling**: matplotlib keyboard event system
- **Platform Support**: Cross-platform (Windows, macOS, Linux)
- **Architecture**: Modular design with separated concerns