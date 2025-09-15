# Car Ball Game - Step 1: Manual Car Control

A Python-based car simulation project with realistic physics and manual keyboard control.

## Project Overview

This is the first step of a three-phase car simulation project:
1. **Step 1**: Manual car control with realistic kinematics (current)
2. **Step 2**: Environment with randomly spawning targets (balls)
3. **Step 3**: AI agent training using Stable Baselines 3

## Features (Step 1)

### Car Kinematics
- Position: x, y coordinates
- Heading angle: theta (in radians)
- Velocity: v (units/second)

### Controls
- **W**: Accelerate
- **S**: Brake
- **A**: Turn left (up to 15° max steering)
- **D**: Turn right (up to 15° max steering)

### Physics Parameters
- Max Speed: 5 units/second
- Acceleration: 0.2
- Brake: 0.3
- Friction: 0.05
- Max Steering Angle: 15 degrees

### Visualization
- Real-time display using matplotlib
- Black square represents the car
- Blue arrow shows velocity direction
- Arena boundaries: ±40 units in x and y
- Live status display showing speed, position, and heading

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the simulation:
```bash
python car_simulation.py
```

**Important**: Click on the matplotlib window to focus it for keyboard input, then use W/A/S/D keys to control the car.

## Controls

- **W**: Accelerate forward
- **S**: Brake/reverse
- **A**: Turn left (steering)
- **D**: Turn right (steering)

You can combine keys (e.g., W+D to accelerate while turning right).

## Physics

The simulation uses realistic car kinematics:
- Acceleration and braking affect velocity
- Friction gradually reduces velocity
- Steering changes the heading angle
- Position updates based on velocity and heading
- Car is constrained within arena boundaries

## Next Steps

This simulation will be extended in future steps to include:
- Randomly spawning target balls
- Collision detection
- AI agent training with reinforcement learning
