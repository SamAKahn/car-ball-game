from setuptools import setup, find_packages

setup(
    name="car-ball-game",
    version="1.0.0",
    description="A Python-based car simulation game with ball collection mechanics",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "matplotlib>=3.5.0",
    ],
    entry_points={
        "console_scripts": [
            "car-ball-game=car_ball_game.main:main",
        ],
    },
    python_requires=">=3.7",
)
