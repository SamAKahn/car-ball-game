#!/usr/bin/env python3
"""
Test script to verify visualization works
"""

import matplotlib
print(f"Current matplotlib backend: {matplotlib.get_backend()}")

# Try different backends
backends_to_try = ['Qt5Agg', 'TkAgg', 'MacOSX', 'WebAgg']

for backend in backends_to_try:
    try:
        matplotlib.use(backend)
        print(f"Successfully set backend to: {backend}")
        break
    except ImportError as e:
        print(f"Failed to set backend {backend}: {e}")

import matplotlib.pyplot as plt
import numpy as np

# Test basic plotting
fig, ax = plt.subplots(figsize=(8, 6))
x = np.linspace(0, 10, 100)
y = np.sin(x)
ax.plot(x, y)
ax.set_title("Test Plot - If you see this window, visualization works!")
ax.set_xlabel("X")
ax.set_ylabel("Y")

print("Showing test plot...")
print("If a window appears, visualization is working!")
print("Close the window to continue...")

plt.show(block=True)
print("Test completed!")
