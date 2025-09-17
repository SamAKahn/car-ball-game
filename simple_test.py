
#!/usr/bin/env python3
"""
Simple test to see if matplotlib works
"""

import matplotlib
matplotlib.use('MacOSX')
import matplotlib.pyplot as plt
import numpy as np

print("Creating simple plot...")

# Create a simple plot
fig, ax = plt.subplots(figsize=(8, 6))
x = np.linspace(0, 10, 100)
y = np.sin(x)
ax.plot(x, y, 'b-', linewidth=2)
ax.set_title("Simple Test Plot")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.grid(True)

print("Showing plot...")
print("If you see a window, matplotlib is working!")

# Try different ways to show the plot
plt.ion()
plt.show(block=False)
plt.pause(0.1)

print("Plot should be visible now!")
print("Press Enter to continue...")
input()

plt.close()
print("Test completed!")
