import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import splrep, splev

# Load example data
data = {
    'x': [1000, 2000, 3000, 4000, 5000],  # pseudo-pressure
    'y': [500, 800, 1100, 1400, 1700]     # pressure
}

df = pd.DataFrame(data)
df = df.dropna().sort_values('x').drop_duplicates('x')

# Extract arrays
x = df['x'].to_numpy(dtype=float)
y = df['y'].to_numpy(dtype=float)

# Build exact cubic spline
spline = splrep(x, y, s=0)

# Evaluate spline
x_value = 3500
y_value = splev(x_value, spline)

print(f"Spline-evaluated pressure at pseudo-pressure {x_value} is {y_value:.2f}")

# Plot results
x_smooth = np.linspace(x.min(), x.max(), 500)
y_smooth = splev(x_smooth, spline)

plt.figure(figsize=(10, 6))
plt.plot(x, y, 'bo', label='Actual Data')
plt.plot(x_smooth, y_smooth, 'r-', label='Cubic Spline Fit')
plt.xlabel('Pseudo Pressure')
plt.ylabel('Pressure')
plt.legend()
plt.grid(True)
plt.show()
