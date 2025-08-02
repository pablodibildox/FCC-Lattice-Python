import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from itertools import combinations

# Define the full FCC unit cell: 8 corners + 6 face centers
def full_fcc_unit_cell(a=1.0):
    corners = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1]
    ])

    face_centers = np.array([
        [0.5, 0.5, 0],
        [0.5, 0, 0.5],
        [0, 0.5, 0.5],
        [0.5, 0.5, 1],
        [0.5, 1, 0.5],
        [1, 0.5, 0.5]
    ])

    return np.vstack((corners, face_centers)) * a

a = 1.0
atoms = full_fcc_unit_cell(a)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.set_box_aspect([1, 1, 1])
ax.set_axis_off()

ax.scatter(atoms[:, 0], atoms[:, 1], atoms[:, 2], color='purple', s=120)

# Draw cube edges
edges = [
    ([0, 0, 0], [1, 0, 0]),
    ([1, 0, 0], [1, 1, 0]),
    ([1, 1, 0], [0, 1, 0]),
    ([0, 1, 0], [0, 0, 0]),
    ([0, 0, 1], [1, 0, 1]),
    ([1, 0, 1], [1, 1, 1]),
    ([1, 1, 1], [0, 1, 1]),
    ([0, 1, 1], [0, 0, 1]),
    ([0, 0, 0], [0, 0, 1]),
    ([1, 0, 0], [1, 0, 1]),
    ([1, 1, 0], [1, 1, 1]),
    ([0, 1, 0], [0, 1, 1])
]
for start, end in edges:
    ax.plot(*zip(start, end), color='magenta', linewidth=2)

# Draw bonds for atoms closer than threshold
threshold = 0.71 * a
for i, j in combinations(range(len(atoms)), 2):
    if np.linalg.norm(atoms[i] - atoms[j]) < threshold:
        ax.plot(*zip(atoms[i], atoms[j]), color='lightgray', linewidth=2)

# Plot the (110) plane: x + y = d
y = np.linspace(0, 1, 10)
z = np.linspace(0, 1, 10)
Y, Z = np.meshgrid(y, z)
d = 1  # plane offset
X = d - Y
ax.plot_surface(X, Y, Z, alpha=0.3, color='blue')

vectors = False

if vectors:
    # Add <110> slip direction vectors
    origin = np.array([0.5, 0.5, 0.5])
    directions = np.array([
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1]
    ])
    # Normalize for consistent arrow length
    length = 0.5
    for vec in directions:
        vec_norm = vec / np.linalg.norm(vec) * length
        ax.quiver(*origin, *vec_norm, color='black', linewidth=2)

plt.tight_layout()
plt.show()

"""
a = np.array([[1, 2, 3],[1, 2, 3],[1, 2, 3]])      # shape (3,)
b = np.array([[4, 5, 6],[4, 5, 6],[4, 5, 6]])      # shape (3,)


M = np.vstack((a, b))
print(M)
print(M.shape)

"""