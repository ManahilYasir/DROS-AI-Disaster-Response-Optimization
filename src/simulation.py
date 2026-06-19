import numpy as np

GRID_SIZE = 20

def get_base_grid():
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    grid[4, 2:8]    = 1
    grid[4, 12:18]  = 1
    grid[10, 1:6]   = 1
    grid[10, 8:13]  = 1
    grid[15, 5:10]  = 1
    grid[15, 14:19] = 1
    grid[2:7, 10]   = 1
    grid[7:12, 15]  = 1
    grid[13:18, 3]  = 1
    return grid

def get_default_units():
    return [
        {"name": "Unit A", "pos": (1, 1),   "type": "Fire",    "status": "available"},
        {"name": "Unit B", "pos": (1, 18),   "type": "Medical", "status": "available"},
        {"name": "Unit C", "pos": (18, 1),   "type": "Rescue",  "status": "available"},
        {"name": "Unit D", "pos": (18, 18),  "type": "Flood",   "status": "available"},
        {"name": "Unit E", "pos": (9, 9),    "type": "General", "status": "available"},
    ]
