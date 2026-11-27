import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim import puck_pose


def puck():
    T = puck_pose(0.4, -1.2, 1.55, 33, 7, -2)
    return T[:3, :3], T[:3, 3]
