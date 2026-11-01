from pathlib import Path
import numpy as np
import astropy.table
import astropy.units as u
from find_asteroids.directions import SearchDirections
from find_asteroids.cpu_impl import projected_bounds

catalog = astropy.table.Table.read(str(Path(__file__).resolve().parent / "catalog.ecsv"))

X = np.array([catalog['ra'], catalog['dec'], catalog['time']]).T
reference_epoch = X[:, 2].min() * u.day
dt = (X[:, 2].max() - X[:, 2].min()) * u.day

# candidate search params (to be tuned) -- narrowed to bracket the known
# synthetic truth (v=0.05 deg/day, angle=30deg) tightly, and coarser dx
vmin, vmax = 0.045 * u.deg/u.day, 0.055 * u.deg/u.day
phimin, phimax = 25 * u.deg, 35 * u.deg
dx = 5.0 * u.arcsec

directions = SearchDirections([vmin, vmax], [phimin, phimax], dx, dt)
num_dir = directions.b.shape[0]

x_min, x_max, y_min, y_max = projected_bounds(X, directions.b, reference_epoch.value)
_dx = dx.to(u.deg).value
num_x = int((x_max - x_min) / _dx + 1)
num_y = int((y_max - y_min) / _dx + 1)

total_elements = num_dir * num_x * num_y
bytes_uint32 = total_elements * 4

print(f"num_dir={num_dir}, num_x={num_x}, num_y={num_y}")
print(f"total hough elements = {total_elements:,}")
print(f"hough array size (uint32) = {bytes_uint32/1024**3:.3f} GiB")
