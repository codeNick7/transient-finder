from pathlib import Path
import numpy as np
import astropy.table
import astropy.units as u

rng = np.random.default_rng(42)

# "nights" at t=0, 1, 2 days (toy units; real pipeline would use MJD)
times = [0.0, 1.0, 2.0]

# One real moving object: starts at (150.0, 10.0), moves at 0.05 deg/day along angle ~30deg
v = 0.05  # deg/day
angle = np.deg2rad(30)
ra0, dec0 = 150.0, 10.0

rows = []
for t in times:
    ra = ra0 + v * t * np.cos(angle)
    dec = dec0 + v * t * np.sin(angle)
    rows.append((ra, dec, t))

# background noise detections (static field sources + random junk), same 3 time stamps
for t in times:
    for _ in range(40):
        ra = ra0 + rng.uniform(-0.02, 0.02)
        dec = dec0 + rng.uniform(-0.02, 0.02)
        rows.append((ra, dec, t))

ra_col = [r[0] for r in rows]
dec_col = [r[1] for r in rows]
t_col = [r[2] for r in rows]

cat = astropy.table.Table()
cat['ra'] = ra_col * u.deg
cat['dec'] = dec_col * u.deg
cat['time'] = t_col * u.day
cat.write(str(Path(__file__).resolve().parent / "catalog.ecsv"), overwrite=True)
print("wrote catalog with", len(cat), "rows; true object motion: v=", v, "deg/day angle=", np.degrees(angle), "deg")
