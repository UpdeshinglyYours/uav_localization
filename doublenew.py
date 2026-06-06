import pandas as pd
import numpy as np
from haversine import haversine, Unit
from scipy.optimize import minimize

# -----------------------------
# Ground truth coordinates
# -----------------------------
base_lat = 28.753
base_lon = 77.115

gt_suffix = [
(6550,4321),(7923,5179),(8455,5782),(8035,7001),
(7660,7015),(7247,7242),(6684,7069),(6823,6287),
(7385,6020),(7528,5506),(6599,5619),(5772,5466),(5750,6057)
]

GT = [(float(f"{base_lat}{a}"), float(f"{base_lon}{b}")) for a,b in gt_suffix]

# -----------------------------
# Load detections
# -----------------------------
df = pd.read_csv("detections_with_error.csv")

# -----------------------------
# Convert lat/lon to local meters
# -----------------------------
origin = GT[0]

def latlon_to_xy(lat,lon):

    north = haversine((origin[0],origin[1]), (lat,origin[1]), unit=Unit.METERS)
    east  = haversine((origin[0],origin[1]), (origin[0],lon), unit=Unit.METERS)

    if lat < origin[0]:
        north *= -1
    if lon < origin[1]:
        east *= -1

    return np.array([east,north])


det_xy = np.array([
    latlon_to_xy(r.person_lat,r.person_lon)
    for r in df.itertuples()
])

gt_xy = np.array([
    latlon_to_xy(GT[r.assigned_gt][0],GT[r.assigned_gt][1])
    for r in df.itertuples()
])

# -----------------------------
# Optimization
# -----------------------------
def cost(offset):

    dx,dy = offset

    corrected = det_xy - np.array([dx,dy])

    error = corrected - gt_xy

    return np.sum(error**2)


result = minimize(cost,[0,0])

offset_est = result.x

print("\nEstimated Camera Offset (meters):")
print("East offset:",offset_est[0])
print("North offset:",offset_est[1])

# -----------------------------
# Apply correction
# -----------------------------
det_corrected = det_xy - offset_est

errors = np.linalg.norm(det_corrected - gt_xy,axis=1)

print("\nCorrected Error Statistics")

print("Mean:",np.mean(errors))
print("Median:",np.median(errors))
print("Std:",np.std(errors))
print("Max:",np.max(errors))
