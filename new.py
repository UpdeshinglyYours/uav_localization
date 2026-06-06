import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from haversine import haversine, Unit

# ------------------------------------------------
# Ground Truth Coordinates
# ------------------------------------------------

base_lat = 28.753
base_lon = 77.115

gt_suffix = [
    (6550,4321),
    (7923,5179),
    (8455,5782),
    (8035,7001),
    (7660,7015),
    (7247,7242),
    (6684,7069),
    (6823,6287),
    (7385,6020),
    (7528,5506),
    (6599,5619),
    (5772,5466),
    (5750,6057)
]

GT = []
for a,b in gt_suffix:
    lat = float(f"{base_lat}{a}")
    lon = float(f"{base_lon}{b}")
    GT.append((lat,lon))

# ------------------------------------------------
# Load detections
# ------------------------------------------------

df = pd.read_csv("detections.csv")

errors = []
assigned_gt = []

# ------------------------------------------------
# Compute error per detection
# ------------------------------------------------

for _,row in df.iterrows():

    det = (row["person_lat"],row["person_lon"])

    distances = [
        haversine(det,gt,unit=Unit.METERS) for gt in GT
    ]

    min_error = min(distances)
    gt_index = distances.index(min_error)

    errors.append(min_error)
    assigned_gt.append(gt_index)

df["error_m"] = errors
df["assigned_gt"] = assigned_gt

# ------------------------------------------------
# Statistics
# ------------------------------------------------

print("\n===== Detection Error Statistics =====\n")

print("Mean Error:",np.mean(errors))
print("Median Error:",np.median(errors))
print("Std Dev:",np.std(errors))
print("Max Error:",np.max(errors))
print("95th Percentile:",np.percentile(errors,95))

# ------------------------------------------------
# Save results
# ------------------------------------------------

df.to_csv("detections_with_error.csv",index=False)

# ------------------------------------------------
# Convert lat/lon to local meters for plotting
# ------------------------------------------------

origin = GT[0]

def latlon_to_xy(lat,lon):

    north = haversine(
        (origin[0],origin[1]),
        (lat,origin[1]),
        unit=Unit.METERS
    )

    east = haversine(
        (origin[0],origin[1]),
        (origin[0],lon),
        unit=Unit.METERS
    )

    if lat < origin[0]:
        north *= -1

    if lon < origin[1]:
        east *= -1

    return east,north

# detections
det_xy = np.array([
    latlon_to_xy(r.person_lat,r.person_lon)
    for r in df.itertuples()
])

# GT
gt_xy = np.array([
    latlon_to_xy(g[0],g[1]) for g in GT
])

# ------------------------------------------------
# Plot detections vs GT
# ------------------------------------------------

plt.figure()

plt.scatter(det_xy[:,0],det_xy[:,1],label="detections",alpha=0.5)
plt.scatter(gt_xy[:,0],gt_xy[:,1],label="ground truth",marker="x",s=150)

plt.xlabel("East (m)")
plt.ylabel("North (m)")
plt.title("Detections vs Ground Truth")
plt.legend()
plt.axis("equal")

plt.show()

# ------------------------------------------------
# Error histogram
# ------------------------------------------------

plt.figure()

plt.hist(errors,bins=30)

plt.xlabel("Error (m)")
plt.ylabel("Count")
plt.title("Detection Error Histogram")

plt.show()

# ------------------------------------------------
# Error vs roll/pitch/altitude
# ------------------------------------------------

if "roll_deg" in df.columns:

    plt.figure()
    plt.scatter(df["roll_deg"],df["error_m"])
    plt.xlabel("Roll (deg)")
    plt.ylabel("Error (m)")
    plt.title("Error vs Roll")
    plt.show()

if "pitch_deg" in df.columns:

    plt.figure()
    plt.scatter(df["pitch_deg"],df["error_m"])
    plt.xlabel("Pitch (deg)")
    plt.ylabel("Error (m)")
    plt.title("Error vs Pitch")
    plt.show()

if "drone_altitude_agl" in df.columns:

    plt.figure()
    plt.scatter(df["drone_altitude_agl"],df["error_m"])
    plt.xlabel("Altitude (m)")
    plt.ylabel("Error (m)")
    plt.title("Error vs Altitude")
    plt.show()
