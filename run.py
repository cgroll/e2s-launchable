import torch
import xarray as xr
import matplotlib.pyplot as plt

from earth2studio.models.px import FCN3
from earth2studio.data import GFS
from earth2studio.io import ZarrBackend
from earth2studio.perturbation import Gaussian
from earth2studio.run import ensemble as run_ensemble

# 1. Load pre-trained FCN3 model
print("Loading FCN3 model weights...")
package = FCN3.load_default_package()
model = FCN3.load_model(package)

# 2. Select initial condition data source
data = GFS()

# 3. Configure output backend
zarr_path = "outputs/fcn3_ensemble.zarr"
io = ZarrBackend(zarr_path)

from earth2studio.perturbation import SphericalGaussian

# 4. Define the Perturbation Method
# We drop the amplitude to 1e-5 so it doesn't destroy the micro-scale variables,
# and use SphericalGaussian to create smooth, weather-like perturbations.
perturbation = SphericalGaussian(
    noise_amplitude=1e-5, 
    alpha=2.0,  # Regularity parameter (larger = smoother)
    tau=3.0     # Length-scale parameter
)

# 5. Execute Ensemble Forecast
print("Running 3-member FCN3 ensemble on GPU...")
run_ensemble(
    time=["2025-01-01T00:00:00"],
    nsteps=4,            # 4 autoregressive steps (e.g., 24 hours total lead time)
    nensemble=3,         # Number of ensemble members
    prognostic=model,
    data=data,
    io=io,
    perturbation=perturbation
)
print(f"Ensemble forecast complete! Saved to {zarr_path}")

# --- COMPARISON & ANALYSIS ---

print("Loading Zarr store for analysis...")
# Load the output using xarray lazily
ds = xr.open_zarr(zarr_path)

# Let's inspect Temperature at 2 meters (t2m)
# Dimensions are usually: (ensemble, time, lead_time, lat, lon)
# We will select the last forecast step for comparison
target_variable = "t2m" 
last_step = ds[target_variable].isel(lead_time=-1).squeeze()

# Calculate Ensemble Mean and Spread (Standard Deviation)
ens_mean = last_step.mean(dim="ensemble")
ens_spread = last_step.std(dim="ensemble")

# Plotting the 3 individual members + the spread
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
axes = axes.flatten()

# Plot each ensemble member
for i in range(3):
    ax = axes[i]
    member_data = last_step.isel(ensemble=i)
    im = ax.imshow(member_data, cmap="coolwarm", origin="lower")
    ax.set_title(f"Member {i+1}: {target_variable}")
    fig.colorbar(im, ax=ax, shrink=0.8)

# Plot the ensemble spread to see where the model is most uncertain
ax_spread = axes[3]
im_spread = ax_spread.imshow(ens_spread, cmap="viridis", origin="lower")
ax_spread.set_title(f"Ensemble Spread (Std Dev)")
fig.colorbar(im_spread, ax=ax_spread, shrink=0.8)

plt.tight_layout()
plt.savefig("ensemble_comparison.png", dpi=300)
print("Saved comparison plot to ensemble_comparison.png")