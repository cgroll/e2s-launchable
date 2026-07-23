import torch
import xarray as xr
import matplotlib.pyplot as plt

from earth2studio.models.px import FCN3
from earth2studio.data import GFS
from earth2studio.io import ZarrBackend
from earth2studio.perturbation import Gaussian
from earth2studio.run import ensemble as run_ensemble
from earth2studio.perturbation import SphericalGaussian

MODEL = 'FCN3'
N_ENSEMBLE = 50
N_STEPS = 30*4
START_DATE = '2026-07-23T00:00:00'

# 1. Load pre-trained FCN3 model
print("Loading FCN3 model weights...")
package = FCN3.load_default_package()
model = FCN3.load_model(package)

# 2. Select initial condition data source
data = GFS()

# 3. Configure output backend
zarr_path = "outputs/fcn3_ensemble.zarr"
io = ZarrBackend(zarr_path)

# 4. Define the Perturbation Method
# We drop the amplitude to 1e-5 so it doesn't destroy the micro-scale variables,
# and use SphericalGaussian to create smooth, weather-like perturbations.
perturbation = SphericalGaussian(
    noise_amplitude=1e-5, 
    alpha=2.0,  # Regularity parameter (larger = smoother)
    tau=3.0     # Length-scale parameter
)

# 5. Execute Ensemble Forecast
print("Running FCN3 ensemble on GPU...")
run_ensemble(
    time=[START_DATE],
    nsteps=N_STEPS,
    nensemble=N_ENSEMBLE,
    prognostic=model,
    data=data,
    io=io,
    perturbation=perturbation,
    batch_size=1,
)
print(f"Ensemble forecast complete! Saved to {zarr_path}")
