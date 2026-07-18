# Data

The pipeline assumes four pandas DataFrames already exist in the environment before
it runs — this matches the original authors' own code, which made the same
assumption without including a data-loading step. Datasets are **not bundled** in
this repository (licensing and size).

| Variable | Target column | Described in paper as |
|---|---|---|
| `flood_train` | `FloodProbability` | Hydrological/environmental features: rainfall intensity, drainage, river flow, soil moisture, topography |
| `air_city_day` | `AQI` | Urban air quality measurements: PM2.5, PM10, NO2, SO2, CO, recorded over time, India |
| `earthquake` | `Magnitude` | Seismic event records: depth, latitude, longitude, time of occurrence |
| `fire_data` | `brightness` | NASA FIRMS (MODIS/VIIRS) satellite observations: fire radiative power, brightness temperature, coordinates, detection confidence |

Column names beyond the target are not constrained — the pipeline auto-selects
numeric columns and imputes missing values with the column median. If your dataset's
target column is named differently, either rename it before loading or note that the
pipeline falls back to using the last column when the named target isn't found (this
is inherited from the original code, not something added here).

## Loading template

```python
import pandas as pd

flood_train  = pd.read_csv("path/to/your/flood_dataset.csv")
air_city_day = pd.read_csv("path/to/your/air_quality_dataset.csv")
earthquake   = pd.read_csv("path/to/your/earthquake_dataset.csv")
fire_data    = pd.read_csv("path/to/your/wildfire_dataset.csv")

exec(open("src/sh_dip_full_pipeline.py").read())
```

## Testing without real data

To verify the pipeline runs correctly end-to-end without any real dataset (useful
for checking your environment/dependencies before sourcing real data), generate
placeholder DataFrames with the right shape:

```python
import numpy as np, pandas as pd

def make_placeholder(feature_names, target_name, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n, len(feature_names)))
    y = X @ rng.normal(0, 1, size=len(feature_names)) + rng.normal(0, 0.5, size=n)
    df = pd.DataFrame(X, columns=feature_names)
    df[target_name] = y
    return df

flood_train  = make_placeholder([f"f{i}" for i in range(20)], "FloodProbability", seed=1)
air_city_day = make_placeholder([f"f{i}" for i in range(17)], "AQI", seed=2)
earthquake   = make_placeholder([f"f{i}" for i in range(16)], "Magnitude", seed=3)
fire_data    = make_placeholder([f"f{i}" for i in range(16)], "brightness", seed=4)
```

**Any numbers produced this way are meaningless** — they exist only to confirm the
code runs without errors. Do not report them as results.
