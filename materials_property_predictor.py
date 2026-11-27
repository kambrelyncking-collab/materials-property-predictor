# %% [markdown]
# # Materials Property Predictor
# Predict band gap from Materials Project data using composition (Magpie)
# and structure features, compared with 5-fold cross-validation.
# %%
# --- Setup ---
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mp_api.client import MPRester
from pymatgen.core import Composition, Structure
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.structure import DensityFeatures, StructuralHeterogeneity
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_validate, learning_curve

# Your key comes from an environment variable (set with setx MP_API_KEY ...)
API_KEY = os.environ["MP_API_KEY"]

# %%
# --- Pull data (cached to disk) ---
if os.path.exists("raw_data_10k.pkl"):
    df = pd.read_pickle("raw_data_10k.pkl")
    print(f"Loaded {len(df)} entries from disk")
else:
    with MPRester(API_KEY) as mpr:
        docs = mpr.materials.summary.search(
            band_gap=(0.1, 5.0),
            fields=[
                "material_id",
                "formula_pretty",
                "structure",
                "band_gap",
                "formation_energy_per_atom",
            ],
            num_chunks=10,
            chunk_size=1000,
        )
    df = pd.DataFrame([d.dict() for d in docs])
    df.to_pickle("raw_data_10k.pkl")
    print(f"Pulled and saved {len(df)} entries")

# %%
# --- Magpie composition features (cached to disk) ---
featurizer = ElementProperty.from_preset("magpie")
featurizer.set_n_jobs(1)
feature_cols = featurizer.feature_labels()

if os.path.exists("featurized_magpie_10k.pkl"):
    df = pd.read_pickle("featurized_magpie_10k.pkl")
    print(f"Loaded {len(df)} Magpie-featurized entries from disk")
else:
    df["composition"] = df["formula_pretty"].apply(Composition)
    df = featurizer.featurize_dataframe(df, col_id="composition", ignore_errors=True)
    df = df.dropna(subset=feature_cols)
    df.to_pickle("featurized_magpie_10k.pkl")
    print(f"Featurized and saved {len(df)} entries")

# %%
# --- Structure features (cached to disk) ---
density = DensityFeatures()
density.set_n_jobs(1)

het = StructuralHeterogeneity()
het.set_n_jobs(1)
struct_cols = density.feature_labels() + het.feature_labels()

if os.path.exists("featurized_struct_10k.pkl"):
    df = pd.read_pickle("featurized_struct_10k.pkl")
    print(f"Loaded {len(df)} structure-featurized entries from disk")
else:
    df["struct_obj"] = df["structure"].apply(
        lambda d: Structure.from_dict(d) if isinstance(d, dict) else d
    )
    df = density.featurize_dataframe(df, col_id="struct_obj", ignore_errors=True)
    df = het.featurize_dataframe(df, col_id="struct_obj", ignore_errors=True)
    df = df.dropna(subset=feature_cols + struct_cols)
    df.to_pickle("featurized_struct_10k.pkl")
    print(f"Featurized and saved {len(df)} entries")

print(f"{len(feature_cols)} Magpie features, {len(struct_cols)} structure features")

# %%
# --- Cross-validation setup ---
kf = KFold(n_splits=5, shuffle=True, random_state=42)
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
y = df["band_gap"]

# %%
# --- CV: Magpie only ---
scores_mag = cross_validate(
    rf, df[feature_cols], y,
    cv=kf,
    scoring=["neg_mean_absolute_error", "r2"],
)
mae_mag = -scores_mag["test_neg_mean_absolute_error"]
r2_mag = scores_mag["test_r2"]
print(f"Magpie only, {len(df)} rows -- MAE: {mae_mag.mean():.3f} ± {mae_mag.std():.3f} eV, R^2: {r2_mag.mean():.3f} ± {r2_mag.std():.3f}")

# %%
# --- CV: Magpie + structure features ---
X_struct = df[feature_cols + struct_cols]

scores_struct = cross_validate(
    rf, X_struct, y,
    cv=kf,
    scoring=["neg_mean_absolute_error", "r2"],
)
mae_s = -scores_struct["test_neg_mean_absolute_error"]
r2_s = scores_struct["test_r2"]
print(f"Magpie + structure, {len(df)} rows -- MAE: {mae_s.mean():.3f} ± {mae_s.std():.3f} eV, R^2: {r2_s.mean():.3f} ± {r2_s.std():.3f}")

# %%
# --- Paired per-fold comparison (same folds for both models) ---
mae_mag_folds = -scores_mag["test_neg_mean_absolute_error"]
mae_struct_folds = -scores_struct["test_neg_mean_absolute_error"]
diff = mae_mag_folds - mae_struct_folds

print("Per-fold improvement (eV):", diff.round(3))
print(f"Mean improvement: {diff.mean():.3f} eV, folds improved: {(diff > 0).sum()} of 5")

# %%
# --- Ablation: which structure feature group does the work? ---
density_cols = [c for c in density.feature_labels() if c in df.columns]
het_cols = [c for c in het.feature_labels() if c in df.columns]

print(f"Density features: {len(density_cols)}, heterogeneity features: {len(het_cols)}")

ablation_sets = {
    "Magpie only": feature_cols,
    "Magpie + density": feature_cols + density_cols,
    "Magpie + heterogeneity": feature_cols + het_cols,
    "Magpie + both": feature_cols + density_cols + het_cols,
}

for name, cols in ablation_sets.items():
    s = cross_validate(
        rf, df[cols], y, cv=kf,
        scoring=["neg_mean_absolute_error", "r2"],
    )
    mae = -s["test_neg_mean_absolute_error"]
    r2 = s["test_r2"]
    print(f"{name:24s} MAE: {mae.mean():.3f} ± {mae.std():.3f} eV, R^2: {r2.mean():.3f} ± {r2.std():.3f}")

# %%
# --- Learning curve (Magpie + structure) ---
train_sizes, train_scores, val_scores = learning_curve(
    rf, X_struct, y,
    train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=1,
)
train_mae = -train_scores.mean(axis=1)
val_mae = -val_scores.mean(axis=1)

plt.figure(figsize=(7, 5))
plt.plot(train_sizes, train_mae, "o-", label="Training MAE")
plt.plot(train_sizes, val_mae, "o-", label="Validation MAE")
plt.xlabel("Number of training materials")
plt.ylabel("MAE (eV)")
plt.title("Learning curve: Random Forest on Magpie + structure features")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
# %%
