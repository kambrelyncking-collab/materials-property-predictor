# Experiment: run AFTER materials_property_predictor.py has loaded `df`.
# Documented negative result: 122-feature CrystalNN representation.

# %%
# --- CrystalNNFingerprint: full run, chunked and cached ---
import os
import pandas as pd
from pymatgen.core import Structure
from matminer.featurizers.structure import SiteStatsFingerprint

cnn_feat = SiteStatsFingerprint.from_preset("CrystalNNFingerprint_ops", stats=("mean", "std_dev"))
cnn_feat.set_n_jobs(1)
cnn_cols = cnn_feat.feature_labels()

chunk_size = 500
parts = []
for start in range(0, len(df), chunk_size):
    path = f"cnn_chunk_{start}.pkl"
    if os.path.exists(path):
        parts.append(pd.read_pickle(path))
        print(f"Loaded chunk starting at row {start}")
        continue
    chunk = df.iloc[start:start + chunk_size][["structure"]].copy()
    chunk["struct_obj"] = chunk["structure"].apply(
        lambda d: Structure.from_dict(d) if isinstance(d, dict) else d
    )
    chunk = cnn_feat.featurize_dataframe(chunk, col_id="struct_obj", ignore_errors=True)
    chunk[cnn_cols].to_pickle(path)
    parts.append(chunk[cnn_cols])
    print(f"Saved chunk starting at row {start}")

cnn_df = pd.concat(parts)
df_cnn = df.join(cnn_df, how="inner").dropna(subset=cnn_cols)
df_cnn.to_pickle("featurized_cnn_10k.pkl")
print(f"{len(df_cnn)} entries with CrystalNN features, {len(cnn_cols)} new features")