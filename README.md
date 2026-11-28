# Materials Property Predictor

Predicts band gap of inorganic crystals from composition and crystal structure, using a Random Forest trained on Materials Project data.

## Results

5-fold cross-validation on 9,958 materials (band gap 0.1 to 5 eV):

| Features | MAE (eV) | R² |
|---|---|---|
| Magpie (composition only) | 0.601 ± 0.015 | 0.594 ± 0.016 |
| Magpie + structure (12 features) | 0.572 ± 0.015 | 0.639 ± 0.017 |

Adding structure features improved MAE on all five folds, with a mean improvement of 0.029 eV.

**Ablation.** Heterogeneity features (9) account for most of the gain. Density features (3) help on their own but overlap with the heterogeneity features. On the same rows: density alone 0.583 eV, heterogeneity alone 0.575 eV, both 0.572 eV.

**Negative result.** A 122-feature CrystalNN representation (mean and standard deviation of local bonding environments) made performance worse: 0.589 eV compared with 0.568 eV on the 9,956-row subset. Setting `max_features=0.3` did not reverse this (0.586 vs 0.563 eV). The experiment is in `crystalnn_experiment.py`.

## Limitations

- Composition and geometry do not capture electronic structure, which strongly affects band gap. Most of the error remains.
- The packing-fraction feature exceeds 1 for some structures, a known limitation of the sphere-based approximation.
- Results come from one model (Random Forest) on one slice of Materials Project data.

## How to run

1. Install dependencies: `pip install -r requirements.txt`
2. Get a Materials Project API key at materialsproject.org and set it as an environment variable: `setx MP_API_KEY "your_key"`, then restart VS Code.
3. Run `materials_property_predictor.py` as a notebook, top to bottom. The first run downloads data and caches intermediate results to `.pkl` files. Later runs load from cache.

## Data Source & Attribution

This project uses computational materials data obtained from the [Materials Project](https://materialsproject.org/) through its API. The Materials Project is an open scientific database providing calculated properties of inorganic materials to support materials research and discovery.

The dataset includes approximately 10,000 inorganic materials used to investigate the relationship between chemical composition, crystal structure, and electronic band gap.

Machine learning models, feature engineering, validation, and experimental comparisons were developed independently as part of this portfolio project. The underlying materials data and calculated reference properties originate from the Materials Project.

**Data source:** [Materials Project](https://materialsproject.org/)

**Citation:** Jain, A., et al. (2013). *Commentary: The Materials Project: A materials genome approach to accelerating materials innovation.* APL Materials, 1, 011002. https://doi.org/10.1063/1.4812323

## Next steps

- Smaller CrystalNN summaries (for example, means only, or a feature subset)
- Compare against the Matbench band gap task
- Add electronic structure descriptorsgit rm -r --cached .