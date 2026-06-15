# ============================================================
#  Rice Crop Biomass Estimation — SAR + Optical ML Pipeline
#  Features : Sentinel-1 VV, VH, VH/VV ratio +
#             Sentinel-2 NDVI, SAVI, EVI
#  Targets  : Straw Weight (t/ha)
#  Models   : Extra Trees | Random Forest (K-Fold CV)
#  Author   : Shahid Shuja Shafai <shahidshafai@gmail.com>
#  Lab      : Remote Sensing and GIS Lab (RSGL), SKUAST-Kashmir
# ============================================================

# ── DESCRIPTION ─────────────────────────────────────────────
#
# This pipeline estimates rice crop straw biomass (t/ha) from a
# fusion of Sentinel-1 SAR backscatter and Sentinel-2 spectral
# indices using ensemble machine learning regressors.
#
# SAR features (VV, VH, VH/VV ratio) capture the structural and
# dielectric properties of the rice canopy — backscatter intensity
# increases with crop growth and correlates with above-ground biomass.
# Optical indices (NDVI, SAVI, EVI) contribute biochemical crop
# signals, particularly canopy greenness and vegetation density.
#
# The pipeline includes:
#   1. Data loading and validation
#   2. Feature engineering (linear power conversion, interaction terms)
#   3. Outlier detection and removal (IQR method)
#   4. Feature importance ranking
#   5. Hyperparameter tuning via GridSearchCV
#   6. K-Fold cross-validation (k=10) with full metrics
#   7. Final model fit and spatial prediction on raster stack
#   8. Output GeoTIFF and diagnostic plots
#
# ── HOW TO USE ───────────────────────────────────────────────
#  1. Set CSV_PATH to your training data CSV
#  2. Set RASTER_PATHS to your input GeoTIFF files
#  3. Set OUTPUT_PATH for the predicted biomass raster
#  4. Run: python biomass_estimation.py
#
# ─────────────────────────────────────────────────────────────


# ============================================================
#  ★  USER-CONFIGURABLE PARAMETERS — EDIT HERE  ★
# ============================================================

# Path to training data CSV
# Required columns: vv, vh, ratio1, ndvi, savi, evi, Straw_Weig
CSV_PATH = 'training_data_updated.csv'

# Input raster paths (must share the same CRS, extent, resolution)
RASTER_PATHS = {
    'vv'    : 'inputs/vv.tif',
    'vh'    : 'inputs/vh.tif',
    'ratio1': 'inputs/ratio.tif',
    'ndvi'  : 'inputs/ndvi.tif',
    'savi'  : 'inputs/savi.tif',
    'evi'   : 'inputs/evi.tif',
}

# Reference raster (used for output CRS/transform/extent)
REF_RASTER = 'inputs/vv.tif'

# Output predicted biomass raster
OUTPUT_PATH = 'outputs/straw_biomass_predicted.tif'

# Cross-validation folds
CV_FOLDS = 10

# Test split fraction for hold-out evaluation
TEST_SIZE = 0.2

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================
#  END OF USER PARAMETERS
# ============================================================


import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import rasterio
from rasterio.transform import from_bounds
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor)
from sklearn.model_selection import (train_test_split, KFold,
                                     cross_val_score, GridSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance


# ── 1. Data Loading and Validation ───────────────────────────
print('=' * 60)
print('  Rice Biomass Estimation Pipeline')
print('=' * 60)
print('\n[1] Loading training data...')

df = pd.read_csv(CSV_PATH)

FEATURE_COLS = ['vv', 'vh', 'ratio1', 'ndvi', 'savi', 'evi']
TARGET_COL   = 'Straw_Weig'

# Validate required columns
missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
if missing:
    raise ValueError(f'Missing columns in CSV: {missing}')

df = df[FEATURE_COLS + [TARGET_COL]].dropna()
print(f'    Samples loaded : {len(df)}')
print(f'    Features       : {FEATURE_COLS}')
print(f'    Target         : {TARGET_COL}')
print(f'\n    Target statistics:')
print(df[TARGET_COL].describe().round(3).to_string())


# ── 2. Outlier Removal (IQR method) ─────────────────────────
print('\n[2] Removing outliers (IQR ×1.5)...')
n_before = len(df)

for col in FEATURE_COLS + [TARGET_COL]:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR     = Q3 - Q1
    df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]

df = df.reset_index(drop=True)
print(f'    Samples before : {n_before}')
print(f'    Samples after  : {len(df)}')
print(f'    Removed        : {n_before - len(df)}')


# ── 3. Feature Engineering ───────────────────────────────────
print('\n[3] Engineering features...')

# Convert SAR dB to linear power — physically meaningful for biomass
df['vv_linear'] = 10 ** (df['vv'] / 10)
df['vh_linear'] = 10 ** (df['vh'] / 10)
df['vh_vv_linear'] = df['vh_linear'] / df['vv_linear']  # linear cross-ratio

# Interaction terms: SAR × optical captures combined structural/biochemical signal
df['vh_ndvi'] = df['vh'] * df['ndvi']
df['vh_savi'] = df['vh'] * df['savi']
df['vv_ndvi'] = df['vv'] * df['ndvi']

ENGINEERED_FEATURES = FEATURE_COLS + [
    'vv_linear', 'vh_linear', 'vh_vv_linear',
    'vh_ndvi', 'vh_savi', 'vv_ndvi'
]

print(f'    Total features after engineering: {len(ENGINEERED_FEATURES)}')
print(f'    Features: {ENGINEERED_FEATURES}')

X = df[ENGINEERED_FEATURES].values
y = df[TARGET_COL].values


# ── 4. Feature Importance (pre-model, correlation-based) ─────
print('\n[4] Feature correlations with target:')
corr = df[ENGINEERED_FEATURES].corrwith(df[TARGET_COL]).sort_values(ascending=False)
for feat, val in corr.items():
    bar = '█' * int(abs(val) * 30)
    sign = '+' if val >= 0 else '-'
    print(f'    {feat:<18} {sign}{abs(val):.3f}  {bar}')


# ── 5. Train / Test Split ─────────────────────────────────────
print(f'\n[5] Splitting data ({int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)} train/test)...')
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
)
print(f'    Training samples : {len(X_train)}')
print(f'    Test samples     : {len(X_test)}')


# ── 6. Hyperparameter Tuning ──────────────────────────────────
print('\n[6] Tuning Extra Trees hyperparameters (GridSearchCV)...')

param_grid = {
    'model__n_estimators'    : [100, 200],
    'model__max_depth'       : [None, 10, 20],
    'model__min_samples_split': [2, 5],
    'model__max_features'    : ['sqrt', 'log2'],
}

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model',  ExtraTreesRegressor(random_state=RANDOM_SEED))
])

grid_search = GridSearchCV(
    pipe, param_grid,
    cv=5, scoring='r2',
    n_jobs=-1, verbose=0
)
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
best_cv_r2  = grid_search.best_score_
print(f'    Best CV R²     : {best_cv_r2:.3f}')
print(f'    Best params    : {best_params}')


# ── 7. K-Fold Cross-Validation ────────────────────────────────
print(f'\n[7] {CV_FOLDS}-Fold cross-validation...')

kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

models = {
    'Extra Trees' : Pipeline([
        ('scaler', StandardScaler()),
        ('model',  ExtraTreesRegressor(
            n_estimators=best_params.get('model__n_estimators', 100),
            max_depth=best_params.get('model__max_depth', None),
            min_samples_split=best_params.get('model__min_samples_split', 2),
            max_features=best_params.get('model__max_features', 'sqrt'),
            random_state=RANDOM_SEED
        ))
    ]),
    'Random Forest': Pipeline([
        ('scaler', StandardScaler()),
        ('model',  RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED))
    ]),
    'Gradient Boosting': Pipeline([
        ('scaler', StandardScaler()),
        ('model',  GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_SEED))
    ]),
}

print(f'\n    {"Model":<20} {"R² Mean":>8} {"R² Std":>8} {"RMSE Mean":>10} {"RMSE Std":>10} {"MAE Mean":>10}')
print('    ' + '-' * 70)

cv_records = []
for name, model in models.items():
    r2   = cross_val_score(model, X, y, cv=kf, scoring='r2')
    rmse = np.sqrt(-cross_val_score(model, X, y, cv=kf, scoring='neg_mean_squared_error'))
    mae  = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error')
    print(f'    {name:<20} {r2.mean():>8.3f} {r2.std():>8.3f} '
          f'{rmse.mean():>10.3f} {rmse.std():>10.3f} {mae.mean():>10.3f}')
    cv_records.append({
        'Model': name, 'R2_Mean': r2.mean(), 'R2_Std': r2.std(),
        'RMSE_Mean': rmse.mean(), 'RMSE_Std': rmse.std(), 'MAE_Mean': mae.mean()
    })

cv_df = pd.DataFrame(cv_records)
cv_df.to_csv('outputs/cv_results.csv', index=False)
print('\n    CV results saved → outputs/cv_results.csv')


# ── 8. Final Model — Hold-out Evaluation ─────────────────────
print('\n[8] Final model evaluation on hold-out test set...')

best_model = models['Extra Trees']
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

r2   = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)
bias = np.mean(y_pred - y_test)

print(f'    R²   : {r2:.3f}')
print(f'    RMSE : {rmse:.3f} t/ha')
print(f'    MAE  : {mae:.3f} t/ha')
print(f'    Bias : {bias:.3f} t/ha')


# ── 9. Feature Importance (permutation-based) ─────────────────
print('\n[9] Permutation feature importance (test set)...')

perm = permutation_importance(best_model, X_test, y_test,
                              n_repeats=20, random_state=RANDOM_SEED)
imp_df = pd.DataFrame({
    'Feature'   : ENGINEERED_FEATURES,
    'Importance': perm.importances_mean,
    'Std'       : perm.importances_std
}).sort_values('Importance', ascending=False).reset_index(drop=True)

print(f'\n    {"Feature":<18} {"Importance":>12} {"±Std":>8}')
print('    ' + '-' * 42)
for _, row in imp_df.iterrows():
    bar = '█' * max(0, int(row['Importance'] * 80))
    print(f'    {row["Feature"]:<18} {row["Importance"]:>12.4f} '
          f'{row["Std"]:>8.4f}  {bar}')

imp_df.to_csv('outputs/feature_importance.csv', index=False)


# ── 10. Diagnostic Plots ──────────────────────────────────────
print('\n[10] Generating diagnostic plots...')

os.makedirs('outputs', exist_ok=True)

fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# a) Observed vs Predicted
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test, y_pred, alpha=0.65, edgecolors='k', linewidths=0.4,
            color='steelblue', s=55, label='Samples')
lims = [min(y_test.min(), y_pred.min()) - 0.1,
        max(y_test.max(), y_pred.max()) + 0.1]
ax1.plot(lims, lims, 'r--', linewidth=1.2, label='1:1 line')
ax1.set_xlabel('Observed Straw Weight (t/ha)', fontsize=10)
ax1.set_ylabel('Predicted Straw Weight (t/ha)', fontsize=10)
ax1.set_title(f'Observed vs Predicted\nR²={r2:.3f}  RMSE={rmse:.3f} t/ha', fontsize=10)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# b) Residuals vs Predicted
ax2 = fig.add_subplot(gs[0, 1])
residuals = y_pred - y_test
ax2.scatter(y_pred, residuals, alpha=0.65, edgecolors='k', linewidths=0.4,
            color='darkorange', s=55)
ax2.axhline(0, color='red', linestyle='--', linewidth=1.2)
ax2.set_xlabel('Predicted Straw Weight (t/ha)', fontsize=10)
ax2.set_ylabel('Residuals (t/ha)', fontsize=10)
ax2.set_title(f'Residuals vs Predicted\nBias={bias:.3f} t/ha', fontsize=10)
ax2.grid(True, alpha=0.3)

# c) Feature Importance
ax3 = fig.add_subplot(gs[0, 2])
colors = ['#2ecc71' if i < 3 else '#3498db' if i < 6 else '#e74c3c'
          for i in range(len(imp_df))]
ax3.barh(imp_df['Feature'][::-1], imp_df['Importance'][::-1],
         xerr=imp_df['Std'][::-1], color=colors[::-1],
         edgecolor='k', linewidth=0.4, capsize=3)
ax3.set_xlabel('Permutation Importance', fontsize=10)
ax3.set_title('Feature Importance\n(Permutation, test set)', fontsize=10)
ax3.grid(True, alpha=0.3, axis='x')

# d) Target distribution
ax4 = fig.add_subplot(gs[1, 0])
ax4.hist(df[TARGET_COL], bins=20, color='steelblue', edgecolor='k',
         linewidth=0.4, alpha=0.8)
ax4.set_xlabel('Straw Weight (t/ha)', fontsize=10)
ax4.set_ylabel('Count', fontsize=10)
ax4.set_title('Target Distribution', fontsize=10)
ax4.axvline(df[TARGET_COL].mean(), color='red', linestyle='--',
            label=f'Mean={df[TARGET_COL].mean():.2f}')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

# e) K-Fold R² per model
ax5 = fig.add_subplot(gs[1, 1])
cv_plot = cv_df.sort_values('R2_Mean', ascending=False)
bars = ax5.bar(cv_plot['Model'], cv_plot['R2_Mean'],
               yerr=cv_plot['R2_Std'], color=['#2ecc71','#3498db','#e74c3c'],
               edgecolor='k', linewidth=0.4, capsize=5, alpha=0.85)
ax5.set_ylabel('Cross-Validated R²', fontsize=10)
ax5.set_title(f'{CV_FOLDS}-Fold CV Comparison', fontsize=10)
ax5.set_ylim(0, 1)
ax5.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, cv_plot['R2_Mean']):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')

# f) Prediction error histogram
ax6 = fig.add_subplot(gs[1, 2])
ax6.hist(residuals, bins=15, color='darkorange', edgecolor='k',
         linewidth=0.4, alpha=0.8)
ax6.axvline(0, color='red', linestyle='--', linewidth=1.2)
ax6.set_xlabel('Prediction Error (t/ha)', fontsize=10)
ax6.set_ylabel('Count', fontsize=10)
ax6.set_title('Residual Distribution', fontsize=10)
ax6.grid(True, alpha=0.3)

fig.suptitle('Rice Straw Biomass Estimation — ML Diagnostic Report\n'
             'SAR (Sentinel-1) + Optical (Sentinel-2) Feature Fusion',
             fontsize=13, fontweight='bold', y=1.01)

plt.savefig('outputs/diagnostic_report.png', dpi=150, bbox_inches='tight')
plt.close()
print('    Diagnostic plots saved → outputs/diagnostic_report.png')


# ── 11. Spatial Prediction on Raster Stack ────────────────────
print('\n[11] Spatial prediction on raster stack...')

rasters_exist = all(os.path.exists(p) for p in RASTER_PATHS.values())

if not rasters_exist:
    print('    ⚠  Raster files not found at configured paths.')
    print('    Update RASTER_PATHS at the top of the script and re-run.')
else:
    # Read all raster bands
    bands = {}
    ref_meta = None
    ref_shape = None

    with rasterio.open(REF_RASTER) as ref:
        ref_meta  = ref.meta.copy()
        ref_shape = (ref.height, ref.width)

    for key, path in RASTER_PATHS.items():
        with rasterio.open(path) as src:
            bands[key] = src.read(1).astype(np.float32)

    # Build pixel matrix — same feature order as training
    raw_stack = np.stack([bands[f] for f in FEATURE_COLS], axis=-1)
    H, W = ref_shape

    # Engineer same features as training
    flat = {f: bands[f].flatten() for f in FEATURE_COLS}
    vv_lin    = 10 ** (flat['vv'] / 10)
    vh_lin    = 10 ** (flat['vh'] / 10)
    flat_eng  = np.column_stack([
        flat['vv'], flat['vh'], flat['ratio1'],
        flat['ndvi'], flat['savi'], flat['evi'],
        vv_lin, vh_lin, vh_lin / vv_lin,
        flat['vh'] * flat['ndvi'],
        flat['vh'] * flat['savi'],
        flat['vv'] * flat['ndvi'],
    ])

    pixel_matrix = np.nan_to_num(flat_eng, nan=0.0, posinf=0.0, neginf=0.0)

    # Predict in chunks to manage memory
    chunk_size = 500_000
    predictions = np.zeros(H * W, dtype=np.float32)

    for start in range(0, H * W, chunk_size):
        end = min(start + chunk_size, H * W)
        predictions[start:end] = best_model.predict(pixel_matrix[start:end])

    biomass_map = predictions.reshape(H, W)

    # Write output GeoTIFF
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    ref_meta.update({'count': 1, 'dtype': 'float32', 'nodata': -9999})

    with rasterio.open(OUTPUT_PATH, 'w', **ref_meta) as dst:
        dst.write(biomass_map.astype(np.float32), 1)

    print(f'    Biomass map saved → {OUTPUT_PATH}')
    print(f'    Predicted range: [{biomass_map.min():.2f}, {biomass_map.max():.2f}] t/ha')
    print(f'    Predicted mean : {biomass_map.mean():.2f} t/ha')


print('\n' + '=' * 60)
print('  Pipeline complete.')
print('=' * 60)
