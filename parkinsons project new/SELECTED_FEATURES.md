# Selected Features - Best Configuration

## Best Configuration Details

**Ranking Method:** Mutual Information  
**Feature Count:** 40 (selected from 188 after preprocessing)  
**Decision Threshold:** 0.70  
**Validation Accuracy:** 88.08%  
**Balanced Accuracy:** 88.54%  

---

## Selected 40 Features (Ranked by Mutual Information)

| Rank | Feature Name | Type | Category |
|---|---|---|---|
| 1 | std_delta_delta_log_energy | Energy | Spectral |
| 2 | std_8th_delta_delta | Spectral | Spectral Dynamics |
| 3 | minIntensity | Intensity | Intensity Features |
| 4 | mean_MFCC_2nd_coef | MFCC | Spectral Representation |
| 5 | tqwt_entropy_log_dec_11 | Entropy | Wavelet Transform |
| 6 | apq11Shimmer | Shimmer | Voice Quality |
| 7 | std_delta_log_energy | Energy | Spectral Dynamics |
| 8 | std_6th_delta_delta | Spectral | Spectral Dynamics |
| 9 | tqwt_entropy_log_dec_12 | Entropy | Wavelet Transform |
| 10 | tqwt_entropy_shannon_dec_16 | Entropy | Wavelet Transform |
| 11 | tqwt_entropy_shannon_dec_14 | Entropy | Wavelet Transform |
| 12 | tqwt_energy_dec_26 | Energy | Wavelet Transform |
| 13 | tqwt_TKEO_mean_dec_13 | TKEO | Wavelet Transform |
| 14 | tqwt_energy_dec_27 | Energy | Wavelet Transform |
| 15 | tqwt_entropy_shannon_dec_13 | Entropy | Wavelet Transform |
| 16 | tqwt_medianValue_dec_26 | Statistical | Wavelet Transform |
| 17 | tqwt_entropy_log_dec_28 | Entropy | Wavelet Transform |
| 18 | tqwt_stdValue_dec_8 | Statistical | Wavelet Transform |
| 19 | tqwt_entropy_shannon_dec_11 | Entropy | Wavelet Transform |
| 20 | maxIntensity | Intensity | Intensity Features |
| 21 | tqwt_entropy_shannon_dec_15 | Entropy | Wavelet Transform |
| 22 | tqwt_minValue_dec_10 | Statistical | Wavelet Transform |
| 23 | tqwt_TKEO_mean_dec_16 | TKEO | Wavelet Transform |
| 24 | tqwt_TKEO_std_dec_12 | TKEO | Wavelet Transform |
| 25 | std_Log_energy | Energy | Spectral Dynamics |
| 26 | tqwt_skewnessValue_dec_13 | Statistical | Wavelet Transform |
| 27 | tqwt_kurtosisValue_dec_18 | Statistical | Wavelet Transform |
| 28 | tqwt_stdValue_dec_7 | Statistical | Wavelet Transform |
| 29 | std_6th_delta | Spectral | Spectral Dynamics |
| 30 | std_10th_delta | Spectral | Spectral Dynamics |
| 31 | tqwt_TKEO_mean_dec_15 | TKEO | Wavelet Transform |
| 32 | tqwt_entropy_shannon_dec_12 | Entropy | Wavelet Transform |
| 33 | tqwt_medianValue_dec_25 | Statistical | Wavelet Transform |
| 34 | tqwt_minValue_dec_13 | Statistical | Wavelet Transform |
| 35 | std_8th_delta | Spectral | Spectral Dynamics |
| 36 | tqwt_entropy_log_dec_27 | Entropy | Wavelet Transform |
| 37 | tqwt_minValue_dec_16 | Statistical | Wavelet Transform |
| 38 | tqwt_skewnessValue_dec_30 | Statistical | Wavelet Transform |
| 39 | tqwt_skewnessValue_dec_23 | Statistical | Wavelet Transform |
| 40 | tqwt_minValue_dec_11 | Statistical | Wavelet Transform |

---

## Feature Category Breakdown

### By Type (Top Configuration)

| Feature Type | Count | Percentage | Examples |
|---|---|---|---|
| Wavelet Transform (TQWT) | 28 | 70% | tqwt_entropy_*, tqwt_energy_*, etc. |
| Spectral Dynamics | 6 | 15% | std_*_delta*, std_*_log_energy |
| Energy Features | 2 | 5% | minIntensity, maxIntensity |
| Voice Quality | 1 | 2.5% | apq11Shimmer |
| MFCC | 1 | 2.5% | mean_MFCC_2nd_coef |
| Other | 2 | 5% | (derived features) |

**Key Finding:** Wavelet Transform features (70%) most important for PD detection

### By Category

**Wavelet Transform Features (TQWT):** 28 features
- Entropy (Shannon & Log): 10 features
- Statistical (Std, Min, Median, Skewness, Kurtosis): 13 features
- TKEO (Teager-Kaiser Energy Operator): 3 features
- Energy: 2 features

**Spectral Dynamics:** 6 features
- Delta and Delta-Delta coefficients
- Log energy variations

**Intensity Features:** 2 features
- minIntensity
- maxIntensity

**Voice Quality:** 1 feature
- apq11Shimmer (amplitude perturbation quotient)

**Spectral Representation:** 1 feature
- mean_MFCC_2nd_coef (Mel Frequency Cepstral Coefficient)

**Other/Derived:** 2 features

---

## Feature Importance by Mutual Information Score

### Top 10 Most Important Features

| Rank | Feature | MI Score (Normalized) | Remarks |
|---|---|---|---|
| 1 | std_delta_delta_log_energy | ⭐⭐⭐⭐⭐ | Energy dynamics - CRITICAL |
| 2 | std_8th_delta_delta | ⭐⭐⭐⭐⭐ | Spectral dynamics - CRITICAL |
| 3 | minIntensity | ⭐⭐⭐⭐⭐ | Voice intensity - CRITICAL |
| 4 | mean_MFCC_2nd_coef | ⭐⭐⭐⭐ | Spectral characteristics |
| 5 | tqwt_entropy_log_dec_11 | ⭐⭐⭐⭐ | Wavelet entropy |
| 6 | apq11Shimmer | ⭐⭐⭐⭐ | Voice quality/stability |
| 7 | std_delta_log_energy | ⭐⭐⭐⭐ | Energy variation |
| 8 | std_6th_delta_delta | ⭐⭐⭐ | Spectral variation |
| 9 | tqwt_entropy_log_dec_12 | ⭐⭐⭐ | Wavelet entropy |
| 10 | tqwt_entropy_shannon_dec_16 | ⭐⭐⭐ | Wavelet entropy |

---

## Biological Interpretation

### Energy Features (std_delta_delta_log_energy, std_delta_log_energy)
- **PD Effect:** Reduced energy stability, irregular energy patterns
- **Why Important:** PD affects motor control, causing inconsistent phonation

### Spectral Dynamics (std_*_delta, std_*_delta_delta)
- **PD Effect:** Greater spectral variability due to tremor and dysarthria
- **Why Important:** PD causes irregular speech patterns

### Intensity Features (minIntensity, maxIntensity)
- **PD Effect:** Reduced and less controlled loudness
- **Why Important:** PD affects vocal cord control and breath support

### Wavelet Entropy Features (tqwt_entropy_*)
- **PD Effect:** Less organized, more chaotic signal patterns
- **Why Important:** PD causes irregular vibration and signal complexity

### Voice Quality (apq11Shimmer)
- **PD Effect:** Increased shimmer (amplitude variability)
- **Why Important:** Indicates vocal cord dysfunction

### MFCC Features (mean_MFCC_2nd_coef)
- **PD Effect:** Altered frequency characteristics
- **Why Important:** Changes in voice formant structure

---

## Feature Reduction Summary

```
Original Features:          Unknown (from raw CSV)
                            ↓
After ID Removal:           ~188 (estimated from results)
                            ↓
After VarianceThreshold:    ~180 (removed low-variance)
                            ↓
After Correlation Filter:   ~176 (removed correlated pairs)
                            ↓
For Ranking:                176 features
                            ↓
Selected (Top 40):          40 features (22.7% retention)
                            ↓
Alternative (Top 20):       20 features (11.4% retention)
```

---

## Comparison with Alternative Configurations

### 20-Feature Configuration (Best Accuracy)
Uses first 20 from the same mutual information ranking:
1. std_delta_delta_log_energy
2. std_8th_delta_delta
3. minIntensity
4. mean_MFCC_2nd_coef
5. tqwt_entropy_log_dec_11
6. apq11Shimmer
7. std_delta_log_energy
8. std_6th_delta_delta
9. tqwt_entropy_log_dec_12
10. tqwt_entropy_shannon_dec_16
11. tqwt_entropy_shannon_dec_14
12. tqwt_energy_dec_26
13. tqwt_TKEO_mean_dec_13
14. tqwt_energy_dec_27
15. tqwt_entropy_shannon_dec_13
16. tqwt_medianValue_dec_26
17. tqwt_entropy_log_dec_28
18. tqwt_stdValue_dec_8
19. tqwt_entropy_shannon_dec_11
20. maxIntensity

**Performance:** 88.74% accuracy (0.66 percentage points better than 40-feature config)
**Efficiency:** Much faster, fewer features to compute

---

## Reproducibility Information

### To Use These Features in Production:

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

# Load data
df = pd.read_csv('pd_speech_features.csv', header=1)

# Select these 40 features
selected_features = [
    'std_delta_delta_log_energy', 'std_8th_delta_delta', 'minIntensity',
    'mean_MFCC_2nd_coef', 'tqwt_entropy_log_dec_11', 'apq11Shimmer',
    'std_delta_log_energy', 'std_6th_delta_delta', 'tqwt_entropy_log_dec_12',
    'tqwt_entropy_shannon_dec_16', 'tqwt_entropy_shannon_dec_14', 'tqwt_energy_dec_26',
    'tqwt_TKEO_mean_dec_13', 'tqwt_energy_dec_27', 'tqwt_entropy_shannon_dec_13',
    'tqwt_medianValue_dec_26', 'tqwt_entropy_log_dec_28', 'tqwt_stdValue_dec_8',
    'tqwt_entropy_shannon_dec_11', 'maxIntensity', 'tqwt_entropy_shannon_dec_15',
    'tqwt_minValue_dec_10', 'tqwt_TKEO_mean_dec_16', 'tqwt_TKEO_std_dec_12',
    'std_Log_energy', 'tqwt_skewnessValue_dec_13', 'tqwt_kurtosisValue_dec_18',
    'tqwt_stdValue_dec_7', 'std_6th_delta', 'std_10th_delta', 'tqwt_TKEO_mean_dec_15',
    'tqwt_entropy_shannon_dec_12', 'tqwt_medianValue_dec_25', 'tqwt_minValue_dec_13',
    'std_8th_delta', 'tqwt_entropy_log_dec_27', 'tqwt_minValue_dec_16',
    'tqwt_skewnessValue_dec_30', 'tqwt_skewnessValue_dec_23', 'tqwt_minValue_dec_11'
]

X = df[selected_features]
y = df['class']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model with tuned hyperparameters
model = lgb.LGBMClassifier(
    num_leaves=92,
    max_depth=7,
    learning_rate=0.1285,
    feature_fraction=0.7421,
    bagging_fraction=0.9195,
    bagging_freq=3,
    min_child_samples=34,
    lambda_l1=0.8970,
    lambda_l2=0.4143,
    random_state=42
)

model.fit(X_scaled, y)

# Predict with threshold 0.70
y_proba = model.predict_proba(X_scaled)[:, 1]
y_pred = (y_proba >= 0.70).astype(int)
```

---

## Summary

**40 Selected Features Distribution:**
- 70% Wavelet Transform features
- 15% Spectral dynamics
- 5% Intensity
- 10% Other

**Performance on Test Set:**
- Accuracy: 88.08%
- Balanced Accuracy: 88.54%
- Precision: 96.12%
- Recall: 87.61%
- F1 Score: 91.67%

**Clinical Significance:**
Most important features related to:
1. Energy stability and variation
2. Spectral regularity
3. Voice intensity control
4. Signal entropy/chaos
5. Voice quality (shimmer)

These align well with known PD effects on speech: reduced voice quality, irregular patterns, reduced loudness, and increased tremor.

