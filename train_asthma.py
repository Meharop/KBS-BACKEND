import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import json

# Improved Synthetic Logic based on GINA 2024 Guidelines
def get_severity(fev1, day, night, rel):
    # Day: 0(<=2/w), 1(>2/w), 2(Daily), 3(Continuous)
    # Night: 0(None), 1(1-2/m), 2(1/w), 3(Nightly)
    # Rel: 0(<=2/w), 1(>2/w), 2(Daily), 3(Mult/d)
    
    # 🚨 EMERGENCY (FEV1 extremely low)
    if fev1 < 50:
        return 4 
    
    # SEVERE (Frequent symptoms OR low FEV1)
    if day >= 2 or night >= 2 or rel >= 2 or fev1 < 60:
        return 3
        
    # MODERATE (Occasional symptoms OR FEV1 60-80)
    if day == 1 or night == 1 or rel == 1 or fev1 <= 80:
        return 2
        
    # INTERMITTENT (Rare symptoms, normal FEV1)
    if day == 0 and night == 0 and rel == 0:
        return 0
        
    # MILD
    return 1

# Generate synthetic dataset
print("Generating synthetic dataset mapping to Asthma Severity...")
np.random.seed(42)
n_samples = 2000

# Feature distributions
# FEV1 % predicted (30 to 110)
fev1 = np.random.randint(30, 110, n_samples)

# Day symptoms frequency (0: <=2/week, 1: >2/week, 2: Daily, 3: Continuous)
day = np.random.randint(0, 4, n_samples)

# Night awakenings (0: None, 1: 1-2/month, 2: 1/week, 3: Nightly)
night = np.random.randint(0, 4, n_samples)

# Reliever use (0: <=2/week, 1: >2/week, 2: Daily, 3: Multiple/day)
rel = np.random.randint(0, 4, n_samples)

labels = []
for i in range(n_samples):
    # Determine label mapping to strings later or directly to integers
    sev = get_severity(fev1[i], day[i], night[i], rel[i])
    labels.append(sev)

df = pd.DataFrame({
    'fev1': fev1,
    'day': day,
    'night': night,
    'rel': rel,
    'severity': labels
})

target_names = {
    0: 'INTERMITTENT ASTHMA',
    1: 'MILD PERSISTENT ASTHMA',
    2: 'MODERATE PERSISTENT ASTHMA',
    3: 'SEVERE PERSISTENT ASTHMA',
    4: '🚨 EMERGENCY — SEVERE ASTHMA ATTACK'
}

X = df[['fev1', 'day', 'night', 'rel']]
y = df['severity']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

score = clf.score(X_test, y_test)
print(f"Model trained with accuracy: {score:.2f}")

joblib.dump(clf, 'asthma_model.pkl')
print("Model saved to asthma_model.pkl")
