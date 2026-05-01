
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load the merged data
data = pd.read_csv('merged_analysis_data.csv')

# Prepare features and target
X = data[['WASH_Index', 'Poverty_Index', 'Urban_Pop']]
y = data['Health_Exp']

# Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1. Linear Regression (LR)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)
r2_lr = r2_score(y_test, y_pred_lr)

# 2. Random Forest (RF)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
r2_rf = r2_score(y_test, y_pred_rf)

# Visualization for Model Selection
plt.figure(figsize=(10, 6))
models = ['Linear Regression', 'Random Forest']
r2_scores = [r2_lr, r2_rf]
sns.barplot(x=models, y=r2_scores, palette='mako')
plt.ylabel('R² Score (Accuracy)')
plt.title('Model Selection: Comparison of Algorithm Performance')
plt.ylim(0, 1.0)
for i, v in enumerate(r2_scores):
    plt.text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
plt.savefig('model_selection_comparison.png')

print(f"LR R2: {r2_lr}")
print(f"RF R2: {r2_rf}")
