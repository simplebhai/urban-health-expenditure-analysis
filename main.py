import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


health_exp = pd.read_csv('percapita_healthexpen.csv')
nsdp = pd.read_csv('nsdp_2017_2021_state_wise.csv')
wash = pd.read_csv('combined_nfhs_with_wash_index.csv')
poverty = pd.read_csv('combined_poverty_sdg_index_state_wise.csv')
density = pd.read_csv('projected_population_density_2017_2021.csv')
urban = pd.read_csv('projected_urban_population_2017_2021.csv')


def clean_state(name):
    if pd.isna(name): return name
    name = str(name).strip().replace('*', '').replace('  ', ' ')
    mapping = {
        'Andaman and Nicobar Islands': 'A & N Islands',
        'Jammu and Kashmir': 'Jammu & Kashmir',
        'Dadra and Nagar Haveli': 'Dadra & Nagar Haveli',
        'Daman and Diu': 'Daman & Diu',
        'NCT of Delhi': 'Delhi'
    }
    return mapping.get(name, name)

def melt_df(df, var_name):
    years = [c for c in df.columns if c.isdigit()]
    return df.melt(id_vars=['State'], value_vars=years, var_name='Year', value_name=var_name)

for df in [health_exp, nsdp, wash, poverty, density, urban]:
    df['State'] = df['State'].apply(clean_state)

    df_health = melt_df(health_exp, 'Health_Exp')
df_nsdp = melt_df(nsdp, 'Income')
df_wash = melt_df(wash, 'WASH_Index')
df_poverty = melt_df(poverty, 'Poverty_Index')
df_density = melt_df(density, 'Density')
df_urban = melt_df(urban, 'Urban_Pop')

merged = df_health.merge(df_nsdp, on=['State', 'Year'], how='left')
merged = merged.merge(df_wash, on=['State', 'Year'], how='left')
merged = merged.merge(df_poverty, on=['State', 'Year'], how='left')
merged = merged.merge(df_density, on=['State', 'Year'], how='left')
merged = merged.merge(df_urban, on=['State', 'Year'], how='left')

cols = ['Health_Exp', 'Income', 'WASH_Index', 'Poverty_Index', 'Density', 'Urban_Pop']
for col in cols:
    merged[col] = pd.to_numeric(merged[col], errors='coerce')

merged = merged.sort_values(['State', 'Year'])
merged[cols] = merged.groupby('State')[cols].transform(lambda x: x.interpolate())

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load the merged data
data = pd.read_csv('merged_analysis_data_all_factor.csv')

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

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# 1. Load the finalized analytical dataset
# This file contains the standardized features for WASH, Poverty, and Urban Pop
df = pd.read_csv('final_analytical_dataset.csv')

# 2. Define Features and Target
X = df[['WASH_Index', 'Poverty_Index', 'Urban_Pop']]
y = df['Health_Exp']

# 3. Initialize and Train the Model
# We use n_estimators=100 and a fixed random_state for consistent results
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X, y)

# 4. Extract Feature Importances
# The model calculates these weights based on the Mean Decrease in Impurity
importances = rf.feature_importances_

# 5. Format and Display Results
importance_summary = pd.DataFrame({
    'Feature': X.columns,
    'Importance Weight': importances
})

# Convert to percentage for policy reporting
importance_summary['Importance Weight (%)'] = (importance_summary['Importance Weight'] * 100).round(1)
print(importance_summary.sort_values(by='Importance Weight (%)', ascending=False))