import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# --- 1. DATA COLLECTION ---
# Ensure these files are in the same folder as your script
try:
    health_exp_raw = pd.read_csv('percapita_healthexpen.csv')
    nsdp_raw = pd.read_csv('nsdp_2017_2021_state_wise.csv')
    wash_raw = pd.read_csv('combined_nfhs_with_wash_index.csv')
    poverty_raw = pd.read_csv('combined_poverty_sdg_index_state_wise.csv')
    density_raw = pd.read_csv('projected_population_density_2017_2021.csv')
    urban_raw = pd.read_csv('projected_urban_population_2017_2021.csv')
    print("Files loaded successfully.")
except FileNotFoundError as e:
    print(f"Error: Could not find file. {e}")
    exit()

# --- 2. DATA CLEANING & PREPROCESSING ---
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

# Apply cleaning to raw dataframes
raw_list = [health_exp_raw, nsdp_raw, wash_raw, poverty_raw, density_raw, urban_raw]
for df in raw_list:
    df['State'] = df['State'].apply(clean_state)

# Restructure wide-format years to long-format rows
df_health = melt_df(health_exp_raw, 'Health_Exp')
df_nsdp = melt_df(nsdp_raw, 'Income')
df_wash = melt_df(wash_raw, 'WASH_Index')
df_poverty = melt_df(poverty_raw, 'Poverty_Index')
df_density = melt_df(density_raw, 'Density')
df_urban = melt_df(urban_raw, 'Urban_Pop')

# --- 3. DATA INTEGRATION ---
merged = df_health.merge(df_nsdp, on=['State', 'Year'], how='left') \
                  .merge(df_wash, on=['State', 'Year'], how='left') \
                  .merge(df_poverty, on=['State', 'Year'], how='left') \
                  .merge(df_density, on=['State', 'Year'], how='left') \
                  .merge(df_urban, on=['State', 'Year'], how='left')

# Convert data to numeric
cols = ['Health_Exp', 'Income', 'WASH_Index', 'Poverty_Index', 'Density', 'Urban_Pop']
for col in cols:
    merged[col] = pd.to_numeric(merged[col], errors='coerce')

# Sort and Interpolate missing values within states
merged = merged.sort_values(['State', 'Year'])
merged[cols] = merged.groupby('State')[cols].transform(lambda x: x.interpolate())

# --- CRITICAL FIX: REMOVE REMAINING NaNs ---
# This step ensures models don't crash with ValueError
final_df = merged.dropna(subset=['Health_Exp', 'WASH_Index', 'Poverty_Index', 'Urban_Pop']).copy()

# Save processed all-factor file
final_df.to_csv('merged_analysis_data_all_factor_2.csv', index=False)

# Feature Scaling for algorithm stability
scaler = StandardScaler()
features = ['WASH_Index', 'Poverty_Index', 'Urban_Pop']
final_df[features] = scaler.fit_transform(final_df[features])

# Save finalized analytical dataset
final_df.to_csv('final_analytical_dataset.csv', index=False)

# --- 4. MODELING & EVALUATION ---
X = final_df[features]
y = final_df['Health_Exp']

# Split data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Training Algorithms
lr_model = LinearRegression().fit(X_train, y_train)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

# Output Accuracy metrics
print("\n--- PERFORMANCE SUMMARY ---")
print(f"Linear Regression R2: {r2_score(y_test, lr_model.predict(X_test)):.4f}")
print(f"Random Forest R2: {r2_score(y_test, rf_model.predict(X_test)):.4f}")

# Extracting Feature Importance
importance = pd.DataFrame({
    'Feature': features,
    'Weight (%)': (rf_model.feature_importances_ * 100).round(2)
}).sort_values(by='Weight (%)', ascending=False)

print("\n--- FEATURE IMPORTANCE BREAKDOWN ---")
print(importance)

# Save Comparison Graph
plt.figure(figsize=(10, 6))
sns.barplot(x=['Linear Regression', 'Random Forest'], 
            y=[r2_score(y_test, lr_model.predict(X_test)), r2_score(y_test, rf_model.predict(X_test))], 
            palette='mako')
plt.title('Algorithm Performance Comparison (R2 Score)')
plt.ylim(0, 1)
plt.savefig('model_selection_comparison.png')
print("\nVisualizations saved successfully.")
