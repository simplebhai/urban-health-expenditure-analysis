import pandas as pd

# Load the raw source files
health_exp = pd.read_csv('percapita_healthexpen.csv')
nsdp = pd.read_csv('nsdp_2017_2021_state_wise.csv')
wash = pd.read_csv('combined_nfhs_with_wash_index.csv')
poverty = pd.read_csv('combined_poverty_sdg_index_state_wise.csv')
density = pd.read_csv('projected_population_density_2017_2021.csv')
urban = pd.read_csv('projected_urban_population_2017_2021.csv')

# Standardized state name cleaning function
def clean_state_name(name):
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

# Apply cleaning to all dataframes
for df in [health_exp, nsdp, wash, poverty, density, urban]:
    df['State'] = df['State'].apply(clean_state_name)

# Reshape from wide to long format
def melt_data(df, value_name):
    years = [c for c in df.columns if c.isdigit()]
    return df.melt(id_vars=['State'], value_vars=years, var_name='Year', value_name=value_name)

df_health = melt_data(health_exp, 'Health_Exp')
df_nsdp = melt_data(nsdp, 'Income')
df_wash = melt_data(wash, 'WASH_Index')
df_poverty = melt_data(poverty, 'Poverty_Index')
df_density = melt_data(density, 'Density')
df_urban = melt_data(urban, 'Urban_Pop')

# Sequential Merging to create the master all-factor file
merged_all_factors = df_health.merge(df_nsdp, on=['State', 'Year'], how='left')
merged_all_factors = merged_all_factors.merge(df_wash, on=['State', 'Year'], how='left')
merged_all_factors = merged_all_factors.merge(df_poverty, on=['State', 'Year'], how='left')
merged_all_factors = merged_all_factors.merge(df_density, on=['State', 'Year'], how='left')
merged_all_factors = merged_all_factors.merge(df_urban, on=['State', 'Year'], how='left')

# Save the master combined file
merged_all_factors.to_csv('merged_analysis_data_all_factor.csv', index=False)

print("Master file 'merged_analysis_data_all_factor.csv' successfully constructed.")
print(f"Total Rows: {len(merged_all_factors)}")
print(merged_all_factors.head())