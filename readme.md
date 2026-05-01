# urban-health-expenditure-analysis
Machine learning analysis of health expenditure using WASH, urbanization, and socio-economic data
# Determinants of Health Expenditure in Indian States

## Overview
This project analyzes how urbanization, WASH (water & sanitation), poverty, income, and density influence per-capita health expenditure across Indian states using machine learning.

## Data
Sources:
- NFHS (WASH)
- MOSPI / NSDP (Income)
- National Health Accounts (Health Expenditure)
- Census / Projections (Urban %, Density)
- NITI Aayog (Poverty)

Period: 2017–2021 (modeled on 2019–20 cross-section)

## Variable Construction
WASH = (Water Access % + Sanitation %) / 2  
NFHS-5 used primarily; NFHS-4 used if missing.

## Processing
- Standardized state names
- Selected single-year columns (2019–20)
- Merged on `State`
- Median imputation for non-target variables
- Final dataset: State, WASH, Income, Poverty, HealthExp, Urban, Density

## Methods
- EDA: distributions, correlation heatmap, scatter plots
- Models:
  - Linear Regression
  - Random Forest
- Train/Test: 80/20

## Results
- Random Forest: R² ≈ 0.85, MAE ≈ ₹561
- Linear Regression: R² ≈ 0.52
- Feature importance:
  - Urban ≈ 61.6%
  - WASH ≈ 16.1%
  - Poverty ≈ 10.4%
  - Density & Income (lower, partially redundant)

## Key Insights
- Urbanization is the dominant driver (access + demand + cost)
- WASH acts as a preventive factor
- Poverty captures vulnerability

## SHAKTI GUPTA
