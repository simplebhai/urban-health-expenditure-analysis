import matplotlib.pyplot as plt
import pandas as pd

# Data from the user's table
data = {
    'Feature': ['Urban Population', 'WASH Index', 'Poverty Index'],
    'Importance': [61.6, 16.1, 10.4]
}

df_importance = pd.DataFrame(data)

# Sort by importance for better visualization
df_importance = df_importance.sort_values(by='Importance', ascending=True)

# Create the plot
plt.figure(figsize=(10, 6))
bars = plt.barh(df_importance['Feature'], df_importance['Importance'], color=['#e74c3c', '#3498db', '#2ecc71'])

# Add labels and title
plt.xlabel('Importance Weight (%)')
plt.title('Random Forest Feature Importance: Health Expenditure Drivers')
plt.xlim(0, 100)

# Add data labels on the bars
for bar in bars:
    width = bar.get_width()
    plt.text(width + 1, bar.get_y() + bar.get_height()/2, f'{width}%', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('feature_importance_final.png')
plt.show()