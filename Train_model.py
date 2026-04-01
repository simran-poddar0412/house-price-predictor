import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle

# Load dataset
df = pd.read_csv('house_data.csv')
print("Data loaded! Shape:", df.shape)

# Features & Target
X = df[['area_sqft', 'bedrooms', 'bathrooms', 'age_years', 'distance_km']]
y = df['price']

# Split into train & test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(f"R² Score:  {r2_score(y_test, y_pred):.2f}")
print(f"MAE:       ₹{mean_absolute_error(y_test, y_pred):,.0f}")

# Plot actual vs predicted
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, color='steelblue', alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted House Prices')
plt.tight_layout()
plt.savefig('static/prediction_plot.png')
plt.show()
print("Plot saved!")

# Save model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Model saved as model.pkl!")