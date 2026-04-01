import pandas as pd
import numpy as np

np.random.seed(42)
n = 200

data = {
    'area_sqft':    np.random.randint(500, 4000, n),
    'bedrooms':     np.random.randint(1, 6, n),
    'bathrooms':    np.random.randint(1, 4, n),
    'age_years':    np.random.randint(0, 40, n),
    'distance_km':  np.round(np.random.uniform(1, 30, n), 1),
}

df = pd.DataFrame(data)

# Price formula (realistic logic)
df['price'] = (
    df['area_sqft'] * 3000 +
    df['bedrooms'] * 200000 +
    df['bathrooms'] * 150000 -
    df['age_years'] * 10000 -
    df['distance_km'] * 20000 +
    np.random.randint(-100000, 100000, n)
)

df['price'] = df['price'].clip(lower=500000)
df.to_csv('house_data.csv', index=False)
print("Dataset created! Total rows:", len(df))
print(df.head())