import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("1_data_prep/heart.csv")

# Keep only float columns
float_data = data.select_dtypes(include=['float', 'float64', 'float32'])

# Split into two client datasets
client1_data, client2_data = train_test_split(float_data, test_size=0.5, random_state=42)

# Save CSVs
client1_data.to_csv("data/client1.csv", index=False)
client2_data.to_csv("data/client2.csv", index=False)

print("✅ Saved float-only data for Client 1 and Client 2")
