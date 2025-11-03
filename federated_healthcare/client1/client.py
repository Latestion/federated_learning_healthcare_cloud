import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import requests
import pickle

# ----------------------------
# CONFIG
# ----------------------------
SERVER_URL = "http://127.0.0.1:5000/upload_model"
CSV_PATH = "data/client1.csv"  # your dataset file
EPOCHS = 10
LR = 0.01
BATCH_SIZE = 32

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv(CSV_PATH)

# drop any rows with missing values
df = df.dropna()

# assume last column is label
X = df.iloc[:, :-1].values.astype(np.float32)
y = df.iloc[:, -1].astype('category').cat.codes.values

num_classes = len(np.unique(y))
print(f"✅ Loaded dataset with {len(X)} samples, {num_classes} classes")

X_tensor = torch.tensor(X)
y_tensor = torch.tensor(y, dtype=torch.long)

dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ----------------------------
# MODEL
# ----------------------------
class SimpleNN(nn.Module):
    def __init__(self, input_size, output_size):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

model = SimpleNN(X.shape[1], num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ----------------------------
# TRAIN
# ----------------------------
for epoch in range(EPOCHS):
    total_loss = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(loader):.4f}")

print("✅ Local training complete. Sending model to server...")

# ----------------------------
# SEND MODEL TO SERVER
# ----------------------------
model_bytes = pickle.dumps(model.state_dict())
response = requests.post(SERVER_URL, data=model_bytes)

print("🌐 Server response:", response.text)
