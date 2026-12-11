import pandas as pd 
import torch 
import torch.nn as nn 
import joblib
from torch.utils.data import DataLoader , Dataset
from sklearn.metrics import mean_absolute_error , r2_score
import numpy as np


# Load the saved models 
encoders = joblib.load("models/label_encoders.pkl")
scaler = joblib.load("models/scaler.pkl")
X_train = joblib.load("models/X_train.pkl")
y_train = joblib.load("models/y_train.pkl")
X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

X_train = torch.tensor(X_train , dtype=torch.float32)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# Convert the dataframe into pytorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(
    y_train.to_numpy(), dtype=torch.float32
).reshape(-1, 1)

y_test = torch.tensor(
    y_test.to_numpy(), dtype=torch.float32
).reshape(-1, 1)


class MySimpleNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(19 , 128),
            nn.ReLU(),

            nn.Linear(128 , 64),
            nn.ReLU(),

            nn.Linear(64 , 32),
            nn.ReLU(),

            nn.Linear(32 , 16),
            nn.ReLU(),

            nn.Linear(16 , 1)

            # We have not sigmoid in the output layer because it is a regression problem statement
        )

    def forward(self , feature):
        return self.network(feature)


class CustomDataset(Dataset):

    def __init__(self , features , labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self , index):
        return self.features[index] , self.labels[index]

    

train_dataset = CustomDataset(X_train, y_train)

test_dataset = CustomDataset(X_test, y_test)


train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

model = MySimpleNN()        # Object of MySimpleNN class


loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters() , lr= 0.001)

epochs = 25

for epoch in range(epochs):
    model.train()
    total_loss = 0 

    for batch_features , batch_labels in train_loader :

        # Forward Propagation 
        predictions = model(batch_features)

        # Calculate loss
        loss = loss_function(predictions , batch_labels)

        # Clear previous gradients 
        optimizer.zero_grad()

        # BackPropagtion
        loss.backward()

        # Update weights and biases
        optimizer.step()

        total_loss += loss.item() * batch_features.size(0)

    avg_loss = total_loss / len(train_loader.dataset)

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")




# Evaluation 

model.eval()

test_loss = 0

with torch.no_grad():

    for features, targets in test_loader:

        predictions = model(features)

        loss = loss_function(predictions, targets)

        test_loss += loss.item() * features.size(0)

avg_test_loss = test_loss / len(test_loader.dataset)

print("Test Loss:", avg_test_loss)


model.eval()

all_predictions = []
all_targets = []

with torch.no_grad():
    for features, targets in test_loader:

        predictions = model(features)

        all_predictions.extend(predictions.numpy())
        all_targets.extend(targets.numpy())

y_pred = np.array(all_predictions).flatten()
y_actual = np.array(all_targets).flatten()

mae = mean_absolute_error(y_actual, y_pred)
rmse = np.sqrt(np.mean((y_actual - y_pred) ** 2))
r2 = r2_score(y_actual, y_pred)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)




from sklearn.metrics import r2_score

model.eval()

with torch.no_grad():
    train_predictions = model(X_train).numpy()
    test_predictions = model(X_test).numpy()

train_r2 = r2_score(y_train.numpy(), train_predictions)
test_r2 = r2_score(y_test.numpy(), test_predictions)

print("Train R2:", train_r2)
print("Test R2:", test_r2)

model.eval()

train_loss = 0
test_loss = 0

with torch.no_grad():

    for features, targets in train_loader:
        predictions = model(features)
        loss = loss_function(predictions, targets)

        train_loss += loss.item() * features.size(0)

    for features, targets in test_loader:
        predictions = model(features)
        loss = loss_function(predictions, targets)

        test_loss += loss.item() * features.size(0)

train_loss /= len(train_loader.dataset)
test_loss /= len(test_loader.dataset)

print("Train MSE:", train_loss)
print("Test MSE:", test_loss)


torch.save(model.state_dict(), "student_performance_model.pth")
print("ANN model saved /////////")