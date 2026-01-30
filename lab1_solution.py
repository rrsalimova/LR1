import pandas as pd
import numpy as np

file_path = 'ваш_набор_данных.csv'
df = pd.read_csv(file_path)
df = df.dropna().reset_index(drop=True)
df = df.drop_duplicates()
X = df.drop(columns=["название_целевого_столбца"])
y = df["название_целевого_столбца"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
import torch

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32)
from torch.utils.data import Dataset


class YourClass(Dataset):
    def __init__(self, features, targets):
        self.features = features
        self.targets = targets

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]
    

train_dataset = YourClass(X_train_tensor, y_train_tensor)
test_dataset = YourClass(X_test_tensor, y_test_tensor)
from torch.utils.data import DataLoader

BATCH_SIZE = 32

train_dataloader: DataLoader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)
test_dataloader: DataLoader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=True
)
##Варианты модели нейронной сети
"""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class NeuralNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(13, 64),  # 13 input features
            torch.nn.ReLU(),
            torch.nn.Linear(64, 18),
            torch.nn.ReLU(),
            torch.nn.Linear(18, 1),  # Output layer for binary classification
        )

    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits  

# Initialize the model
model = NeuralNetwork().to(device)
"""
"""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class NeuralNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(13, 10),  # 13 input features
            torch.nn.Tanh(),
            torch.nn.Linear(10, 1),  # Output layer for binary classification
        )

    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits
    
# Initialize the model
model = NeuralNetwork().to(device)
"""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class NeuralNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(13, 20),  # 13 input features
            torch.nn.ReLU(),
            torch.nn.Linear(20, 1),  # Output layer for binary classification
        )

    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits
    
# Initialize the model
model = NeuralNetwork().to(device)
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

def train_loop(train_dataloader, model: NeuralNetwork, loss_fn: torch.nn.Module, optimizer: torch.optim.Optimizer):
    size = len(train_dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(train_dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction and loss
        pred = model(X) # Forward pass through the model

        # Unsqueeze to match the output shape
        loss = loss_fn(pred, y.unsqueeze(1).float()) # Calculate BCE loss

        # Backpropagation
        loss.backward() # Compute gradients
        optimizer.step() # Make a step with the optimizer to update the model parameters
        optimizer.zero_grad() # Reset the gradients to zero before the next iteration

        loss, current = loss.item(), batch * BATCH_SIZE + len(X)
        print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


def test_loop(test_dataloader, model: NeuralNetwork, loss_fn: torch.nn.Module):
    model.eval()
    size = len(test_dataloader.dataset)
    num_batches = len(test_dataloader)
    test_loss, correct = 0, 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in test_dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y.unsqueeze(1).float()).item()

            # Convert logits to probabilities using sigmoid activation
            pred = torch.sigmoid(pred)
            predicted_classes = (pred > 0.5).float()

            correct += (predicted_classes == y.unsqueeze(1)).sum().item()
            all_preds.extend(predicted_classes.cpu().numpy())
            all_labels.extend(y.unsqueeze(1).cpu().numpy())
    
    test_loss /= num_batches
    correct /= size

    # Calculate precision, recall, and F1 score
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    # confusion matrix
    confusion_matrix = sk_confusion_matrix(all_labels, all_preds)
    confusion_df = pd.DataFrame(confusion_matrix, index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"])
    print("Confusion Matrix:")
    print(confusion_df)
    print(
        f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n"
        f"Precision: {precision:>0.1f}, Recall: {recall:>0.1f}, F1 Score: {f1:>0.1f}")
##Обучение модели
learning_rate = 0.001
num_epochs = 10
criterion = torch.nn.BCEWithLogitsLoss()  # Binary Cross-Entropy Loss for binary classification
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

for t in range(num_epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train_loop(train_dataloader, model, criterion, optimizer)
    test_loop(test_dataloader, model, criterion)
    
    # Save the final model
    torch.save(model.state_dict(), "heart_disease_model_ReLU_10.pth")
#Вытаскивание весов
model.state_dict().keys()
#Сохранение данных в эксель


weights = model.state_dict()['linear_relu_stack.0.weight'].cpu().numpy()
bias = model.state_dict()['linear_relu_stack.0.bias'].cpu().numpy()
weights1 = model.state_dict()['linear_relu_stack.2.weight'].cpu().numpy()
bias1 = model.state_dict()['linear_relu_stack.2.bias'].cpu().numpy()

with pd.ExcelWriter('model_weights_Tanh_10neurons.xlsx') as writer:
    # Сохраняем входные параметры
    df_X = pd.DataFrame(X_test_tensor)
    df_X['target'] = y_test_tensor
    df_X.to_excel(writer, sheet_name='Input', index=False, header=False)

    # Сохраняем веса скрытого слоя
    df_weights = pd.DataFrame(weights).T
    df_weights.to_excel(writer, sheet_name='Weights0', index=False, header=False)
    
    # Сохраняем смещения скрытого слоя
    df_bias = pd.DataFrame(bias).T 
    df_bias.to_excel(writer, sheet_name='Bias0', index=False, header=False)

    # Сохраняем веса выходного слоя
    df_weights1 = pd.DataFrame(weights1).T
    df_weights1.to_excel(writer, sheet_name='Weights1', index=False, header=False)
    
    # Сохраняем смещения выходного слоя
    df_bias1 = pd.DataFrame(bias1).T 
    df_bias1.to_excel(writer, sheet_name='Bias1', index=False, header=False)

#Сохранение входной обучающей выборки
with pd.ExcelWriter('input_train_non_dublicate.xlsx') as writer:

    df_X = pd.DataFrame(X_train_tensor)
    df_X['target'] = y_train_tensor
    df_X.to_excel(writer, sheet_name='Input', index=False, header=False)