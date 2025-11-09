import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

DATASET_PATH = "creditcardfraud.csv"  
APPLY_SMOTE = True                 
TEST_SIZE = 0.2   
NUM_CLIENTS = 5                  

def load_data(client_id, num_clients=NUM_CLIENTS):
    print(f"Client {client_id}: Loading dataset...")

    df = pd.read_csv(DATASET_PATH)
    df.rename(columns={'Class': 'is_fraud'}, inplace=True)
    df.columns = df.columns.str.strip()  
    df = df.select_dtypes(include=[np.number]) 

    if "is_fraud" not in df.columns:
        raise ValueError("The 'is_fraud' column is missing in the dataset.")

    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Partitioning data using KMeans into {num_clients} clients...")
    kmeans = KMeans(n_clusters=num_clients, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    client_indices = np.where(clusters == (client_id - 1))[0]
    X_client = X_scaled[client_indices]
    y_client = y.iloc[client_indices].reset_index(drop=True)

    print(f"Client {client_id}: {len(X_client)} samples before SMOTE.")

    if APPLY_SMOTE:
        minority_class_size = sum(y_client == 1)
        if minority_class_size > 1:
            k_neighbors = min(5, minority_class_size - 1)
            smote = SMOTE(sampling_strategy=1.0, k_neighbors=k_neighbors, random_state=42)
            X_client, y_client = smote.fit_resample(X_client, y_client)
        else:
            print(f"Client {client_id}: Not enough minority class samples for SMOTE. Skipping.")

    X_train, X_test, y_train, y_test = train_test_split(X_client, y_client, test_size=TEST_SIZE, random_state=42)

    print(f"Client {client_id}: Split into {len(X_train)} training and {len(X_test)} testing samples.")
    return X_train, X_test, y_train, y_test
