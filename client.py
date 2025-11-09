import argparse
import numpy as np
import tensorflow as tf
import flwr as fl
from preprocess import load_data
from model import create_hybrid_cnn_lstm_model
from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score
from sklearn.utils import class_weight

print("Client script started...")  

class FraudClient(fl.client.NumPyClient):
    def __init__(self, client_id, epochs, batch_size, learning_rate):
        print(f"Initializing Client {client_id}...")  

        self.client_id = client_id
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        print(f"Client {client_id}: Loading data...")
        self.X_train, self.X_test, self.y_train, self.y_test = load_data(client_id)
        print(f"Client {client_id}: Data loaded! Training samples: {len(self.X_train)}, Test samples: {len(self.X_test)}")

        print(f"Client {client_id}: Reshaping data for CNN+LSTM...")
        self.X_train = self.X_train.reshape((-1, self.X_train.shape[1], 1))
        self.X_test = self.X_test.reshape((-1, self.X_test.shape[1], 1))

        print(f"Client {client_id}: Creating CNN+LSTM model...")
        self.model = create_hybrid_cnn_lstm_model((self.X_train.shape[1], self.X_train.shape[2]), self.learning_rate)
        print(f"Client {client_id}: Model created successfully!")

    def get_parameters(self, config):
        return [p.astype(np.float32) for p in self.model.get_weights()]

    def set_parameters(self, parameters):
        self.model.set_weights(parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        print(f"Client {self.client_id}: Training started...")

        class_weights = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=np.unique(self.y_train),
            y=self.y_train
        )
        class_weights_dict = dict(enumerate(class_weights))

        self.model.fit(
            self.X_train, self.y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            class_weight=class_weights_dict,
            verbose=0
        )
        print(f"Client {self.client_id}: Training completed!")
        return self.get_parameters(config), len(self.X_train), {}

    def test(self):
        print(f"Client {self.client_id}: Evaluating model...")
        predictions = self.model.predict(self.X_test).flatten()
        y_pred = (predictions > 0.5).astype(int)

        loss, accuracy = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        precision = precision_score(self.y_test, y_pred, zero_division=0)
        recall = recall_score(self.y_test, y_pred, zero_division=0)
        auc = roc_auc_score(self.y_test, predictions) if len(set(self.y_test)) > 1 else 0.0
        f1 = f1_score(self.y_test, y_pred, zero_division=0)

        print(f"Client {self.client_id}: Evaluation completed!")
        print(f"Metrics — Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1: {f1}, AUC: {auc}")

        return loss, accuracy, precision, recall, auc, f1

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, accuracy, precision, recall, auc, f1 = self.test()
        return float(loss), int(len(self.X_test)), {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "auc": float(auc) if not np.isnan(auc) else 0.0,
            "f1": float(f1)
        }

if __name__ == "__main__":
    print("Parsing arguments...")  

    parser = argparse.ArgumentParser(description="FL Client")
    parser.add_argument("client_id", type=int, help="Client ID")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate")

    args = parser.parse_args()

    print(f"Starting Client {args.client_id} with {args.epochs} epochs, batch size {args.batch_size}, learning rate {args.learning_rate}...")

    client = FraudClient(args.client_id, args.epochs, args.batch_size, args.learning_rate)
    fl.client.start_numpy_client(server_address="127.0.0.1:9020", client=client)
    print(f"Client {args.client_id} connected successfully!")
