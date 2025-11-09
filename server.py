import flwr as fl
from flwr.server.strategy import FedAvg


NUM_ROUNDS = 80  
FRACTION_FIT = 1.0  

def aggregate_evaluate(metrics):
    """Aggregate evaluation metrics from clients."""
    if not metrics:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "auc": 0.0}  

    accuracies = [m[1]["accuracy"] for m in metrics if "accuracy" in m[1]]
    precisions = [m[1]["precision"] for m in metrics if "precision" in m[1]]
    recalls = [m[1]["recall"] for m in metrics if "recall" in m[1]]
    aucs = [m[1]["auc"] for m in metrics if "auc" in m[1]]

    return {
        "accuracy": sum(accuracies) / len(accuracies) if accuracies else 0.0,
        "precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall": sum(recalls) / len(recalls) if recalls else 0.0,
        "auc": sum(aucs) / len(aucs) if aucs else 0.0,
    }

print(f"Starting FL Server with {NUM_ROUNDS} rounds and {FRACTION_FIT} fraction of clients for training...")

fl.server.start_server(
    server_address="0.0.0.0:9020",
    config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
    strategy=FedAvg(
        fraction_fit=FRACTION_FIT,  
        evaluate_metrics_aggregation_fn=aggregate_evaluate
    )
)
