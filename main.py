import subprocess
import time


NUM_CLIENTS=10
NUM_ROUNDS = 80
EPOCHS = 25
BATCH_SIZE = 16  
LEARNING_RATE = 0.001  
FRACTION_EVAL = 0.0  

print(f"Starting FL setup with {NUM_CLIENTS} clients, {NUM_ROUNDS} rounds, {EPOCHS} epochs...")


server_process = subprocess.Popen(["python", "server.py"])
time.sleep(5)  

client_processes = []
for client_id in range(1, NUM_CLIENTS + 1):
    process = subprocess.Popen(["python", "client.py", str(client_id),
                                "--epochs", str(EPOCHS),
                                "--batch_size", str(BATCH_SIZE),
                                "--learning_rate", str(LEARNING_RATE)])
    client_processes.append(process)


for process in client_processes:
    process.wait()


server_process.terminate()
