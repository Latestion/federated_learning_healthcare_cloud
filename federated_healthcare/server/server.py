from flask import Flask, request
import pickle, torch
import pandas as pd
import os

app = Flask(__name__)

@app.route('/upload_model', methods=['POST'])
def upload_model():
    model_bytes = request.data
    model_state = pickle.loads(model_bytes)
    torch.save(model_state, "received_model.pt")
    print("✅ Received model from client.")
    return "Model Received", 200

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
    