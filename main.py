#!/usr/bin/env python
import argparse
import json
from pathlib import Path
import numpy as np 
import joblib

MODEL_PATH = Path("best_model.pkl")

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'Not found: {MODEL_PATH}')
    return joblib.load(MODEL_PATH)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help='Please Enter like this: [4.2, 2.3, 3.6, 2.4]')

    args = parser.parse_args()

    # Parse Input
    try:
        features = json.loads(args.input)

    except json.JSONDecodeError:
        raise ValueError("Invalid input!")
    
    X = np.array(features)
    print(X)

    model = load_model()
    return model.predict(X)

main()