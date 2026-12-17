import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "six"])
import kaggle 
from kaggle.api.kaggle_api_extended import KaggleApi

import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)



api = kaggle.KaggleApi()
api.authenticate()

#https://www.kaggle.com/code/mahmoudredagamail/student-information-dataset/input?select=students.csv


handle = "samuelh/pisa-2012"
api.dataset_download_files(handle, path="data", unzip=True)