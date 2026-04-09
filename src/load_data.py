import pickle
import numpy as np
import os

def load_subject(subject_id: int, data_dir: str = "C:/Users/abrup/Desktop/wearable-hr-estimation/data/raw/PPG_FieldStudy"):
    """
    Load one subject's WESAD data from .pkl file
    """
    path = os.path.join(data_dir, f"S{subject_id}", f"S{subject_id}.pkl")
    
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    
    return data

def extract_signals(data: dict):
    """
    Extract wrist BVP, ACC and labels
    """
    bvp = data['signal']['wrist']['BVP'].flatten()   # PPG signal @ 64 Hz
    acc = data['signal']['wrist']['ACC']              # Accelerometer @ 32 Hz
    label = data['label']                             # Heart rate ground truth
    activity = data['activity'].flatten()             # Activity labels

    print(f"Subject: {data['subject']}")
    print(f"BVP shape: {bvp.shape} @ 64 Hz")
    print(f"ACC shape: {acc.shape} @ 32 Hz")
    print(f"Label shape: {label.shape}")
    print(f"Activity shape: {activity.shape}")
    
    return bvp, acc, label, activity