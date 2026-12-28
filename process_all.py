import os
import numpy as np
import kagglehub
from load_audio import load_and_clean_audio 
from mfcc_features import get_audio_features

def RAVDESS_preprocessing(DYNAMIC_DATASET_PATH):
    X = []
    labels = []
    actor_ids = []
    
    emotion_map = {
        "01": "neutral", "03": "happy", "04": "sad",
        "05": "angry", "06": "fearful", "07": "disgust"
    }
    processed_filenames = set()
    for root, _, files in os.walk(DYNAMIC_DATASET_PATH):
        for file in files:
            if file.endswith(".wav"):
                if file in processed_filenames:
                    continue
                
                filename_without_ext, _ = os.path.splitext(file)
                parts = filename_without_ext.split("-")
                if len(parts) == 7:
                    emotion_code = parts[2]
                    actor_code = parts[6]
                    
                    if emotion_code in emotion_map:
                        full_path = os.path.join(root, file)
                        
                        data, sr = load_and_clean_audio(full_path)
                        features = get_audio_features(data, sr)
                        
                        X.append(features)
                        labels.append(emotion_map[emotion_code])
                        actor_ids.append(actor_code)
                        
                        processed_filenames.add(file)
    return X,labels,actor_ids
    
def CREMAD_preprocessing(DYNAMIC_DATASET_PATH):
    X = []
    labels = []
    actor_ids = []

    emotion_map = {
        "NEU": "neutral", "HAP": "happy", "SAD": "sad",
        "ANG": "angry", "FEA": "fearful", "DIS": "disgust"
    }
    processed_filenames = set()
    for root, _,files in os.walk(DYNAMIC_DATASET_PATH):
        for file in files:
            if file.endswith(".wav"):
                if file in processed_filenames:
                    continue
                    
                filename_without_ext, _ = os.path.splitext(file)
                parts = filename_without_ext.split("_")
                if len(parts) == 4:
                    emotion_text = parts[2]
                    actor_code = parts[0]
                    if emotion_text in emotion_map:
                        full_path = os.path.join(root,file)
                        data, sr = load_and_clean_audio(full_path)
                        features = get_audio_features(data, sr)
                        
                        X.append(features)
                        labels.append(emotion_map[emotion_text])
                        actor_ids.append(actor_code)
                        
                        processed_filenames.add(file)
    return X,labels,actor_ids
    
                        
                
def TESS_preprocessing(DYNAMIC_DATASET_PATH):
    X = []
    labels = []
    actor_ids = []

    emotion_map = {
        "neutral": "neutral", "happy": "happy", "sad": "sad",
        "angry": "angry", "fear": "fearful", "disgust": "disgust"
    }
    processed_filenames = set()
    for root, _,files in os.walk(DYNAMIC_DATASET_PATH):
        for file in files:
            if file.endswith(".wav"):
                if file in processed_filenames:
                    continue
                    
                filename_without_ext, _ = os.path.splitext(file)
                parts = filename_without_ext.split("_")
                if len(parts)==3:
                    emotion_text = parts[2].lower()
                    actor_code = parts[0]
                    if emotion_text in emotion_map:
                        full_path = os.path.join(root,file)
                        data, sr = load_and_clean_audio(full_path)
                        features = get_audio_features(data, sr)
                        
                        X.append(features)
                        labels.append(emotion_map[emotion_text])
                        actor_ids.append(actor_code)
                        
                        processed_filenames.add(file)
                        
    return X,labels,actor_ids
    
 

def run_preprocessing_pipeline():
    X = []
    labels = []
    actor_ids = []
    DYNAMIC_DATASET_PATH_RAVDESS = kagglehub.dataset_download("uwrfkaggler/ravdess-emotional-speech-audio")
    DYNAMIC_DATASET_PATH_CREMAD = kagglehub.dataset_download("ejlok1/cremad")
    DYNAMIC_DATASET_PATH_TESS = kagglehub.dataset_download("ejlok1/toronto-emotional-speech-set-tess")
    
    datasets = {"ravdess":DYNAMIC_DATASET_PATH_RAVDESS,"cremad":DYNAMIC_DATASET_PATH_CREMAD,"tess":DYNAMIC_DATASET_PATH_TESS}
    
    for dataset_name, dataset_path in datasets.items():
        if dataset_name == "ravdess":
            ravdess_X,ravdess_Y,ravdess_actors = RAVDESS_preprocessing(dataset_path)
            X.extend(ravdess_X)
            labels.extend(ravdess_Y)
            actor_ids.extend(ravdess_actors)
            
        elif dataset_name == "cremad":
            cremad_X,cremad_Y,cremad_actors = CREMAD_preprocessing(dataset_path)
            X.extend(cremad_X)
            labels.extend(cremad_Y)
            actor_ids.extend(cremad_actors)
        elif dataset_name == "tess":
            tess_X,tess_Y,tess_actors = TESS_preprocessing(dataset_path)
            X.extend(tess_X)
            labels.extend(tess_Y)
            actor_ids.extend(tess_actors)
        else:
            continue
    
    X = np.array(X)
    Y = np.array(labels)
    actors = np.array(actor_ids)
    
    np.save("X_data.npy", X)
    np.save("y_data.npy", Y)
    np.save("actors_data.npy", actors)
    print(f"Deduplicated extraction complete! Processed {len(X)} unique files across {len(np.unique(actors))} speakers.")

if __name__ == "__main__":
    run_preprocessing_pipeline()
