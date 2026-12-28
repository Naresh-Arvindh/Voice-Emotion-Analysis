import librosa

def load_and_clean_audio(file_path):

    y, sr = librosa.load(file_path, sr=16000, res_type='soxr_hq')
    
    y_trimmed, _ = librosa.effects.trim(y, top_db=20)
    
    return y_trimmed, sr
