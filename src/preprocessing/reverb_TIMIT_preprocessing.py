import soundfile as sf
import librosa
import os
import numpy as np
from rp_efficient_auditory_coding_reverberation.src import plot_helper
import matplotlib.pyplot as plt

"""
THIS FILE TAKES AS INPUT THE REVERBED TIMIT AUDIO FILES RECORDED IN TU DELFT LAB FROM CLEAN TIMIT,
SAMPLES THEM 16kHZ AND SPLITS EACH ONE INTO 4 RECORDINGS, EACH OF THE 4 CORESSPONDING
TO ONE OF THE 4 MICROPHONES USED TO RECORD.
"""

def resample_timit_recordings(file_list, output_dir, target_sr=16000):
    """
    Resample TIMIT recordings from a list of file paths.

    Args:
        file_list (str): Path to TSV/TXT file with one file path per line.
        output_dir (str): Directory to save resampled files.
        target_sr (int): Target sampling rate (default 16000 Hz).
    """
    os.makedirs(output_dir, exist_ok=True)

    # Read file paths from list
    with open(file_list, 'r') as f:
        wav_files = [line.strip() for line in f if line.strip()]

    if not wav_files:
        print(f"No files found in {file_list}")
        return

    print(f"Found {len(wav_files)} files\n")

    i=0
    for wav_path in wav_files:
        i+=1
        if not os.path.exists(wav_path):
            print(f"File not found: {wav_path}")
            continue

        # Read audio
        try:
            sig, sr = sf.read(wav_path, always_2d=False)
        except Exception as e:
            continue

        # Resample if needed
        if sr != target_sr:
            if sig.ndim == 1:
                sig_resampled = librosa.resample(sig, orig_sr=sr, target_sr=target_sr)
            else:
                n_channels = sig.shape[1]
                sig_resampled = np.zeros((int(len(sig) * target_sr / sr), n_channels), dtype=np.float32)
                for ch in range(n_channels):
                    sig_resampled[:, ch] = librosa.resample(sig[:, ch], orig_sr=sr, target_sr=target_sr)
        else:
            sig_resampled = sig

        # Handle mono vs. multi-channel
        if sig_resampled.ndim == 1:
            # Mono file
            base_name = os.path.splitext(os.path.basename(wav_path))[0]
            out_name = base_name + "_ch1.wav"
            out_path = os.path.join(output_dir, out_name)
            sf.write(out_path, sig_resampled.astype(np.float32), target_sr)
        else:
            # Multi-channel file
            n_channels = sig_resampled.shape[1]
            base_name = os.path.splitext(os.path.basename(wav_path))[0]

            for ch in range(n_channels):
                ch_data = sig_resampled[:, ch]
                out_name = base_name + f"_ch{ch + 1}.wav"
                out_path = os.path.join(output_dir, out_name)
                sf.write(out_path, ch_data.astype(np.float32), target_sr)

        if i%1000==0:
            print(f"Processed {i}/{len(wav_files)} files")



# Usage:
file_list_path = "../../paths/Train_Lab_Recordings_Paths_TIMIT.txt"
output_directory = "../data_set/TRAIN_reverbed_TIMIT_16khz"

resample_timit_recordings(file_list_path, output_directory, target_sr=16000)

print("Resampling complete!")