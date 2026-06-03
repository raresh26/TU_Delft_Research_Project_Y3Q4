import numpy as np
from pathlib import Path
import scipy.signal as ss
import soundfile as sf
import rir_generator as rir
import os
import plot_helper

def normalize_to_target_rms(signal, target_rms=0.1):
    """Normalize signal to target RMS to avoid clipping after convolution."""
    current_rms = np.sqrt(np.mean(signal ** 2))
    if current_rms == 0:
        return signal
    return signal * (target_rms / current_rms)

def apply_reverberation(READ_DIR = '../data_set/clean_MS_SNSD',
                        WRITE_DIR = '../data_set/reverberant_MS_SNSD'):

    clean_speech_list = sorted(os.listdir(READ_DIR))
    os.makedirs(WRITE_DIR, exist_ok=True)

    for clean_speech in clean_speech_list:
        signal, sr = sf.read(os.path.join(READ_DIR, clean_speech), always_2d=True)
        print(f"Loaded {clean_speech} with sampling rate {sr}")

        #signal = normalize_to_target_rms(signal, target_rms=0.1)

        h = rir.generate(
            c=340,                  # Sound velocity (m/s)
            fs=sr,                  # Sample frequency (samples/s)
            r=[                     # Receiver position(s) [x y z] (m)
                [2, 1.5, 1],
                [2, 1.5, 2],
                [2, 1.5, 3]
            ],
            s=[2, 3.5, 2],          # Source position [x y z] (m)
            L=[2.5, 4, 3],          # Room dimensions [x y z] (m)
            reverberation_time=0.4, # Reverberation time (s)
            nsample=4096,           # Number of output samples
        )

        print(f"Generated RIR with shape {h.shape}")
        print(f"Signal {clean_speech} has shape {signal.shape}")

        # Convolve 2-channel signal with 3 impulse responses
        rir_signal = ss.convolve(h[:, None, :], signal[:, :, None])

        print(f"Convolved signal has shape {rir_signal.shape}")

        rir_signal = rir_signal.reshape(rir_signal.shape[0], -1)

        #Rescale reverb speech
        clean_rms = np.sqrt(np.mean(signal ** 2))
        reverb_rms = np.sqrt(np.mean(rir_signal ** 2))
        if reverb_rms > 0:
            rir_signal = rir_signal * (clean_rms / reverb_rms)

        if isinstance(clean_speech, Path):
            name = clean_speech.name
        else:
            name = str(clean_speech)

        if "clean_" in name:
            new_name = name.replace("clean_", "reverb_", 1)
        else:
            new_name = "reverb_" + name

        sf.write(os.path.join(WRITE_DIR, new_name), rir_signal, sr)

        out_name = new_name.replace("reverb_train_", "clean vs reverb ")
        out_name = out_name.replace(".wav", ".png")
        plot_helper.plot_clean_and_reverb(signal, rir_signal, sr, out_name=out_name)


apply_reverberation()

# int main ()
# int x;
# cin >> x;
# if(x<67)
#     cout<<"uoua";
# return 0;
