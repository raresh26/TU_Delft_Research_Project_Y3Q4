import soundfile as sf
import librosa
import os
import numpy as np
import plot_helper
import matplotlib.pyplot as plt


def resample_timit_recordings(input_dir, output_dir, target_sr=16000):
    """
    Resample TIMIT reverbed recordings to target sampling rate.

    Args:
        input_dir (str): Directory containing reverbed wav files (ch1, ch2, etc.)
        output_dir (str): Directory to save resampled files
        target_sr (int): Target sampling rate (default 16000 Hz)
    """
    os.makedirs(output_dir, exist_ok=True)

    # List all wav files
    wav_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.wav', '.WAV'))]
    wav_files = sorted(wav_files)

    if not wav_files:
        print(f"No wav files found in {input_dir}")
        return

    print(f"Found {len(wav_files)} files\n")

    for wav_file in wav_files:
        print(f"Processing: {wav_file}")

        # Build full input path
        input_path = os.path.join(input_dir, wav_file)

        # Read audio
        try:
            sig, sr = sf.read(input_path, always_2d=False)
        except Exception as e:
            print(f"  Error reading file: {e}")
            continue

        print(f"  Original SR: {sr} Hz, Shape: {sig.shape}")

        # Resample if needed
        if sr != target_sr:
            print(f"  Resampling to {target_sr} Hz...")
            # Handle multi-channel resampling
            if sig.ndim == 1:
                sig_resampled = librosa.resample(sig, orig_sr=sr, target_sr=target_sr)
            else:
                # Resample each channel separately
                n_channels = sig.shape[1]
                sig_resampled = np.zeros((int(len(sig) * target_sr / sr), n_channels), dtype=np.float32)
                for ch in range(n_channels):
                    sig_resampled[:, ch] = librosa.resample(sig[:, ch], orig_sr=sr, target_sr=target_sr)

            print(f"  New SR: {target_sr} Hz, Shape: {sig_resampled.shape}")
        else:
            print(f"  Already at {target_sr} Hz, no resampling needed")
            sig_resampled = sig

        # Handle mono vs. multi-channel
        if sig_resampled.ndim == 1:
            # Mono file
            print(f"  Mono recording detected")
            # Remove extension and add new suffix
            base_name = os.path.splitext(wav_file)[0]
            out_name = base_name + "_ch1.wav"
            out_path = os.path.join(output_dir, out_name)
            sf.write(out_path, sig_resampled.astype(np.float32), target_sr)
            print(f"  Saved: {out_path}")
        else:
            # Multi-channel file
            n_channels = sig_resampled.shape[1]
            print(f"  Multi-channel recording: {n_channels} channels")

            for ch in range(n_channels):
                ch_data = sig_resampled[:, ch]
                base_name = os.path.splitext(wav_file)[0]
                out_name = base_name + f"_ch{ch + 1}.wav"
                out_path = os.path.join(output_dir, out_name)
                sf.write(out_path, ch_data.astype(np.float32), target_sr)
                print(f"  Saved channel {ch + 1}: {out_path}")

        print()


input_directory = "../data_set/reverbed_TIMIT"
output_directory = "../data_set/reverbed_TIMIT_16khz"

#resample_timit_recordings(input_directory, output_directory, target_sr=16000)

print("Resampling complete!")

clean_sig,sr = sf.read("../data_set/SX26.WAV", always_2d=False)
mic1,sr = sf.read("../data_set/reverbed_TIMIT_16khz/reverb_20260513_173336_ch1_SX26_ch1.wav", always_2d=False)
mic2,sr = sf.read("../data_set/reverbed_TIMIT_16khz/reverb_20260513_173336_ch1_SX26_ch2.wav", always_2d=False)
mic3,sr = sf.read("../data_set/reverbed_TIMIT_16khz/reverb_20260513_173336_ch1_SX26_ch3.wav", always_2d=False)
mic4,sr = sf.read("../data_set/reverbed_TIMIT_16khz/reverb_20260513_173336_ch1_SX26_ch4.wav", always_2d=False)

# plot_helper.plot_clean_and_reverb(clean_sig,
#                             mic1,
#                                   sr=16000, out_name="clean_reverb_mic_ch1")
#
# plot_helper.plot_clean_and_reverb(clean_sig,
#                             mic2,
#                                   sr=16000, out_name="clean_reverb_mic_ch2")
#
# plot_helper.plot_clean_and_reverb(clean_sig,
#                             mic3,
#                                   sr=16000, out_name="clean_reverb_mic_ch3")
#
# plot_helper.plot_clean_and_reverb(clean_sig,
#                             mic4,
#                                   sr=16000, out_name="clean_reverb_mic_ch4")

def plot_four_mics(mic1, mic2, mic3, mic4, sr, plot_name="four_mics.png",
                   output_path='../plots', show=True):
    """
    Plot 4 microphone signals in separate subplots.

    Args:
        mic1, mic2, mic3, mic4 (np.ndarray): Audio signals from each microphone.
        sr (int): Sampling rate.
        plot_name (str): Filename to save (png).
        output_path (str): Directory to save the plot.
        show (bool): Whether to call plt.show().
    """
    os.makedirs(output_path, exist_ok=True)

    # Time axis in seconds
    n_samples = len(mic1)
    t_sec = np.arange(n_samples) / sr

    # Create 4 subplots
    fig, axs = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

    mics = [mic1, mic2, mic3, mic4]
    for i, mic_data in enumerate(mics):
        axs[i].plot(t_sec, mic_data, linewidth=0.5, color='C0')
        axs[i].set_ylabel(f"Mic {i + 1}", fontsize=11, fontweight='bold')
        axs[i].grid(True, linestyle='--', alpha=0.5)

    # Common labels
    axs[-1].set_xlabel("Time (s)", fontsize=12, fontweight='bold')
    fig.suptitle("Microphone Recordings", fontsize=14, fontweight='bold')

    plt.tight_layout()

    fig.savefig(os.path.join(output_path, plot_name), dpi=300, bbox_inches='tight')
    print(f"Plot saved to {os.path.join(output_path, plot_name)}")
    if show:
        plt.show()
    plt.close(fig)

plot_four_mics(mic1, mic2, mic3, mic4, sr,
                           plot_name="four_mics_SX26.png",
                           output_path="../plots")