import os
from pathlib import Path
import pickle
import librosa
import numpy as np
import soundfile as sf
from rp_efficient_auditory_coding_reverberation.first_steps import setup_methods as sm
import plot_helper


def reconstruct_reverbed_speech(REVERBED_SPEECH_PATH = '../data_set/reverberant_MS_SNSD',
                                KERNELS_PATH = '../first_steps/kernels.jld2',
                                RECONSTRUCTED_REVERBED_SPEECH_PATH = '../data_set/reconstructed_reverbed_MS_SNSD',
                                STOP_TYPE="abs_amplitude",
                                STOP_CONDITION=0.1):
    kernel_dictionary = sm.create_dictionary_from_JLD2(KERNELS_PATH)
    print(f"Loaded {len(kernel_dictionary)} kernels from JLD2 file.")
    os.makedirs(RECONSTRUCTED_REVERBED_SPEECH_PATH, exist_ok=True)

    for reverbed_speech in os.listdir(REVERBED_SPEECH_PATH):
        reverbed_speech_path = os.path.join(REVERBED_SPEECH_PATH, reverbed_speech)
        audio, sr = librosa.load(reverbed_speech_path, sr=None)
        print(f"Loaded {reverbed_speech} with sampling rate {sr} and length {len(audio)} samples.")

        if isinstance(reverbed_speech, Path):
            name = reverbed_speech.name
        else:
            name = str(reverbed_speech)
        new_name = name.replace("reverb_train_", "reconstructed_reverb_", 1)
        output_path = os.path.join(RECONSTRUCTED_REVERBED_SPEECH_PATH, new_name)

        print(f"Starting matching pursuit for {name}...")
        encoded_audio, encoding_residual = sm.matching_pursuit(kernel_dictionary,
                                                               audio,
                                                               stop_type=STOP_TYPE,
                                                               stop_condition=STOP_CONDITION)

        print(f"Finished matching pursuit for {name}. Reconstructing audio...")
        reconstructed_audio = sm.reconstruct(kernel_dictionary, encoded_audio, len(audio))

        print(f"Saving reconstructed audio to {output_path}...")
        sf.write(output_path, reconstructed_audio, sr)

        plot_name = f"Encoding of {new_name.replace(".wav", "", 1)}.png"
        plot_helper.plot_encoding(audio, sr, encoded_audio, plot_name=plot_name, x_reconstructed=reconstructed_audio,
                                  dictionary = kernel_dictionary, poster=True, output_path='../../plots/reverbed_MS_SNSD')

        stats = plot_helper.plot_kernel_usage_scatter(encoded_audio, kernel_dictionary,
                                                      plot_name=f"Kernel usage for {new_name.replace('.wav', '', 1)}.png", )
        print(f"Total activations: {stats['total_activations']}")
        print(f"Unique kernels: {stats['unique_kernels_used']}")
reconstruct_reverbed_speech()