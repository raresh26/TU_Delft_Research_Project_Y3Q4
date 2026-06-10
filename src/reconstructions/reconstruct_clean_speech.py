import os
from pathlib import Path
import pickle
import librosa
import numpy as np
import soundfile as sf
from rp_efficient_auditory_coding_reverberation.first_steps import setup_methods as sm
import plot_helper


def reconstruct_clean_speech(CLEAN_SPEECH_PATH='../data_set/clean_MS_SNSD',
                             KERNELS_PATH = '../trained_kernels/RQ1/Results_TIMIT_clean_matched_1000/kernels_it6000.jld2',
                             RECONSTRUCTED_CLEAN_SPEECH_PATH = '../data_set/reconstructed_clean_MS_SNSD/',
                             STOP_TYPE = "abs_amplitude",
                             STOP_CONDITION = 0.1):

    kernel_dictionary = sm.create_dictionary_from_JLD2(KERNELS_PATH)
    plot_helper.plot_dictionary_elements(kernel_dictionary, sample_rate=16000)

    print(f"Loaded {len(kernel_dictionary)} kernels from JLD2 file.")
    os.makedirs(RECONSTRUCTED_CLEAN_SPEECH_PATH, exist_ok=True)

    for clean_speech in os.listdir(CLEAN_SPEECH_PATH):
        clean_speech_path = os.path.join(CLEAN_SPEECH_PATH, clean_speech)
        audio, sr = librosa.load(clean_speech_path, sr=None)
        print(f"Loaded {clean_speech} with sampling rate {sr} and length {len(audio)} samples.")

        if isinstance(clean_speech, Path):
            name = clean_speech.name
        else:
            name = str(clean_speech)
        new_name = name.replace("clean_train_", "reconstructed_clean_", 1)
        output_path = os.path.join(RECONSTRUCTED_CLEAN_SPEECH_PATH, new_name)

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
                                  dictionary = kernel_dictionary, poster=True, output_path='../../plots/clean_MS_SNSD')
        stats = plot_helper.plot_kernel_usage_scatter(encoded_audio, kernel_dictionary, plot_name=f"Kernel usage for {new_name.replace('.wav', '', 1)}.png",)
        print(f"Total activations: {stats['total_activations']}")
        print(f"Unique kernels: {stats['unique_kernels_used']}")

reconstruct_clean_speech()




