from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import pyroomacoustics as pra
from scipy.signal import fftconvolve, resample_poly


# ============================================================
# CONFIGURATION
# ============================================================

CLEAN_TSV = Path("../../csv_files/rq3_objective/rq3_clean_test_100.tsv")
OUT_DIR = Path("../../data_set/RQ3_artificial_reverb_test_100")
OUT_TSV = Path("../../csv_files/rq3_objective/rq3_artificial_reverb_test_100.tsv")

OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_TSV.parent.mkdir(parents=True, exist_ok=True)

FS_TARGET = 16000
RT60_TARGET = 0.76

# Shoebox approximation of the measured natural recording room.
# Volume = 129.6 m^3, close to the measured 129.7 m^3.
ROOM_DIM = [5.0, 7.2, 3.6]

# Positions in meters, converted from Appendix B.
SPEAKERS = {
    "S1": np.array([0.83, 3.50, 1.00]),
    "S2": np.array([3.00, 3.30, 1.00]),
}

MICS = {
    "ch1": np.array([1.33, 2.50, 1.40]),
    "ch2": np.array([3.50, 1.82, 1.10]),
    "ch3": np.array([1.83, 4.50, 1.90]),
    "ch4": np.array([1.35, 6.00, 1.15]),
}

COMBINATIONS = [
    ("S1", "ch1"),
    ("S1", "ch2"),
    ("S1", "ch3"),
    ("S1", "ch4"),
    ("S2", "ch1"),
    ("S2", "ch2"),
    ("S2", "ch3"),
    ("S2", "ch4"),
]

TAIL_SEC = 0.7
PEAK = 0.99

pra.random.seed(42)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_mono_resampled(path, fs_target=16000):
    x, fs = sf.read(path)

    if x.ndim > 1:
        x = x.mean(axis=1)

    x = x.astype(np.float32)

    if fs != fs_target:
        gcd = np.gcd(fs, fs_target)
        up = fs_target // gcd
        down = fs // gcd
        x = resample_poly(x, up, down).astype(np.float32)
        fs = fs_target

    return x, fs


def normalize_audio(x, peak=0.99):
    x = x.astype(np.float32)
    x = x - np.mean(x)

    max_abs = np.max(np.abs(x))
    if max_abs > 0:
        x = peak * x / max_abs

    return x.astype(np.float32)


def generate_rir(source_pos, mic_pos, rt60_target, room_dim, fs):
    # Convert target RT60 to wall absorption and image-source order.
    e_absorption, max_order = pra.inverse_sabine(rt60_target, room_dim)

    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=pra.Material(e_absorption),
        max_order=max_order,
        use_rand_ism=True,
        max_rand_disp=0.05,
    )

    room.add_source(source_pos)
    room.add_microphone_array(np.c_[mic_pos])
    room.compute_rir()

    rir = np.asarray(room.rir[0][0], dtype=np.float32)

    # The measured/simulated RT60 may differ slightly from the target.
    try:
        measured_rt60 = float(room.measure_rt60()[0, 0])
    except Exception:
        measured_rt60 = np.nan

    return rir, measured_rt60, e_absorption, max_order


def convolve_and_align_direct_sound(clean, rir, fs, tail_sec=0.7):
    """
    Convolve clean speech with RIR and remove the pure propagation/global delay
    by aligning the direct-path peak of the RIR to sample 0.
    """
    y_full = fftconvolve(clean, rir).astype(np.float32)

    direct_idx = int(np.argmax(np.abs(rir)))
    target_len = len(clean) + int(round(tail_sec * fs))

    start = direct_idx
    end = start + target_len

    y = y_full[start:end]

    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))

    return y


# ============================================================
# MAIN
# ============================================================

clean_df = pd.read_csv(CLEAN_TSV, sep="\t")

rows = []

for i, row in clean_df.iterrows():
    utterance_id = row["utterance_id"]
    clean_path = Path(row["path_wav"])

    speaker_id, mic_id = COMBINATIONS[i % len(COMBINATIONS)]

    clean, fs = load_mono_resampled(clean_path, FS_TARGET)

    rir, measured_rt60, e_absorption, max_order = generate_rir(
        source_pos=SPEAKERS[speaker_id],
        mic_pos=MICS[mic_id],
        rt60_target=RT60_TARGET,
        room_dim=ROOM_DIM,
        fs=FS_TARGET,
    )

    artificial = convolve_and_align_direct_sound(
        clean=clean,
        rir=rir,
        fs=FS_TARGET,
        tail_sec=TAIL_SEC,
    )

    artificial = normalize_audio(artificial, peak=PEAK)

    safe_name = (
        utterance_id
        .replace("/", "_")
        .replace("\\", "_")
        .replace(".WAV", "")
        .replace(".wav", "")
    )

    wav_path = OUT_DIR / f"{safe_name}_artificial_{speaker_id}_{mic_id}.wav"
    rir_path = OUT_DIR / f"{safe_name}_rir_{speaker_id}_{mic_id}.wav"

    sf.write(wav_path, artificial, FS_TARGET, subtype="PCM_16")
    sf.write(rir_path, rir / (np.max(np.abs(rir)) + 1e-12), FS_TARGET, subtype="FLOAT")

    rows.append({
        "utterance_id": utterance_id,
        "input_condition": "artificial_reverb",
        "path_wav": str(wav_path),
        "clean_reference_path": str(clean_path),
        "fs": FS_TARGET,
        "duration_sec": len(artificial) / FS_TARGET,
        "target_rt60": RT60_TARGET,
        "measured_rt60": measured_rt60,
        "room_x_m": ROOM_DIM[0],
        "room_y_m": ROOM_DIM[1],
        "room_z_m": ROOM_DIM[2],
        "speaker_playback": speaker_id,
        "microphone": mic_id,
        "speaker_x_m": SPEAKERS[speaker_id][0],
        "speaker_y_m": SPEAKERS[speaker_id][1],
        "speaker_z_m": SPEAKERS[speaker_id][2],
        "mic_x_m": MICS[mic_id][0],
        "mic_y_m": MICS[mic_id][1],
        "mic_z_m": MICS[mic_id][2],
        "rir_path": str(rir_path),
        "wall_energy_absorption": e_absorption,
        "max_order": max_order,
    })

artificial_df = pd.DataFrame(rows)
artificial_df.to_csv(OUT_TSV, sep="\t", index=False)

print("Saved:", OUT_TSV)
print("Number of artificial reverberant files:", len(artificial_df))
print()
print("Measured RT60 summary:")
print(artificial_df["measured_rt60"].describe())
print()
print("Speaker/mic counts:")
print(artificial_df.groupby(["speaker_playback", "microphone"]).size())