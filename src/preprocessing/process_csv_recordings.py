from pathlib import Path
import pandas as pd



"""Process and expand an the original recording CSV into per-microphone 
metadata and create train/test splits. 
Reads an input CSV (expects columns: clean_path, recorded_path, playback_channel), 
optionally rewrites clean file paths, determines TRAIN/TEST from the clean path, 
and converts each 4-channel recording entry into four single-microphone rows 
using configured reverberant dataset roots and mic/speaker coordinates. 
Writes an expanded CSV, separate TRAIN/TEST CSVs, prints summary and 
missing-file examples, and (at the end) creates a balanced sampled 
subset CSV for quick experiments. Configure paths at the top of the file."""
# ============================================================
# CONFIGURATION — CHANGE THESE PATHS
# ============================================================

OLD_CSV = Path("recording_log.csv")
OUT_CSV = Path("recording_log_expanded_mics.csv")

OUT_TRAIN_CSV = Path("natural_reverb_train_metadata.csv")
OUT_TEST_CSV = Path("natural_reverb_test_metadata.csv")

# If clean paths also changed, set these.
# Example old clean path:
# /home/insy/Documents/rares/TIMIT/TRAIN/DR1/...
#
# Example new clean root:
# C:/patrut/Project/TIMIT
#
# If you do NOT want to update clean paths, set both to None.


# Example:
OLD_CLEAN_ROOT = "/home/insy/Documents/rares/TIMIT"
NEW_CLEAN_ROOT = Path("C:\\patrut\\TIMIT16kHz\\TIMIT16kHz")

REVERB_TRAIN_ROOT = Path(
    "C:/patrut/Project/rp_efficient_auditory_coding_reverberation/data_set/TRAIN_reverbed_TIMIT_16khz"
)

REVERB_TEST_ROOT = Path(
    "C:/patrut/Project/rp_efficient_auditory_coding_reverberation/data_set/TEST_reverbed_TIMIT_16khz"
)


# ============================================================
# ROOM SETUP METADATA
# ============================================================

MIC_POSITIONS = {
    1: (133, 250, 140),
    2: (350, 182, 110),
    3: (183, 450, 190),
    4: (135, 600, 115),
}

SPEAKER_POSITIONS = {
    1: (83, 350, 100),
    2: (300, 330, 100),
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_path_string(path: str) -> str:
    """Convert Windows backslashes to forward slashes for safer string matching."""
    return str(path).replace("\\", "/")


def get_split_from_clean_path(clean_path: str) -> str:
    """
    Determine whether the sample belongs to TRAIN or TEST
    based on the clean TIMIT path.
    """
    path_upper = normalize_path_string(clean_path).upper()

    if "/TRAIN/" in path_upper:
        return "TRAIN"
    if "/TEST/" in path_upper:
        return "TEST"

    raise ValueError(f"Could not determine TRAIN/TEST from clean path: {clean_path}")


def update_clean_path(old_clean_path: str) -> str:
    """
    Update the clean path if OLD_CLEAN_ROOT and NEW_CLEAN_ROOT are provided.
    Otherwise, return the original clean path.
    """
    if OLD_CLEAN_ROOT is None or NEW_CLEAN_ROOT is None:
        return old_clean_path

    old_clean_path_norm = normalize_path_string(old_clean_path)
    old_root_norm = normalize_path_string(OLD_CLEAN_ROOT)

    if not old_clean_path_norm.startswith(old_root_norm):
        raise ValueError(
            f"Clean path does not start with OLD_CLEAN_ROOT:\n"
            f"clean_path: {old_clean_path}\n"
            f"OLD_CLEAN_ROOT: {OLD_CLEAN_ROOT}"
        )

    relative = old_clean_path_norm.replace(old_root_norm, "", 1).lstrip("/")
    return str(NEW_CLEAN_ROOT / relative)


def get_speaker_number(row) -> int:
    """
    Get speaker/playback channel from the old CSV.

    Expected old column:
    playback_channel = 1 or 2
    """
    if "playback_channel" not in row:
        raise KeyError("Expected column 'playback_channel' in the CSV.")

    return int(row["playback_channel"])


def convert_old_recording_path(old_recorded_path: str, clean_path: str, mic: int) -> str:
    """
    Convert old 4-channel recording path to new single-microphone path.

    Old example:
        recordings/reverb_20260513_173439_ch1_SX228.WAV

    New TEST mic 1 example:
        C:/patrut/Project/rp_efficient_auditory_coding_reverberation/data_set/
        TEST_reverbed_TIMIT_16khz/reverb_20260513_173439_ch1_SX228_ch1.wav

    The first 'ch1' in the filename is the playback speaker/channel.
    The final '_ch1', '_ch2', '_ch3', '_ch4' is the microphone channel.
    """
    split = get_split_from_clean_path(clean_path)

    root = REVERB_TRAIN_ROOT if split == "TRAIN" else REVERB_TEST_ROOT

    old_stem = Path(old_recorded_path).stem
    new_filename = f"{old_stem}_ch{mic}.wav"

    return str(root / new_filename)


# ============================================================
# MAIN PROCESSING
# ============================================================

def expand_recording_log():
    df = pd.read_csv(OLD_CSV)

    required_columns = {
        "clean_path",
        "recorded_path",
        "playback_channel",
    }

    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise KeyError(f"Missing required columns in CSV: {missing_columns}")

    expanded_rows = []

    for _, row in df.iterrows():
        old_clean_path = row["clean_path"]
        old_recorded_path = row["recorded_path"]

        split = get_split_from_clean_path(old_clean_path)
        clean_path_new = update_clean_path(old_clean_path)

        speaker_number = get_speaker_number(row)
        speaker_label = f"S{speaker_number}"

        sx, sy, sz = SPEAKER_POSITIONS[speaker_number]

        for mic in range(1, 5):
            mx, my, mz = MIC_POSITIONS[mic]

            new_row = row.to_dict()

            new_row["original_split"] = split
            new_row["clean_path"] = clean_path_new

            new_row["recorded_path"] = convert_old_recording_path(
                old_recorded_path=old_recorded_path,
                clean_path=old_clean_path,
                mic=mic,
            )

            new_row["speaker_playback"] = speaker_label
            new_row["microphone"] = f"ch{mic}"

            new_row["speaker_x_cm"] = sx
            new_row["speaker_y_cm"] = sy
            new_row["speaker_z_cm"] = sz

            new_row["mic_x_cm"] = mx
            new_row["mic_y_cm"] = my
            new_row["mic_z_cm"] = mz

            expanded_rows.append(new_row)

    out = pd.DataFrame(expanded_rows)

    if "playback_channel" in out.columns:
        out = out.drop(columns=["playback_channel"])

    out.to_csv(OUT_CSV, index=False)

    train_df = out[out["original_split"] == "TRAIN"]
    test_df = out[out["original_split"] == "TEST"]

    train_df.to_csv(OUT_TRAIN_CSV, index=False)
    test_df.to_csv(OUT_TEST_CSV, index=False)

    print(f"Saved expanded CSV to: {OUT_CSV}")
    print(f"Saved TRAIN CSV to: {OUT_TRAIN_CSV}")
    print(f"Saved TEST CSV to: {OUT_TEST_CSV}")

    print()
    print(f"Old rows: {len(df)}")
    print(f"New rows: {len(out)}")
    print(f"TRAIN rows: {len(train_df)}")
    print(f"TEST rows: {len(test_df)}")

    print()
    print("Checking whether files exist...")

    missing_clean = out[~out["clean_path"].map(lambda p: Path(p).exists())]
    missing_reverb = out[~out["recorded_path"].map(lambda p: Path(p).exists())]

    print(f"Missing clean files: {len(missing_clean)}")
    print(f"Missing reverb files: {len(missing_reverb)}")

    if len(missing_clean) > 0:
        print()
        print("Example missing clean paths:")
        for path in missing_clean["clean_path"].head(5):
            print(path)

    if len(missing_reverb) > 0:
        print()
        print("Example missing reverb paths:")
        for path in missing_reverb["recorded_path"].head(5):
            print(path)

# if __name__ == "__main__":
#     expand_recording_log()

# print("Done.")

#########################################
#Create smaller training subset for quick experiments
###########################################

INPUT_CSV = Path("../../csv_files/recordings_csv/natural_reverb_train_metadata.csv")
OUTPUT_CSV = Path("../../csv_files/recordings_csv/natural_reverb_train_subset.csv")

N_PER_GROUP = 600  # start small first

df = pd.read_csv(INPUT_CSV)

# Keep only rows where the recorded file exists
df = df[df["recorded_path"].map(lambda p: Path(p).exists())]

# Balanced subset across speaker and microphone
subset = (
    df.groupby(["speaker_playback", "microphone"], group_keys=False)
      .sample(n=min(N_PER_GROUP, df.groupby(["speaker_playback", "microphone"]).size().min()), random_state=42)
)

subset.to_csv(OUTPUT_CSV, index=False)

print(f"Saved subset to {OUTPUT_CSV}")
print(f"Number of rows: {len(subset)}")
print(subset[["recorded_path", "speaker_playback", "microphone"]].head())