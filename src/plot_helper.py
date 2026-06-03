import h5py
import numpy as np
import scipy.signal as signal
import os
import matplotlib.pyplot as plt
import seaborn as sns

def plot_encoding(x, sr, encoded_waveform, plot_name, time_range=None, min_abs_amplitude=0.001, x_reconstructed=None, show=True,
              dictionary=None, N_highlights=0, poster=False,
              output_path='../plots'):
    """
    Plot waveform and encoding scatterplot.

    Parameters:
        x: The original waveform.
        sr: Sampling rate.
        encoded_waveform (list of tuples): Each tuple is (dictionary_element, amplitude, sample_nbr).
        time_range (tuple): (start_time, end_time) in seconds. You can use this to zoom in on the plot.
        min_abs_amplitude (float): Minimum absolute amplitude for an encoding event to be included.
        x_reconstructed: the reconstructed waveform
        show: whether or not to use plt.show()
        dictionary: you can supply the dictionary to order the kernels per centroid instead of number
        N_highlights: you can highlight a few kernels in particular
        poster: True/False, basically increases the size of the plot
    """

    os.makedirs(output_path, exist_ok=True)

    # Time axis for full signal
    time_axis = np.arange(len(x)) / sr
    time_axis = time_axis

    # Unpack time range
    if time_range != None:
        t_start, t_end = time_range

        # Convert time range to sample indices
        s_start = int(t_start * sr)
        s_end = int(t_end * sr)

        # Extract waveform portion
        x_segment = x[s_start:s_end]
        t_segment = time_axis[s_start:s_end] * 1000
    else:
        x_segment = x
        s_start = 0
        s_end = len(x)
        t_segment = time_axis * 1000
        t_start = time_axis[0]
        t_end = time_axis[-1]
    t_start_ms = t_start * 1000
    t_end_ms = t_end * 1000

    # --- Collect data for scatter (activation) plot ---
    scatter_data = [
        (dict_elem, amp, sample)
        for dict_elem, amp, sample in encoded_waveform
        if (t_start <= sample / sr <= t_end) and (abs(amp) >= min_abs_amplitude)
    ]
    # Quick hack to always get all atoms (nice for plotting).
    for i in range(0, 32):
        scatter_data.append((i, 0, -1000))  # atom i, amplitude 0, time at -1000

    # ---- Set up the plots ---
    if poster:
        fig, axs = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)
        label_fontsize = 24
        tick_fontsize = 20
        title_fontsize = 28
        legend_fontsize = 18
    else:  # two-col paper
        fig, axs = plt.subplots(2, 1, figsize=(3.5, 2.0), sharex=True)  # width ~1 column
        label_fontsize = 10
        tick_fontsize = 8
        title_fontsize = 12
        legend_fontsize = 8

        # --- Plot 1: Waveform --
    # (1) Add some highlights. These are not labelled but show contribution of individual kernels.
    highlights = []
    if N_highlights > 0:
        # Sort by absolute amplitude (descending)
        sorted_data = sorted(scatter_data, key=lambda x: abs(x[1]), reverse=True)
        # Collect up to N_higlights highlights with unique dict_elems
        highlights = []
        seen = set()
        for dict_elem, amp, sample in sorted_data:
            if dict_elem not in seen:
                highlights.append((dict_elem, amp, sample))
                seen.add(dict_elem)
                seen.add(dict_elem + 1)
                seen.add(dict_elem + 2)
            if len(highlights) == N_highlights:
                break

    # (2) Add the plot of the original data
    sns.lineplot(x=t_segment, y=x_segment, ax=axs[0], label="original")

    # (3) Add the plot of the reconstructed waveform
    if x_reconstructed is not None:
        try:
            sns.lineplot(x=t_segment, y=x_reconstructed[s_start:s_end], ax=axs[0], label="reconstructed")
            axs[0].legend(fontsize=legend_fontsize)
        except:
            print("Warning in mp_utils.plot_encoding. The code does not yet support cutting off the encoding")

    # (4) Add the plot of the highlights (highlight = (dic_elem, amp, sample)
    for highlight in highlights:
        if dictionary:
            kernel_ax = highlight[1] * dictionary[highlight[0]].kernel
            time_ax = np.arange(0, len(kernel_ax)) / sr + highlight[2] / sr
            time_ax = time_ax * 1000
            sns.lineplot(x=time_ax, y=kernel_ax, ax=axs[0], color="green", alpha=0.6)
        else:
            print("Warning: to show highlights the dictionary should be provided!")

    # (5) Other stuff
    axs[0].set_ylabel("Amplitude", fontsize=label_fontsize)
    axs[0].grid(which="major", axis="both", linestyle="--", alpha=0.6)
    axs[0].tick_params(axis='both', which='major', labelsize=tick_fontsize)
    # axs[0].set_title("Selected Waveform Segment")


    # --- Plot 2: Scatterplot of encoding ---
    # scatter data was made before - scatter_data=[(dict_elem, amp, sample)] in range of amplitudes and time;
    if scatter_data:
        dict_elems, amps, samples = zip(*scatter_data)
        times = np.array(samples) / sr * 1000
        sizes = np.abs(amps) * 50  # scale for visibility
        ###
        if dictionary:
            centroid_freqs = [dictionary[elem].centroid_frequency for elem in dict_elems]
            sns.scatterplot(
                x=times,
                y=centroid_freqs,
                size=sizes,
                hue=centroid_freqs,  # or another identifier
                ax=axs[1],
                palette="deep",
                sizes=(100, 500),
                legend=False
            )
            axs[1].set_yscale("log")  # make y-axis logarithmic
            yticks = [500, 1000, 2000, 4000]
            # yticks = np.round(centroid_freqs)
            axs[1].set_yticks(yticks)
            axs[1].set_yticklabels([str(y) for y in yticks])
            # Enable grid for both axes
            axs[1].grid(which="major", axis="both", linestyle="--", alpha=0.6)
            axs[1].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            axs[1].set_ylabel("Centr. freq. [Hz]", fontsize=label_fontsize)
            axs[1].grid(True)
        else:
            # Map dictionary elements to unique atom numbers
            unique_atoms = {name: i for i, name in enumerate(sorted(set(dict_elems)))}
            atom_ids = [unique_atoms[name] for name in dict_elems]

            sns.scatterplot(
                x=times,
                y=atom_ids,
                size=sizes,
                hue=dict_elems,
                ax=axs[1],
                legend=False,
                palette="deep",
                sizes=(20, 200)
            )
            axs[1].set_ylabel("Auditory kernel #", fontsize=label_fontsize)
            axs[1].set_yticks(list(unique_atoms.values()))
            axs[1].set_yticklabels(list(unique_atoms.keys()))

        # axs[1].set_title("Encoding Events Scatterplot")
    else:
        axs[1].text(0.5, 0.5, "No events in selected range", ha='center', va='center')
        # axs[1].set_title("Encoding Events Scatterplot")

    axs[1].set_xlim(t_start_ms, t_end_ms)
    axs[1].set_xlabel("Time (ms)", fontsize=label_fontsize)
    plt.tight_layout()

    if(plot_name is None):
        print("Warning: no plot name provided, plot will not be saved!")
    else:
        filepath = os.path.join(output_path, plot_name)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filepath}")

    if show:
        plt.show()


def _to_mono(sig):
    """Convert (n,) or (n, nch) to mono (n,) by averaging channels."""
    sig = np.asarray(sig)
    if sig.ndim == 1:
        return sig
    return np.mean(sig, axis=1)

def plot_clean_and_reverb(clean_signal, reverb_signal, sr, out_name,
                          output_path='../plots/clean_vs_reverb', time_range=None,
                          show=True, trim_to_shorter=True, annotate_levels=True):
    """
    Plot clean (top) and reverbed (bottom) waveforms in one figure and save it.

    Args:
      clean_signal (np.array): clean signal to be plotted
      reverb_signal (np.array): reverbe signal to be plotted
      sr (int): sampling rate
      out_name (str): desired file name (png). If exists, unique_path will add (1), (2)...
      plots_dir (str or Path): directory to save; defaults to repo 'plots' relative to cwd.
      show (bool): whether to call plt.show().
      trim_to_shorter (bool): if True, trim the longer signal to the shorter; else pad with zeros.
    """

    os.makedirs(output_path, exist_ok=True)

    # convert to mono
    x_clean = _to_mono(clean_signal)
    x_reverb = _to_mono(reverb_signal)

    # handle time_range -> sample indices (same approach as plot_encoding)
    n1 = len(x_clean)
    n2 = len(x_reverb)
    total_dur = min(n1, n2) / sr  # fallback duration for default

    if time_range is not None:
        t_start, t_end = time_range
        if t_start < 0 or t_end <= t_start:
            raise ValueError("time_range must be (start, end) in seconds with 0 <= start < end")
        s_start = int(np.round(t_start * sr))
        s_end = int(np.round(t_end * sr))
    else:
        # default to full range based on whichever is longer; use start=0, end = max dur
        s_start = 0
        s_end = max(n1, n2)

    # clamp indices
    s_start = max(0, s_start)
    s_end = min(max(n1, n2), s_end)

    # slice or pad according to trim_to_shorter
    seg_clean = x_clean[s_start:s_end] if s_start < n1 else np.zeros(0)
    seg_reverb = x_reverb[s_start:s_end] if s_start < n2 else np.zeros(0)

    if trim_to_shorter:
        new_len = min(len(seg_clean), len(seg_reverb))
        seg_clean = seg_clean[:new_len]
        seg_reverb = seg_reverb[:new_len]
    else:
        new_len = max(len(seg_clean), len(seg_reverb))
        if len(seg_clean) < new_len:
            seg_clean = np.pad(seg_clean, (0, new_len - len(seg_clean)))
        if len(seg_reverb) < new_len:
            seg_reverb = np.pad(seg_reverb, (0, new_len - len(seg_reverb)))

    if len(seg_clean) == 0 or len(seg_reverb) == 0:
        raise RuntimeError("Selected time range produced empty segments for clean or reverb.")

    t_ms = np.arange(len(seg_clean)) / sr * 1000.0

    #Plotting
    if True:  # style block; adapt to the rest of your module's style
        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
        label_fontsize = 12
        tick_fontsize = 10
        legend_fontsize = 10

    sns.lineplot(x=t_ms, y=seg_clean, ax=axs[0], label="clean", linewidth=0.6)
    axs[0].set_ylabel("Amplitude", fontsize=label_fontsize)
    axs[0].grid(which="major", linestyle="--", alpha=0.5)
    axs[0].legend(fontsize=legend_fontsize)

    sns.lineplot(x=t_ms, y=seg_reverb, ax=axs[1], label="reverb", color='C1', linewidth=0.6)
    axs[1].set_ylabel("Amplitude", fontsize=label_fontsize)
    axs[1].set_xlabel("Time (ms)", fontsize=label_fontsize)
    axs[1].grid(which="major", linestyle="--", alpha=0.5)
    axs[1].legend(fontsize=legend_fontsize)

    # optional annotations for RMS / peak
    def _rms(x):
        return float(np.sqrt(np.mean(x ** 2))) if len(x) > 0 else 0.0

    def _peak(x):
        return float(np.max(np.abs(x))) if len(x) > 0 else 0.0

    if annotate_levels:
        txt = (f"clean: RMS={_rms(seg_clean):.3f}, peak={_peak(seg_clean):.3f}\n"
               f"reverb: RMS={_rms(seg_reverb):.3f}, peak={_peak(seg_reverb):.3f}")
        axs[0].text(0.99, 0.95, txt, transform=axs[0].transAxes, ha='right', va='top',
                    fontsize=8, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))

    plt.tight_layout()

    fig.savefig(os.path.join(output_path, out_name), dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def plot_kernel_usage_scatter(encoded_waveform, dictionary=None, kernel_file=None,
                              plot_name="kernel_usage_scatter.png",
                              output_path='../plots/kernel_usage', show=True):
    """
    Scatter plot: centroid frequency (y-axis) vs. kernel usage count (x-axis, size of marker).
    """

    os.makedirs(output_path, exist_ok=True)

    # Count kernel usage
    kernel_counts = {}
    for dict_elem, amp, sample in encoded_waveform:
        kernel_counts[dict_elem] = kernel_counts.get(dict_elem, 0) + 1

    # Get all kernel indices (0-31) and their counts
    all_indices = list(range(32))
    counts = [kernel_counts.get(i, 0) for i in all_indices]

    # Extract centroid frequencies for coloring (if dictionary available)
    if dictionary is not None:
        centroid_freqs = [dictionary[i].centroid_frequency for i in all_indices]
        # Normalize frequencies to [0, 1] for colormap
        freq_min, freq_max = min(centroid_freqs), max(centroid_freqs)
        norm_freqs = [(f - freq_min) / (freq_max - freq_min) for f in centroid_freqs]
        colors = plt.cm.viridis(norm_freqs)
    else:
        colors = 'steelblue'

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 6))

    # Bar plot
    bars = ax.bar(all_indices, counts, color=colors, edgecolor='black', linewidth=0.5)

    ax.set_xlabel("Kernel Index", fontsize=13, fontweight='bold')
    ax.set_ylabel("Usage Count", fontsize=13, fontweight='bold')
    ax.set_title("Kernel Usage in Encoding", fontsize=14, fontweight='bold')
    ax.set_xticks(all_indices)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.set_ylim(0, 150)

    # Add colorbar if dictionary available
    if dictionary is not None:
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis,
                                   norm=plt.Normalize(vmin=min(centroid_freqs),
                                                      vmax=max(centroid_freqs)))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label("Centroid Frequency [Hz]", fontsize=11)

    plt.tight_layout()

    fig.savefig(os.path.join(output_path, plot_name), dpi=300, bbox_inches='tight')
    print(f"Kernel usage plot saved to {os.path.join(output_path, plot_name)}")
    if show:
        plt.show()
    plt.close(fig)

    # Compute stats
    total_activations = sum(counts)
    unique_kernels = sum(1 for c in counts if c > 0)

    stats = {
        'total_activations': total_activations,
        'unique_kernels_used': unique_kernels,
        'usage_counts': dict(kernel_counts)
    }

    print(f"\n=== Kernel Usage Statistics ===")
    print(f"Total activations: {total_activations}")
    print(f"Unique kernels used: {unique_kernels}/32")
    print(f"Kernel usage breakdown: {kernel_counts}")

    return stats


def plot_dictionary_elements(dictionary, title=None, show=True, sample_rate=None):
    if len(dictionary) <= 32:
        fig, axes = plt.subplots(4, 8, figsize=(12, 6))
        plt.subplots_adjust(wspace=0.3, hspace=0.3)
    elif len(dictionary) <= 64:
        fig, axes = plt.subplots(8, 8, figsize=(12, 6))
        plt.subplots_adjust(wspace=0.3, hspace=0.3)
    elif len(dictionary) <= 80:
        fig, axes = plt.subplots(10, 8, figsize=(12, 6))
        plt.subplots_adjust(wspace=0.3, hspace=0.3)
    else:
        fig, axes = plt.subplots(16, 8, figsize=(12, 6))
        plt.subplots_adjust(wspace=0.3, hspace=0.3)

    for i, ax in enumerate(axes.flat):
        if i < len(dictionary):
            kernel = dictionary[i].kernel
            ax.plot(kernel)

            # Add some text indicating the length of the kernel
            kernel_length = len(kernel)
            if sample_rate is not None:
                kernel_duration = 1000 * kernel_length / sample_rate
                ax.text(0.5, 0.9, f"{kernel_duration:.2f} ms", fontsize=8, color='red', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.9, f"{kernel_length} samples", fontsize=8, color='red', transform=ax.transAxes)

        ax.axis('off')  # Remove axis labels and ticks

    plt.tight_layout()
    if title is not None:
        fig.suptitle(title, fontsize=12, y=1.02)
    if show:
        plt.show()
    return