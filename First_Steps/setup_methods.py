import h5py
import numpy as np
import scipy.signal as signal
import os
from concurrent.futures import ThreadPoolExecutor
import matplotlib.pyplot as plt
import seaborn as sns


# -------------------------------------------------------------------------
# Portions of this file (functions and classes) are derived from
# "Auditory Kernels" by D. de Groot:
#   https://gitlab.ewi.tudelft.nl/ddegroot/rp2026q4-auditory-kernels
#
# Source: Jupyter notebook and supporting code used in that repository.
# -------------------------------------------------------------------------

class Kernel:
    """
    A class to represent a kernel .

    Attributes:
        kernel (numpy.ndarray): A 1D array representing the kernel values.

    Methods:
        __repr__(): Returns a string representation of the Kernel object.

        center_frequency(fs=16000): Computes the center frequency of the kernel using frequency response.
            fs (int): Sampling frequency in Hz. Default is 16000 Hz.
    """

    def __init__(self, kernel):
        self.kernel = np.asarray(kernel, dtype=np.float64)  # The actual kernel (1D array)

    def __repr__(self):
        return f"Kernel(kernel={self.kernel})"

    @property
    def center_frequency(self, fs=16000):
        # This is a bit of a lazy approach to getting the center frequency. Librosa has a centroid frequency function which might be more appropriate.
        w, h = signal.freqz(self.kernel, worN=max(len(self.kernel), 2048), fs=fs)  # w in Hz
        mag_db = 20 * np.log10(np.maximum(abs(h), 1e-10))
        peak_idx = np.argmax(mag_db)
        center_freq = w[peak_idx]
        return center_freq

    @property
    def centroid_frequency(self, fs=16000):
        """
        Computes the spectral centroid (magnitude-weighted center frequency)
        of the filter kernel's frequency response.

        Args:
            fs (int): Sampling frequency in Hz.

        Returns:
            float: The centroid frequency in Hz.
        """
        # Compute the frequency response of the kernel
        w, h = signal.freqz(self.kernel, worN=max(len(self.kernel), 2048), fs=fs)
        mag = np.abs(h)

        # Avoid division by zero
        if np.sum(mag) == 0:
            return 0.0

        # Magnitude-weighted average frequency
        centroid = np.sum(w * mag) / np.sum(mag)
        return centroid
    

def create_dictionary(*kernels):
    dictionary = []
    for i, kernel in enumerate(kernels):
        dictionary.append(Kernel(kernel))
    return dictionary
    
    
def create_dictionary_from_JLD2(filepath, sorting = None, max_pos = False, align_peaks = False):
    """
    Create a dictionary from a JLD2 file containing kernels.
    NOTE: Atm the gradient and abs_amp are not imported from the JLD2 file.
    Parameters:
        filepath (str): Path to the JLD2 file.

    Returns:
        list: A list of Kernel objects representing the kernels in the JLD2 file.
    """

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    dictionary = []
    with h5py.File(filepath, "r") as f:
        kernels = f["kernels"][:]  # Load dataset

        for kernel_entry in kernels:
            kernel_obj = f[kernel_entry]  # First dereference
            kernel_ref = kernel_obj["kernel"]  # Get kernel reference

            if isinstance(kernel_ref, h5py.Reference):  # Ensure it's a reference
                kernel_data = f[kernel_ref][:]  # Second dereference to get actual data
            else:
                kernel_data = kernel_ref[:]  # If it's already data, just extract it

            # Normalize the kernel
            kernel_data = kernel_data / np.linalg.norm(kernel_data)

            if max_pos:
                # Ensure the maximum value is positive
                if np.abs(np.min(kernel_data)) > np.abs(np.max(kernel_data)):
                    kernel_data = -kernel_data

            # Create a Kernel object
            dictionary.append(Kernel(kernel_data))

    dictionary = sort_dictionary(dictionary, sorting)

    if align_peaks:
        max_centroid = 1200

        target_idx = max(np.argmax(np.abs(k.kernel)) 
                         for k in dictionary 
                         if k.centroid_frequency <= max_centroid
                        )

        for kernel in dictionary:
            if kernel.centroid_frequency > max_centroid:
                continue  # Skip kernels with centroid frequency above the threshold
            k = kernel.kernel

            peak_idx = np.argmax(np.abs(k))
            shift = target_idx - peak_idx

            if shift > 0:
                # shift right → pad on the left
                k_aligned = np.pad(k, (shift, 0), mode='constant')
            elif shift < 0:
                # shift left → pad on the right
                k_aligned = np.pad(k, (0, -shift), mode='constant')
            else:
                k_aligned = k

            kernel.kernel = k_aligned
    return dictionary


def create_gammatone_dictionary(num_filters=128, fs=16000, f_min=50, f_max=7500, threshold_value=0.01):
    """
    Create a dictionary of gammatone filters spaced linearly on an ERB-rate scale.

    Parameters:
        num_filters (int): Number of gammatone filters.
        fs (float): Sampling frequency in Hz.
        f_min (float): Minimum center frequency in Hz.
        f_max (float): Maximum center frequency in Hz.
        duration (float): Duration of the filters in seconds.
        threshold_value (float): Threshold value for removing small values from the filters.
    Returns:
        list: A list of Kernel objects representing the gammatone filters.
    """

    # Generate center frequencies spaced linearly on an ERB-rate scale
    erb_min = 21.4 * np.log10(4.37e-3 * f_min + 1)
    erb_max = 21.4 * np.log10(4.37e-3 * f_max + 1)
    erb_space = np.linspace(erb_min, erb_max, num_filters)
    center_frequencies = (10 ** (erb_space / 21.4) - 1) / 4.37e-3

    # Create gammatone filters
    dictionary = []
    for cf in center_frequencies:
        kernel, _ = signal.gammatone(cf, 'fir', 4, fs=fs, numtaps=round(0.1*fs))
        threshold = threshold_value * np.max(np.abs(kernel))
        valid_indices = np.where(np.abs(kernel) > threshold)[0]
        if valid_indices.size > 0:
            kernel = kernel[:valid_indices[-1] + 1]
        kernel = kernel/np.linalg.norm(kernel)
        dictionary.append(Kernel(kernel))
    return dictionary


def sort_dictionary(dictionary, sorting="centroid_frequency"):
    if sorting == None:
        return dictionary
    elif sorting == "centroid_frequency":
        sorted_dict = sorted(dictionary, key=lambda x: x.centroid_frequency)
        return sorted_dict
    elif sorting == "center_frequency":
        sorted_dict = sorted(dictionary, key=lambda x: x.center_frequency)
        return sorted_dict
    elif sorting == "length":
        print(dictionary[1].kernel.size)
        sorted_dict = sorted(dictionary, key=lambda x: x.kernel.size)
        return sorted_dict
    else: 
        print("Warning (in mp_utils.sort_dictionary): Invalid sorting condition specified. Returning unsorted dictionary.")
        return dictionary


def pad_dictionary(dictionary, target_length=None):
    """
    Pad the kernels in the dictionary to a target length.

    Parameters:
        dictionary (list): List of Kernel objects.
        target_length (int): The length to which each kernel should be padded.

    Returns:
        list: A list of padded Kernel objects.
    """
    # Calculate the maximum length of kernels in the dictionary
    if target_length is None:  
        print("No target length provided, calculating from dictionary.")
        target_length = max(len(kernel.kernel) for kernel in dictionary)
    
    padded_dictionary = []
    for kernel in dictionary:
        if len(kernel.kernel) < target_length:
            padding = np.zeros(target_length - len(kernel.kernel))
            padded_kernel = np.concatenate((kernel.kernel, padding))
        elif len(kernel.kernel) == target_length:
            padded_kernel = kernel.kernel
        else:
            print(f"Warning: Truncating kernel from length {len(kernel.kernel)} to {target_length}.")
            padded_kernel = kernel.kernel[:target_length]  # Truncate if longer than target_length

        padded_dictionary.append(Kernel(padded_kernel))
    return padded_dictionary


def plot_dictionary_elements(dictionary, title = None, show=True, sample_rate = None):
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
    
    
    
"""
Set of functions for computing matching pursuit based encoding
    - correlation: Compute the cross-correlation between a signal and a dictionary element.
    - matching_pursuit_iter: Perform one iteration of the Matching Pursuit algorithm.
    - matching_pursuit: Perform the Matching Pursuit algorithm to encode a waveform using a given dictionary.
    - short_time_matching_pursuit: A version of matching pursuit that operates on short time segments of the waveform. Can likely be optimised further
"""
def correlation(x, Di):
    #y = signal.correlate(x, Di, mode='valid')
    y = np.correlate(x, Di, mode='valid')  # Use numpy for cross-correlation (this appears to be faster than scipy)
    return y


def matching_pursuit_iter(dictionary, x_res):
    """
    Perform one iteration of the Matching Pursuit algorithm.

    This function identifies the best matching kernel from a dictionary to approximate
    the residual signal `x_res`, updates the residual by subtracting the contribution
    of the selected kernel, and returns the updated residual along with details of the match.

    Args:
        dictionary (list): A list of elements, where each element contains a `kernel` attribute
            representing a signal kernel.
        x_res (numpy.ndarray): The residual signal to be approximated.

    Returns:
        tuple: A tuple containing:
            - x_res (numpy.ndarray): The updated residual signal after subtracting the selected kernel.--> !!!x_res is not actually returned, but modified in place!!!
            - ampMax (float): The amplitude of the selected kernel at the best match location.
            - indxMax (int): The index in the residual signal where the best match occurs.
            - dicElement (int): The index of the selected kernel in the dictionary.

    Notes:
        - The function uses a ThreadPoolExecutor to parallelize the computation of cross-correlations
          for each kernel in the dictionary.
        - The kernel with the maximum absolute cross-correlation value is selected.
        - The residual signal is updated by subtracting the scaled kernel at the best match location.

    Example:
        dictionary = [KernelObject1, KernelObject2, ...]
        x_res = np.array([...])
        updated_res, amp, index, kernel_index = matching_pursuit_iter(dictionary, x_res)
    """
    def process_element(index, element):
        x_corr = correlation(x_res, element.kernel)  # Compute the cross-correlation
        indxMax_tmp = np.argmax(abs(x_corr))  # Find the location where the max abs value is largest
        ampMax_tmp = x_corr[indxMax_tmp]  # Find the corresponding amplitude
        return ampMax_tmp, indxMax_tmp, index

    results = []
    if len(x_res) > 2000: # A random guess to determine if we should use multithreading. There are different types of threadpool, so maybe a different one is more appropriate
        max_threads = 8
        with ThreadPoolExecutor(max_workers=max_threads) as executor:
            futures = [executor.submit(process_element, i, element) for i, element in enumerate(dictionary)]
            for future in futures:
                results.append(future.result())
    else:   # dont use multithreading if the signal is small
        for i, element in enumerate(dictionary):
            ampMax_tmp, indxMax_tmp, index = process_element(i, element)
            results.append((ampMax_tmp, indxMax_tmp, index))
            
    # Find the kernel element with the maximum value
    ampMax, indxMax, dicElement = max(results, key=lambda x: abs(x[0]))

    # Subtract the kernel from the residual
    x_res[indxMax:indxMax + len(dictionary[dicElement].kernel)] -= ampMax * dictionary[dicElement].kernel
    return ampMax, indxMax, dicElement


def matching_pursuit(dictionary, x, stop_type, stop_condition):
    """
    Perform the Matching Pursuit algorithm to encode a waveform using a given dictionary.
    Parameters:
    ----------
    dictionary : list
        A list of elements where each element has a `.kernel` attribute representing the kernel.
    x : numpy.ndarray
        The input waveform that needs to be encoded.
    stop_type : str
        The stopping criterion type. Can be either:
        - "amplitude": Stops when the maximum amplitude of the selected kernel is below `stop_condition`.
        - "iterations": Stops after a specified number of iterations.
    stop_condition : float or int
        The value for the stopping criterion:
        - If `stop_type` is "amplitude", this is the amplitude threshold (e.g., 0.1).
        - If `stop_type` is "iterations", this is the maximum number of iterations (e.g., 100).
    Returns:
    -------
    encoded_waveform : list of tuples
        A list of tuples where each tuple contains:
        - dic_element: The dictionary element selected in the iteration.
        - amplitude: The amplitude of the selected dictionary element.
        - time_index: The time index where the dictionary element is applied.
    x_res : numpy.ndarray
        The residual waveform after encoding.
    Notes:
    -----
    - The algorithm iteratively selects dictionary elements that best match the residual signal.
    - The residual signal is updated in each iteration by subtracting the contribution of the selected element.
    - The loop terminates based on the specified stopping criterion or when the residual norm is below a small threshold (1e-8).
    - If an invalid `stop_type` is provided, the function will print an error message and terminate the loop.
    """

    x_res = x.copy()
    encoded_waveform = []
    
    count = 1
    while True:
        ampMax, indxMax, dicElement = matching_pursuit_iter(dictionary, x_res) # x_res is modified in place
        encoded_waveform.append((dicElement, ampMax, indxMax))
        
        # Check stop condition
        count +=1 
        if stop_type == 'abs_amplitude': 
            if (abs(ampMax) < stop_condition) or (np.linalg.norm(x_res) < 1e-9):
                break
        elif stop_type == 'amplitude':
            print("Warning (matching_pursuit): 'amplitude' stop condition not working at the moment. Breaking the loop")
        elif stop_type == 'iterations':
            if (count > stop_condition) or (np.linalg.norm(x_res) < 1e-9): #1e-9 is somewhat arbitrary. Consider adding it as parameter
                break
        else:
            print("Warning (matching_pursuit): Invalid stop condition specified. Breaking the loop")
            break
    return encoded_waveform, x_res  


def reconstruct_iter(indx, kernel, amp, reconstructed_waveform, output_length, npad):
    indx = indx + npad
    if indx < 0:
        print("need to define lower edgecase. Amp ", amp, "Indx undershoot: ", indx)
    elif indx+len(kernel) > output_length:
        print("Need to define upper edgecase. Amp ", amp,  "Indx overshoot: ", indx + len(kernel) - output_length)
    else:
        reconstructed_waveform[indx:indx+len(kernel)] += amp*kernel
    return reconstructed_waveform

def reconstruct(dictionary, encoded_waveform, output_length = None, npad = 0):
    if output_length == None:
        print("Should implement a way to get an output_length here (mp_utils.reconstruct)")
    
    reconstructed_waveform = np.zeros(2*npad + output_length)
    output_length = output_length + 2*npad
    
    for (dicElement, amp, indx) in encoded_waveform:  
        kernel = dictionary[dicElement].kernel
        reconstructed_waveform = reconstruct_iter(indx, kernel, amp, reconstructed_waveform, output_length, npad)
        
    #reconstructed_waveform = reconstructed_waveform[npad:-npad]
    return reconstructed_waveform