import numpy as np
from skimage.util import img_as_float, img_as_ubyte
import pywt
from anscombe_transform import anscombe_transform, inverse_anscombe_transform
from utility import thresholdScaling, quantize


# Haar Wavelet
# denoised_image_haar = wavelet_denoise(noisy_image, wavelet='haar', level=2, threshold=0.05)

# Biorthogonal 5/3 Wavelet
# denoised_image_bior53 = wavelet_denoise(noisy_image, wavelet='bior1.3', level=2, threshold=0.05)

# Biorthogonal 9/7 Wavelet
# denoised_image_bior97 = wavelet_denoise(noisy_image, wavelet='bior4.4', level=2, threshold=0.05)

def count_nonzero_coefficients(coeffs_thresh):
    nonzero_count = 0
    nonzero_count += np.count_nonzero(coeffs_thresh[0])
    for detail_level in coeffs_thresh[1:]:
        for detail in detail_level:
            nonzero_count += np.count_nonzero(detail)
    return nonzero_count

def denoise_image_with_wavelet(image, wavelet='haar', level=3, threshold=10, quantizing=10):

    threshold = thresholdScaling(threshold)
    image = img_as_float(image)

    coeffs = pywt.wavedec2(image, wavelet=wavelet, level=level)
    print(count_nonzero_coefficients(coeffs))
    coeffs_thresh = [coeffs[0]]
    for detail_level in coeffs[1:]:
        coeffs_thresh.append(tuple(
            np.where(np.abs(detail) >= threshold, np.floor(quantizing*detail)/quantizing, 0) for detail in detail_level
        ))
    print(count_nonzero_coefficients(coeffs_thresh))
    denoised_image = pywt.waverec2(coeffs_thresh, wavelet)
    denoised_image = np.clip(denoised_image, 0, 1)

    return img_as_ubyte(denoised_image)