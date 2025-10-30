import numpy as np
from scipy.linalg import hadamard
from skimage.util import img_as_float, img_as_ubyte
from utility import thresholdScaling, quantize

from anscombe_transform import anscombe_transform, inverse_anscombe_transform

def count_nonzero_coefficients(dct_coefficients):
    return np.count_nonzero(dct_coefficients)

def pad_to_power_of_two(image):
    """Pad the image to the next power of 2 in both dimensions."""
    h = image.shape[0]
    w = image.shape[1]
    new_h = 2 ** int(np.ceil(np.log2(h)))
    new_w = 2 ** int(np.ceil(np.log2(w)))
    padded_image = np.zeros((new_h, new_w), dtype=image.dtype)
    padded_image[:h, :w] = image
    return padded_image, (h, w)


def crop_to_original_size(image, original_shape):
    """Crop the image back to its original dimensions."""
    h, w = original_shape
    return image[:h, :w]


def walsh_hadamard_transform(image):
    h, w = image.shape
    H_h = hadamard(h) / np.sqrt(h)
    H_w = hadamard(w) / np.sqrt(w)
    return H_h @ image @ H_w.T

def inverse_walsh_hadamard_transform(transformed_image):
    h, w = transformed_image.shape
    H_h = hadamard(h) / np.sqrt(h)
    H_w = hadamard(w) / np.sqrt(w)
    return H_h @ transformed_image @ H_w.T


def denoise_image_with_wht(image, threshold=10, quantizing=10):

    threshold = thresholdScaling(threshold)
    image = img_as_float(image)

    padded_image, original_shape = pad_to_power_of_two(image)
    padded_image = anscombe_transform(padded_image)
    wht_image = walsh_hadamard_transform(padded_image)

    print(count_nonzero_coefficients(wht_image))
    wht_image[np.abs(wht_image) <= threshold] = 0
    wht_image = np.vectorize(quantize)(wht_image, quantizing)
    print(count_nonzero_coefficients(wht_image))

    inverse_wht_image = inverse_walsh_hadamard_transform(wht_image)
    inverse_wht_image = inverse_anscombe_transform(inverse_wht_image)

    cropped_image = crop_to_original_size(inverse_wht_image, original_shape)
    cropped_image = np.clip(cropped_image, 0, 1)

    return img_as_ubyte(cropped_image)
