from scipy.fftpack import dct, idct
import numpy as np
from anscombe_transform import anscombe_transform, inverse_anscombe_transform
from skimage.util import img_as_float, img_as_ubyte
from utility import quantize, thresholdScaling

def descrete_cosine_transform(image):
    return dct(dct(image, norm='ortho').T, norm='ortho')

def inverse_descrete_cosine_transform(image):
    return idct(idct(image, norm='ortho').T, norm='ortho')

def count_nonzero_coefficients(dct_coefficients):
    return np.count_nonzero(dct_coefficients)


def denoise_image_with_dct(image, threshold=10, quantizing=10):

    threshold = thresholdScaling(threshold)
    image = img_as_float(image)

    anscombe_image = anscombe_transform(image)
    dct_image = descrete_cosine_transform(anscombe_image)

    print(count_nonzero_coefficients(dct_image))
    dct_image[np.abs(dct_image) < threshold] = 0
    dct_image = np.vectorize(quantize)(dct_image, quantizing)
    print(count_nonzero_coefficients(dct_image))

    inverse_dct_image = inverse_descrete_cosine_transform(dct_image)
    denoised_image = inverse_anscombe_transform(inverse_dct_image)
    denoised_image = np.clip(denoised_image, 0, 1)

    return img_as_ubyte(denoised_image)

