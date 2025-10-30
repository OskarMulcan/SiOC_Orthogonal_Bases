import numpy as np

def anscombe_transform(image):
    return 2.0 * np.sqrt(image + 3.0 / 8.0)

def inverse_anscombe_transform(image):
    return ((image / 2.0) ** 2) - 3.0 / 8.0