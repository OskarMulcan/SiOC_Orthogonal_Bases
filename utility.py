import math

def thresholdScaling(threshold):
    return threshold/255

def quantize(coef, q):
    return math.floor(q*coef + 1/2)/q