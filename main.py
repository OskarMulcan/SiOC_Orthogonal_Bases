import cv2 as cv
import numpy as np
from skimage.filters.rank import threshold
from sklearn.metrics import mean_squared_error


from wavelet_transform import denoise_image_with_wavelet
from cosine_transform import denoise_image_with_dct
from walsh_hadamard_transform import denoise_image_with_wht

def apply_poisson_noise(image, lambda_value):
    image = np.asarray(image)
    noisy_image = np.random.poisson(lambda_value * image) / lambda_value
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image

gnx = cv.imread("gnx.jpg", cv.IMREAD_GRAYSCALE)
gnx = gnx.astype(np.uint8)
cv.imshow("GNX", gnx)
cv.waitKey(0)
cv.imwrite("gnx_grayscale.jpg", gnx)
cv.destroyAllWindows()

gnx = apply_poisson_noise(gnx, 1)
cv.imshow("GNX", gnx)
cv.waitKey(0)
cv.imwrite("poisson_im.jpg", gnx)
cv.destroyAllWindows()

t_value=30
q_value=50

denoised_wht = denoise_image_with_wht(gnx, threshold=t_value, quantizing=q_value)
cv.imshow("GNX_wht", denoised_wht)
cv.imwrite("gnx_wht.jpg", denoised_wht)
cv.waitKey(0)
cv.destroyAllWindows()
print("WHT MSE: ", np.square(np.subtract(gnx, denoised_wht)).mean())
print(mean_squared_error(gnx, denoised_wht))

diff_wht = abs(denoised_wht-gnx)
cv.imshow("diff_wht", diff_wht)
cv.waitKey(0)
cv.imwrite("diff_gnx_wht.jpg", diff_wht)
cv.destroyAllWindows()

denoised_dct = denoise_image_with_dct(gnx, threshold=t_value, quantizing=q_value)
cv.imshow("GNX_dct", denoised_dct)
cv.waitKey(0)
cv.imwrite("gnx_dct.jpg", denoised_dct)
cv.destroyAllWindows()
print("DCT MSE: ", np.square(np.subtract(gnx, denoised_dct)).mean())


diff_dct = abs(denoised_dct-gnx)
cv.imshow("diff_dct", diff_dct)
cv.waitKey(0)
cv.imwrite("diff_dct.jpg", diff_dct)
cv.destroyAllWindows()

denoised_wt = denoise_image_with_wavelet(gnx, wavelet='haar', threshold=t_value, quantizing=q_value)
cv.imshow("GNX_wt", denoised_wt)
cv.waitKey(0)
cv.imwrite("gnx_wt_haar.jpg", denoised_wt)
cv.destroyAllWindows()
print("WT haar MSE: ", np.square(np.subtract(gnx, denoised_wt)).mean())

diff_wt = abs(denoised_wt-gnx)
cv.imshow("diff_wt", diff_wt)
cv.waitKey(0)
cv.imwrite("diff_wt.jpg", diff_wt)
cv.destroyAllWindows()

denoised_wt = denoise_image_with_wavelet(gnx, wavelet='bior1.3', threshold=t_value, quantizing=q_value)
cv.imshow("GNX_wt", denoised_wt)
cv.waitKey(0)
cv.imwrite("gnx_wt_53.jpg", denoised_wt)
cv.destroyAllWindows()
print("WT 5/2 MSE: ", np.square(np.subtract(gnx, denoised_wt)).mean())

diff_wt = abs(denoised_wt-gnx)
cv.imshow("diff_wt", diff_wt)
cv.waitKey(0)
cv.imwrite("diff_wt.jpg", diff_wt)
cv.destroyAllWindows()

denoised_wt = denoise_image_with_wavelet(gnx, wavelet='bior4.4', threshold=t_value, quantizing=q_value)
cv.imshow("GNX_wt", denoised_wt)
cv.waitKey(0)
cv.imwrite("gnx_wt_97.jpg", denoised_wt)
cv.destroyAllWindows()
print("WT 9/7 MSE: ", np.square(np.subtract(gnx, denoised_wt)).mean())

diff_wt = abs(denoised_wt-gnx)
cv.imshow("diff_wt", diff_wt)
cv.waitKey(0)
cv.imwrite("diff_wt.jpg", diff_wt)
cv.destroyAllWindows()

threshold_values = np.arange(1, 12, 5)
quantizing_values = np.arange(200, 301, 1)

mse_wht = 1000000
t_wht = -1
q_wht = -1
mse_dct = 1000000
t_dct = -1
q_dct = -1
mse_wt_haar = 1000000
q_wt_haar = -1
t_wt_haar = -1
mse_wt_5_3 = 1000000
q_wt_5_3 = -1
t_wt_5_3 = -1
mse_wt_9_7 = 1000000
q_wt_9_7 = -1
t_wt_9_7 = -1

'''
for threshold_value in threshold_values:
    for quantizing_value in quantizing_values:
        wht_im = denoise_image_with_wht(gnx, threshold_value, quantizing_value)
        mse = np.square(np.subtract(gnx, wht_im)).mean()
        if mse < mse_wht:
            mse_wht = mse
            t_wht = threshold_value
            q_wht = quantizing_value

        dct_im = denoise_image_with_dct(gnx, threshold_value, quantizing_value)
        mse = np.square(np.subtract(gnx, dct_im)).mean()
        if mse < mse_dct:
            mse_dct = mse
            t_dct = threshold_value
            q_dct = quantizing_value

        wt_haar_im = denoise_image_with_wavelet(gnx, wavelet='haar', threshold=threshold_value, quantizing=quantizing_value)
        mse = np.square(np.subtract(gnx, wt_haar_im)).mean()
        if mse < mse_wt_haar:
            mse_wt_haar = mse
            t_wt_haar = threshold_value
            q_wt_haar = quantizing_value

        wt_5_3_im = denoise_image_with_wavelet(gnx, wavelet='bior1.3', threshold=threshold_value, quantizing=quantizing_value)
        mse = np.square(np.subtract(gnx, wt_5_3_im)).mean()
        if mse < mse_wt_5_3:
            mse_wt_5_3 = mse
            t_wt_5_3 = threshold_value
            q_wt_5_3 = quantizing_value

        wt_9_7_im = denoise_image_with_wavelet(gnx, wavelet='bior4.4', threshold=threshold_value, quantizing=quantizing_value)
        mse = np.square(np.subtract(gnx, wt_9_7_im)).mean()
        if mse < mse_wt_9_7 :
            mse_wt_9_7 = mse
            t_wt_9_7 = threshold_value
            q_wt_9_7 = quantizing_value

print("WHT")
print(mse_wht)
print("T", t_wht)
print("Q", q_wht)
print("MSE")
print(mse_dct)
print("T", t_dct)
print("Q", q_dct)
print("HAAR")
print(mse_wt_haar)
print("T", t_wt_haar)
print("Q", q_wt_haar)
print("5_3")
print(mse_wt_5_3)
print("T", t_wt_5_3)
print("Q", q_wt_5_3)
print("9_7")
print(mse_wt_9_7)
print("T", t_wt_9_7)
print("Q", q_wt_9_7)
'''