import cv2
import numpy as np
import matplotlib.pyplot as plt


def generate_fft_image(image_path):

    # Load image in grayscale
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError("Image not found!")

    # Resize
    image = cv2.resize(image, (224, 224))

    # FFT
    fft = np.fft.fft2(image)

    # Shift low frequencies to center
    fft_shift = np.fft.fftshift(fft)

    # Magnitude Spectrum
    magnitude = np.log(np.abs(fft_shift) + 1)

    # Normalize
    magnitude = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    magnitude = magnitude.astype(np.uint8)

    return image, magnitude


if __name__ == "__main__":

    image_path = input("Enter image path: ")

    original, fft_image = generate_fft_image(image_path)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original, cmap='gray')
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(fft_image, cmap='gray')
    plt.title("FFT Magnitude Spectrum")
    plt.axis("off")

    plt.show()