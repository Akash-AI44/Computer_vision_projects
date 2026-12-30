import cv2
import matplotlib.pyplot as plt

# Load the image
image = cv2.imread('fruit.jpeg')

if image is None:
    raise FileNotFoundError("Could not load image 'fruit.jpeg'")

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display the images using matplotlib
plt.figure(figsize=(10, 5))
plt.subplot(1,2,2)
plt.imshow(rgb_image)
plt.title("RGB Image")

plt.subplot(1,2,1)
plt.imshow(image)
plt.title("Original BGR Image")

plt.show()