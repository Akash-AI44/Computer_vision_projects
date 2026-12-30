import cv2

# Load the image
image = cv2.imread('fruit.jpeg')

if image is None:
    raise FileNotFoundError("Could not load image 'fruit.jpeg'")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

cv2.imshow("Original:", image)
cv2.imshow("Grayscale:", gray)

cv2.waitKey(0)
cv2.destroyAllWindows()