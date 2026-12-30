import cv2

# Load the image
image = cv2.imread('fruit.jpeg')

if image is None:
    raise FileNotFoundError("Could not load image 'fruit.jpeg'")

blue, green, red = cv2.split(image)

cv2.imshow("Blue Channel:", blue)
cv2.imshow("Green Channel:", green)
cv2.imshow("Red Channel:", red)

merged_image = cv2.merge([blue, green, red])
cv2.imshow("Merged Image", merged_image)

cv2.waitKey(0)
cv2.destroyAllWindows()