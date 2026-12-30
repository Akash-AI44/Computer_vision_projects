import cv2

# Load the image
image = cv2.imread('fruit.jpeg')

if image is None:
    raise FileNotFoundError("Could not load image 'fruit.jpeg'")

# Access pixel values
pixel = image[100,200]

print(f"Pixel value at (100, 200): {pixel}")

blue, green, red = pixel

print(f"Blue: {blue}, Green: {green}, Red: {red}")

#modifying a pixel
#change a pixel to red 
image[100,200] = [0,0,255]


#change a pixel to white 
image[150,250] = [255,255,255]

#change a pixel to black
image[200,300] = [0,0,0]

#modifying an entire region
image[100:200, 200:300] = [0, 0, 100]

#display the changed image
cv2.imshow("Changed Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()