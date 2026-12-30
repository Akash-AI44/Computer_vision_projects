import cv2
from pathlib import Path

# Load the image
image_path = Path(__file__).with_name("fruit.jpeg")
image = cv2.imread(str(image_path))

if image is None:
    print(f"Image not found: {image_path}")
    
else:
    print(type(image))
    print(image.shape)
    print(image.dtype)
    print(image.ndim)
    print(image.size)
    
    cv2.imshow("Original image", image)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()