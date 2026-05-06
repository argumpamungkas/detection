import  numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.pyplot import imshow

# %matplotlib inline

#load image
img = cv2.imread('assets/hazard.jpeg')

print(img.shape)

# convert to gray
imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(imgGray.shape)

# enter queue
plt.imshow(imgGray, cmap='gray')
# plt.show()

# load haar scale
haar = cv2.CascadeClassifier('haarcascade/haarcascade_frontalface_default.xml')

# This function detects objects (in our case, faces) in the image.
faces = haar.detectMultiScale(imgGray)
print(faces)

# draw rectangle
# (152, 89): Coordinates of the top-left corner of the rectangle.
# (152+269, 89+269): Coordinates of the bottom-right corner, calculated by adding width and height to the top-left corner.
# (0, 255, 0): The color of the rectangle (green in BGR format).
# 3: The thickness of the rectangle border.
# cv2.rectangle(img, (152, 89), (152+269, 89+269), (0, 255, 0), 3)
if len(faces) > 0:
    # ambil yang area terbesar
    (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)

plt.imshow(img)

cv2.imshow('detection', img)

face_crop = img[94:94+261, 154:154+261]
plt.imshow(face_crop)
cv2.imshow('img2', face_crop)

cv2.waitKey(0)
cv2.destroyAllWindows()