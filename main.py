import cv2

# cv2.imread_color = -1
# cv2.imread_grayscale = 0,
# cv2.imread_unchanged = 1,
img = cv2.imread('assets/hazard.jpeg', 1)

#resizing image
# img = cv2.resize(img, (1500, 1200))
img = cv2.resize(img, (0,0), fx=2, fy=2) # use fx & fy => for size image follow with the resolution image original

# rotate image
img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

# save image
cv2.imwrite('assets/new_image.jpeg', img)

cv2.imshow('Image', img) # show image
cv2.waitKey(0) # the time for pressed the keyboard
cv2.destroyAllWindows() # destroy / close