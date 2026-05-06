import  cv2

face_ref = cv2.CascadeClassifier('haarcascade/haarcascade_frontalface_default.xml')
camera = cv2.VideoCapture(0)

def face_detection(frame):
    # convert to gray
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # detected faces
    faces = face_ref.detectMultiScale(frame_gray, scaleFactor=1.1, minSize=(500, 500), minNeighbors=10)
    return faces

# drawing detection
def drawer_box(frame):
    faces = face_detection(frame)

    for x, y, w, h in faces:
        # frame, (width + height), (size x + w, size y + h), color BGR, thickness border
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 5)
    pass

# release all
def closed():
    camera.release()
    cv2.destroyAllWindows()
    exit()

def main():
    # play always true
    while True:
        _, frame = camera.read()
        drawer_box(frame)
        cv2.imshow('face detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            closed()

if __name__ == '__main__':
    main()