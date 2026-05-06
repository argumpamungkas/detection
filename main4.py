import cv2
import mediapipe as mp
import numpy as np
import pygame
import time

name_asset = 'assets/kucing_kicau.mp4'

#  init and load music
pygame.mixer.init()
pygame.mixer.music.load("assets/kicau.mp3")
music_playing = False
last_active_time = 0
delay_stop = 0.2

# init and load video kucing
videoOverlay = cv2.VideoCapture(name_asset)
sizeVideo = (480, 720)

# range color of green
lowerRangeColor = np.array([35, 40, 40])
upperRangeColor = np.array([85, 255, 255])

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# track hand
mp_hands = mp.solutions.hands

# track face
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# access webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# position webcam
cv2.namedWindow("KICAU TRACK", cv2.WINDOW_NORMAL)
cv2.moveWindow("KICAU TRACK", 400, 100)  # x, y

# detection hands
hands = mp_hands.Hands()

# text for show
showing_text = 'Angkat salah satu tangan mu'
status = 0
color_text = (0, 0, 255)

def frame_video_cat(frame_video, y1, x1, image_s):
    # resize frame video
    frame_video_resize = cv2.resize(frame_video, sizeVideo)
    # convert to grays => the system easily if one color
    hsv = cv2.cvtColor(frame_video_resize, cv2.COLOR_BGR2HSV)
    # masking color of green
    mask = cv2.inRange(hsv, lowerRangeColor, upperRangeColor)
    #
    mask_inv = cv2.bitwise_not(mask)
    fg = cv2.bitwise_and(frame_video_resize, frame_video_resize, mask=mask_inv)

    # position frame video kucing
    y1, x1 = y1, x1
    h, w, _ = frame_video_resize.shape
    h_img_s, w_img_s, _ = image_s.shape
    y2 = y1 + h
    x2 = x1 + w

    # minimum with resolution device
    y2 = min(y2, h_img_s)
    x2 = min(x2, w_img_s)

    # final size
    h_new = y2 - y1
    w_new = x2 - x1

    # if size invalid -> skip
    if h_new <= 0 or w_new <= 0:
        return

    # crop all size, the size can be same
    mask = mask[0:h_new, 0:w_new]
    fg = fg[0:h_new, 0:w_new]

    # roi with position
    roi = image_s[y1:y2, x1:x2]

    # checking roi
    if roi.shape[:2] != mask.shape:
        return

    bg = cv2.bitwise_and(roi, roi, mask=mask)
    combined = cv2.add(bg, fg)
    image_s[y1:y2, x1:x2] = combined

def show_video_cat(status_video, image):
    global music_playing, last_active_time, showing_text, color_text

    match status:
        case 1:
            showing_text = 'Angkat Tangan Kirimu'
            color_text = (0, 255, 255)
        case 2:
            showing_text = 'Angkat Tangan Kananmu'
            color_text = (0, 255, 255)
        case 3:
            showing_text = 'ARE YOU READYYYYY???!!!!!'
            color_text = (0, 191, 255)
        case 4:
            showing_text = "KICAUUUUUU BARUDAKKKK!!!!!"
            color_text = (255, 0, 0)
        case 0:
            showing_text = 'Angkat salah satu tangan mu'
            color_text = (0, 0, 255)

    if status_video == 4:
        last_active_time = time.time()

        if not music_playing:
            pygame.mixer.music.play()
            pygame.mixer.music.set_volume(0.5)
            music_playing = True

        ret, frame_video = videoOverlay.read()

        # if not ret / video overlay, initiante again
        if not ret:
            videoOverlay.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame_video = videoOverlay.read()

        # create frame video for kucing
        if ret:
            # Left
            frame_video_cat(frame_video, 0, 0, image)
            frame_video_cat(frame_video, 200, 100, image)

            # Right
            h_img, w_img, _ = image.shape
            h, w = sizeVideo[1], sizeVideo[0]
            frame_video_cat(frame_video, (h_img - h) // 2, (w_img // 2) + 50, image)
            frame_video_cat(frame_video, (h_img - h) // 2 + 150, (w_img // 2) + 150, image)

    if music_playing and (time.time() - last_active_time > delay_stop):
        pygame.mixer.music.stop()
        music_playing = False

def closed():
    pygame.mixer.music.stop()
    cap.release()
    videoOverlay.release()
    cv2.destroyAllWindows()

def main():
    global status

    while True:
        status = 0
        nose_x, nose_y = None, None
        has_left = False
        has_right = False
        data, image = cap.read()

        # jika data tidak kebaca, break
        if not data:
            break

        h_img, w_img, _ = image.shape

        #flip image
        image = cv2.flip(image, 1)
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # storing result hand and face
        results = hands.process(img)
        results_face = face_mesh.process(img)

        # face detection
        if results_face.multi_face_landmarks:
            face = results_face.multi_face_landmarks[0]
            nose = face.landmark[1]

            nose_x = int(nose.x * w_img)
            nose_y = int(nose.y * h_img)

            x_list = []
            y_list = []

            for lm in face.landmark:
                x_list.append(int(lm.x * w_img))
                y_list.append(int(lm.y * h_img))

            x_min, x_max = min(x_list), max(x_list)
            y_min, y_max = min(y_list), max(y_list)

            # rectangle face
            cv2.rectangle(
                image,
                (x_min, y_min),
                (x_max, y_max),
                (0, 255, 0),
                2
            )

            # nose circle
            cv2.circle(image, (nose_x, nose_y), 5, (0, 255, 0), -1)

        # hand detection
        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness,
            ):
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                label = handedness.classification[0].label

                if label == "Left":
                    has_left = True

                if label == "Right":
                    has_right = True

                if has_left and has_right:
                    status = 3
                elif has_right:
                    status = 1
                elif has_left:
                    status = 2
                else:
                    status = 0

                if label == "Right":

                    if has_right and nose_x is not None:
                        for i, lm in enumerate(hand_landmarks.landmark):
                            if i == 0:
                                continue

                            x = int(lm.x * w_img)
                            y = int(lm.y * h_img)

                            cv2.circle(image, (x, y), 5, (0, 255, 0), -1)

                            distance = np.sqrt((x - nose_x) ** 2 + (y - nose_y) ** 2)

                            if distance < 60 and has_left:
                                status = 4
                                break

                        show_video_cat(status, image)

                if label == "Left":
                    if has_left and nose_x is not None:
                        for i, lm in enumerate(hand_landmarks.landmark):
                            if i == 0:
                                continue

                            x = int(lm.x * w_img)
                            y = int(lm.y * h_img)

                            cv2.circle(image, (x, y), 5, (0, 255, 0), -1)

                            distance = np.sqrt((x - nose_x) ** 2 + (y - nose_y) ** 2)

                            if distance < 60 and has_right :
                                status = 4
                                break

                        show_video_cat(status, image)

        (text_width, text_height), baseline = cv2.getTextSize(
            showing_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            5
        )

        x = (w_img - text_width) // 2 # enter text
        y = 75  # distance from the top

        cv2.putText(
            image,
            showing_text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            color_text,
            5,
            cv2.LINE_AA
        )

        cv2.imshow("KICAU TRACK", image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            closed()

if __name__ == '__main__':
    main()