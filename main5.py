import cv2
import mediapipe as mp

earth_img = cv2.imread("assets/earth.png", cv2.IMREAD_UNCHANGED)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8,
)

cap = cv2.VideoCapture(0)

circle_radius = 80
prev_distance = 0

while True:
    # global circle_radius, prev_distance
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame_bg = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_bg)
    h, w, _ = frame.shape

    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness,):

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            label = handedness.classification[0].label

            for _, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)

                cz = lm.z

                if lm.z < -0.1:
                    print("Tangan mendekat")
                else:
                    print("Tangan menjauh")

                print(f"ID:{id} X:{lm.x:.2f} Y:{lm.y:.2f} Z:{cz:.2f} lm:{lm}")

                cv2.circle(frame, (cx, cy), 5, (0,255,0), -1)

                if label == "Left":
                    lm = hand_landmarks.landmark[8]  # index finger tip
                    cx, cy = int(lm.x * w), int(lm.y * h)

                    offset_y = 50  # makin besar = makin ke atas
                    cy = cy - offset_y

                    # resize image
                    size = circle_radius * 2

                    earth_resize = cv2.resize(earth_img, (size, size))

                    # ambil ROI (area tempel)
                    x1, y1 = cx - circle_radius, (cy - circle_radius * 2)
                    x2, y2 = cx + circle_radius, cy

                    # jaga biar ga keluar frame
                    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
                        continue

                    roi = frame[y1:y2, x1:x2]

                    # kalau PNG ada alpha channel
                    if earth_resize.shape[2] == 4:
                        alpha = earth_resize[:, :, 3] / 255.0
                        for c in range(3):
                            roi[:, :, c] = (1 - alpha) * roi[:, :, c] + alpha * earth_resize[:, :, c]
                    else:
                        roi[:] = earth_resize

                if label == "Right":
                    # ambil thumb & index
                    lm_thumb = hand_landmarks.landmark[4]
                    lm_index = hand_landmarks.landmark[8]

                    x1, y1 = int(lm_thumb.x * w), int(lm_thumb.y * h)
                    x2, y2 = int(lm_index.x * w), int(lm_index.y * h)

                    # hitung jarak
                    distance = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5

                    # pertama kali
                    if prev_distance == 0:
                        prev_distance = distance

                    # bandingkan perubahan jarak
                    diff = distance - prev_distance

                    # threshold biar ga terlalu sensitif
                    if abs(diff) > 8:
                        if diff < 0 and circle_radius > 50:
                            circle_radius -= 2  # zoom in (kecil)
                        else:
                            circle_radius += 2  # zoom out (besar)

                        circle_radius = int(circle_radius * 0.8 + (circle_radius + diff * 0.05) * 0.2)

                        # batas ukuran biar ga aneh
                        # circle_radius = max(5, min(circle_radius, 100))
                        cv2.circle(frame, (x1, y1), 10, (255, 0, 0), -1)
                        cv2.circle(frame, (x2, y2), 10, (255, 0, 0), -1)
                        cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                    prev_distance = distance

    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()