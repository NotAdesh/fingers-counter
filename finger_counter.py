
import cv2
import mediapipe as mp

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Open webcam
cap = cv2.VideoCapture(0)

while True:

    success, img = cap.read()

    if not success:
        break

    # Flip image for mirror effect
    img = cv2.flip(img, 1)

    # Convert BGR to RGB
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Detect hands
    results = hands.process(rgb_img)

    finger_count = 0

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            landmarks = hand_landmarks.landmark

            # Finger tip and joint IDs
            tips = [8, 12, 16, 20]
            joints = [6, 10, 14, 18]

            # Check four fingers
            for tip, joint in zip(tips, joints):

                if landmarks[tip].y < landmarks[joint].y:
                    finger_count += 1

            # Check thumb
            if landmarks[4].x > landmarks[3].x:
                finger_count += 1

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # Display finger count
    cv2.putText(
        img,
        f"Fingers: {finger_count}",
        (30, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 255, 0),
        3
    )

    cv2.imshow("Finger Counting System", img)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
