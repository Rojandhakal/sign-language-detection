import cv2
import mediapipe as mp
import pyttsx3
import threading

def main():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    engine = pyttsx3.init()

    last_sign = None
    last_gesture = None

    def speak_text(text):
        engine.say(text)
        engine.runAndWait()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False

        results = hands.process(image_rgb)
        image_rgb.flags.writeable = True
        frame = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        sign = None
        gesture = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                
                sign = "Hello"         
                gesture = "Thumbs Up"  
                break  

        else:
            last_sign = None
            last_gesture = None
            cv2.imshow('Sign Language Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        if (sign != last_sign) or (gesture != last_gesture):
            if sign is not None and gesture is not None:
                message = f"Detected hand sign: {sign}, Finger gesture: {gesture}"
                threading.Thread(target=speak_text, args=(message,), daemon=True).start()
                last_sign = sign
                last_gesture = gesture

        cv2.putText(frame, f"Sign: {sign}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, f"Gesture: {gesture}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.imshow('Sign Language Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
