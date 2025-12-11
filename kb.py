import cv2  # type: ignore
import os
import pytesseract  # type: ignore
from gtts import gTTS  # type: ignore
import pygame  # type: ignore
from ultralytics import YOLO  # type: ignore

# Tesseract path
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\eswar\Downloads\5.5.1 source code\tesseract-ocr-tesseract-0995615"

# Load multiple YOLO models
models = [
    YOLO("yolov8n.pt"),           
          
]

# Init audio
pygame.mixer.init()

def speak_text(text, lang="te"):
    """Speak text using gTTS and pygame"""
    if not text.strip():
        return

    filename = "output.mp3"
    tts = gTTS(text=text, lang=lang, slow=False)
    tts.save(filename)

    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

    pygame.mixer.music.unload()
    try:
        os.remove(filename)
    except PermissionError:
        pass

# Track announcements
last_announced = {}
last_text = ""

# Start camera
cap = cv2.VideoCapture(0)  
while True:
    ret, frame = cap.read()
    if not ret:
        break

    announce_made = False
    combined_results = []

    # Run all models
    for model in models:
        results = model(frame, conf=0.7, verbose=False)
        combined_results.extend(results)

    # Process detections
    for r in combined_results:
        boxes = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()

        for box, c, conf in zip(boxes, cls, confs):
            label = r.names[int(c)] if hasattr(r, 'names') else model.names[int(c)]
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2

            # Direction
            if cx < frame.shape[1] // 3:
                direction = "ఎడమ"
            elif cx > frame.shape[1] * 2 // 3:
                direction = "కుడి"
            else:
                direction = "ముందు"

            distance = x2 - x1
            announce_key = f"{label}_{direction}"

            if announce_key not in last_announced or distance > last_announced[announce_key] + 50:
                text_te = f"{label} {direction} లో ఉంది"
                print("Announcing Object:", text_te)
                speak_text(text_te, lang="te")
                last_announced[announce_key] = distance
                announce_made = True

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
    # OCR fallback
    if not announce_made:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray, lang="eng+tel").strip()

        if text and text != last_text:
            print("Announcing Text:", text)
            speak_text(text, lang="te")
            last_text = text

    cv2.imshow("VisionVoice MultiModel", frame)
    cv2.imwrite("output.jpg",frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()