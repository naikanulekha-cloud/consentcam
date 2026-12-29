import cv2
from face_engine import FaceEngine


engine = FaceEngine()

camera = cv2.VideoCapture(0)

print("Camera started")
print("Press Q to quit")


while True:

    success, frame = camera.read()

    if not success:
        print("Camera error")
        break

    faces = engine.get_faces(frame)

    for face in faces:

        x, y, w, h = face[:4].astype(int)

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face detected",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


    cv2.imshow(
        "ConsentCam Face Test",
        frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()