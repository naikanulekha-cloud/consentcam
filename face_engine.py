import cv2
import os


class FaceEngine:

    def __init__(self):

        detector_model = os.path.join(
            "models",
            "face_detection_yunet_2023mar.onnx"
        )

        recognition_model = os.path.join(
            "models",
            "face_recognition_sface_2021dec.onnx"
        )

        self.detector = cv2.FaceDetectorYN_create(
            detector_model,
            "",
            (320, 320),
            0.9,
            0.3,
            5000
        )

        self.recognizer = cv2.FaceRecognizerSF_create(
            recognition_model,
            ""
        )


    def get_faces(self, image):

        height, width = image.shape[:2]

        self.detector.setInputSize(
            (width, height)
        )

        result = self.detector.detect(image)

        faces = result[1]

        if faces is None:
            return []

        return faces


    def get_feature_from_face(self, image, face):

        aligned_face = self.recognizer.alignCrop(
            image,
            face
        )

        feature = self.recognizer.feature(
            aligned_face
        )

        return feature


    def compare(self, feature1, feature2):

        score = self.recognizer.match(
            feature1,
            feature2,
            cv2.FaceRecognizerSF_FR_COSINE
        )

        return score