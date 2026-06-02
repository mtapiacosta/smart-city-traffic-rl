import cv2
import numpy as np
import os

class YOLODetector:
    """
    A class to load the YOLO model and detect vehicles in an image.
    """

    def __init__(self, 
                 weights_path='models/yolov3.weights', 
                 config_path='models/yolov.cfg', 
                 names_path='models/coco.names', 
                 confidence_threshold=0.5, 
                 nms_threshold=0.4):
        """
        Initialize the YOLODetector by loading the model weights, config, and class names.
        
        Args:
            weights_path (str): Path to the YOLO weights file.
            config_path (str): Path to the YOLO configuration file.
            names_path (str): Path to the file containing class names.
            confidence_threshold (float): Minimum confidence for filtering detections.
            nms_threshold (float): Threshold for non-max suppression.
        """
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold

        # Load the YOLO network
        if not os.path.exists(weights_path) or not os.path.exists(config_path):
            raise FileNotFoundError("YOLO weights or configuration file not found in the models folder.")
        self.net = cv2.dnn.readNet(weights_path, config_path)

        # Load class names (coco dataset)
        if not os.path.exists(names_path):
            raise FileNotFoundError("The coco.names file was not found in the models folder.")
        with open(names_path, 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]
        
        # Determine the output layers needed for forward pass
        self.layer_names = self.net.getLayerNames()
        # For OpenCV 4.x, getUnconnectedOutLayers returns a numpy array.
        self.output_layers = [self.layer_names[i - 1] for i in self.net.getUnconnectedOutLayers().flatten()]

    def detect(self, image):
        """
        Process an image and detect vehicles.
        
        Args:
            image (numpy.ndarray): Input image as a numpy array (BGR format).
        
        Returns:
            List of detections. Each detection is a dict containing:
              - 'box': [x, y, width, height]
              - 'confidence': detection confidence
              - 'class_id': integer identifier of the detected class
              - 'class_name': string name of the detected class
        """
        height, width, _ = image.shape

        # Create a blob from the image and perform a forward pass
        blob = cv2.dnn.blobFromImage(image, scalefactor=0.00392, size=(416, 416), mean=(0, 0, 0),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.output_layers)

        boxes = []
        confidences = []
        class_ids = []

        # Loop over each detection from every output layer
        for out in outs:
            for detection in out:
                scores = detection[5:]  # First 5 elements are box coordinates and objectness score
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > self.confidence_threshold:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)

                    # Calculate top-left corner of bounding box
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Apply Non-Max Suppression to filter overlapping boxes
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, self.nms_threshold)

        detections = []
        if len(indexes) > 0:
            for i in indexes.flatten():
                # Filter for vehicle classes (common in COCO: car, motorbike, bus, truck)
                if self.classes[class_ids[i]] in ["car", "motorbike", "bus", "truck"]:
                    detection_info = {
                        "box": boxes[i],
                        "confidence": confidences[i],
                        "class_id": class_ids[i],
                        "class_name": self.classes[class_ids[i]]
                    }
                    detections.append(detection_info)
        return detections

    def draw_detections(self, image, detections):
        """
        Draw bounding boxes and class labels on the image.
        
        Args:
            image (numpy.ndarray): The original image.
            detections (list): List of detection dictionaries from self.detect().
        
        Returns:
            image (numpy.ndarray): Annotated image with drawn bounding boxes and labels.
        """
        for det in detections:
            x, y, w, h = det['box']
            label = f"{det['class_name']}:{det['confidence']:.2f}"
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(image, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return image

if __name__ == "__main__":
    # A simple test to verify that the detector is working.
    import argparse

    parser = argparse.ArgumentParser(description="Run vehicle detection on an input image.")
    parser.add_argument("--image", default="data/sample_traffic.jpg", help="Path to the input image")
    args = parser.parse_args()

    # Instantiate the detector and perform detection
    detector = YOLODetector()
    image = cv2.imread(args.image)
    if image is None:
        raise ValueError(f"Unable to load image from path: {args.image}")

    detections = detector.detect(image)
    annotated_image = detector.draw_detections(image, detections)

    # Display results
    cv2.imshow("Vehicle Detections", annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()