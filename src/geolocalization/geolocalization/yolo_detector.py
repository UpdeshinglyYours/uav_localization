import cv2
import numpy as np
from ultralytics import YOLO


class YOLODetector:
   
    def __init__(self, model_name='yolov8n.pt', confidence_threshold=0.5):
        
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        
       
        self.PERSON_CLASS_ID = 0
        
    #def detect_persons(self, image):
    #    
    #   
    #    results = self.model(image, verbose=False)
    #    
    #    detections = []
    #    
    #    
    #    for result in results:
    #        boxes = result.boxes
    #        
    #        for box in boxes:
    #            # Get class ID
    #            class_id = int(box.cls[0])
    #            
    #            # Check if it's a person and confidence is above threshold
    #            confidence = float(box.conf[0])
    #            
    #            if class_id == self.PERSON_CLASS_ID and confidence >= self.confidence_threshold:
    #                # Get bounding box coordinates
    #                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
    #                
    #                # Calculate center
    #                #cx = (x1 + x2) / 2.0
    #                #cy = (y1 + y2) / 2.0
    #                width = x2 - x1
    #                height = y2 - y1
    #                cx = x1 + 0.5 * width      # center horizontally
    #                cy = y2 - 0.02 * height    # 2% above bottom
    #                # Calculate area
    #                area = (x2 - x1) * (y2 - y1)
    #                
    #                detections.append({
    #                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
    #                    'center': [cx, cy],
    #                    'confidence': confidence,
    #                    'area': area
    #                })
    #    
    #    return detections
    
    #def detect_persons(self, image):
    #    # Image dimensions
    #    h_img, w_img = image.shape[:2]
    #    center_x, center_y = w_img / 2.0, h_img / 2.0
    #    
    #    # Define the Nadir vicinity bounds (0.3 times width/height)
    #    max_dx = 0.3 * w_img
    #    max_dy = 0.3 * h_img
#
    #    results = self.model(image, verbose=False)
    #    detections = []
    #    
    #    for result in results:
    #        boxes = result.boxes
    #        for box in boxes:
    #            class_id = int(box.cls[0])
    #            confidence = float(box.conf[0])
    #            
    #            if class_id == self.PERSON_CLASS_ID and confidence >= self.confidence_threshold:
    #                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
    #                
    #                width = x2 - x1
    #                height = y2 - y1
    #                
    #                # Target point: Horizontal center, near bottom of bbox
    #                cx = x1 + 0.5 * width
    #                cy = y2 - 0.02 * height
    #                
    #                # --- NEW: Nadir Vicinity Check ---
    #                dx = abs(cx - center_x)
    #                dy = abs(cy - center_y)
    #                
    #                if dx <= max_dx and dy <= max_dy:
    #                    # Detection is close enough to center; keep it
    #                    area = width * height
    #                    detections.append({
    #                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
    #                        'center': [cx, cy],
    #                        'confidence': confidence,
    #                        'area': area
    #                    })
    #                # else: skip this detection
    #    
    #    return detections


    def detect_persons(self, image):
        # Image dimensions (640, 480)
        h_img, w_img = image.shape[:2]
        center_x, center_y = w_img / 2.0, h_img / 2.0
        
        # 0.3 times width (192px) and 0.3 times height (144px)
        limit_x = 0.3 * w_img
        limit_y = 0.3 * h_img

        results = self.model(image, verbose=False)
        detections = []
        
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                
                if class_id == self.PERSON_CLASS_ID and confidence >= self.confidence_threshold:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # Calculate your specific point (bottom-center)
                    cx = x1 + 0.5 * (x2 - x1)
                    cy = y2 - 0.1 * (y2 - y1)
                    
                    # Check distance from image center
                    dx = abs(cx - center_x)
                    dy = abs(cy - center_y)
                    
                    # DROP LOGIC: If distance exceeds the limit on EITHER axis, skip it
                    if dx > limit_x or dy > limit_y:
                        continue 
                    
                    # If we reach here, the point is inside the 0.3 vicinity
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'center': [cx, cy],
                        'confidence': confidence,
                        'area': (x2 - x1) * (y2 - y1)
                    })
        
        return detections


    #def draw_nadir_zone(self, image):
    #    """Helper to visualize the 0.3 ROI on screen"""
    #    h_img, w_img = image.shape[:2]
    #    cx, cy = int(w_img/2), int(h_img/2)
    #    dx, dy = int(0.3 * w_img), int(0.3 * h_img)
    #    
    #    # Draw the 'Safe Zone' rectangle in light blue
    #    cv2.rectangle(image, (cx - dx, cy - dy), (cx + dx, cy + dy), (255, 255, 0), 1)
    #    return image



    def draw_detections(self, image, detections, gps_coords=None):
        
        vis_image = image.copy()
        
        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            confidence = det['confidence']
            
            
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            
            label = f"Person {confidence:.2f}"
            
          
            if gps_coords and idx < len(gps_coords):
                lat, lon = gps_coords[idx]
                if lat is not None and lon is not None:
                    label += f"\nLat: {lat:.6f}\nLon: {lon:.6f}"
            
           
            label_lines = label.split('\n')
            y_offset = y1 - 10
            
            for line in label_lines:
                (label_w, label_h), _ = cv2.getTextSize(
                    line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    vis_image, 
                    (x1, y_offset - label_h - 5), 
                    (x1 + label_w, y_offset), 
                    (0, 255, 0), 
                    -1
                )
                cv2.putText(
                    vis_image, 
                    line, 
                    (x1, y_offset - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    (0, 0, 0), 
                    1
                )
                y_offset -= (label_h + 5)
            
            # Draw center point
            cx, cy = det['center']
            cv2.circle(vis_image, (int(cx), int(cy)), 5, (0, 0, 255), -1)
        
        return vis_image
