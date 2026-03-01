
import cv2
import numpy as np
import os

import cv2
import numpy as np
import os

def extract_image_features(image_path):
    """Extract specific measurements from image using OpenCV"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Image not found")

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = {
        "image_width": width,
        "image_height": height
    }

    # Face detection - try multiple approaches for better detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Try with different parameters
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

    if len(faces) == 0:
        # Try more sensitive detection
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30))

    if len(faces) == 0:
        # Try even more sensitive for small faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.01, minNeighbors=2, minSize=(20, 20))

    if len(faces) > 0:
        # Use the first (largest) face
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_roi = gray[y:y+h, x:x+w]

        # Store face information
        features["face_x"] = x
        features["face_y"] = y
        features["face_width"] = w
        features["face_height"] = h
        features["face_area"] = w * h

        # Eye detection within face region - try multiple approaches
        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        eyes_detected = False

        # Try multiple parameter combinations for better detection
        parameter_sets = [
            (1.1, 3, (15, 15)),   # Original
            (1.05, 2, (10, 10)),  # More sensitive
            (1.02, 1, (8, 8)),    # Very sensitive
            (1.15, 5, (20, 20)),  # Less sensitive, larger min size
            (1.08, 4, (12, 12)),  # Medium sensitivity
        ]

        eyes = []
        for scaleFactor, minNeighbors, minSize in parameter_sets:
            if len(eyes) >= 2:
                break
            eyes = eye_cascade.detectMultiScale(face_roi, scaleFactor=scaleFactor, minNeighbors=minNeighbors, minSize=minSize)

        # If still no eyes detected, try with different preprocessing
        if len(eyes) < 2:
            # Try with histogram equalization
            face_roi_eq = cv2.equalizeHist(face_roi)
            for scaleFactor, minNeighbors, minSize in parameter_sets:
                if len(eyes) >= 2:
                    break
                eyes = eye_cascade.detectMultiScale(face_roi_eq, scaleFactor=scaleFactor, minNeighbors=minNeighbors, minSize=minSize)

        if len(eyes) >= 2:
            # Sort eyes by x position (left to right)
            eyes = sorted(eyes, key=lambda e: e[0])

            # Take the two most likely eyes (first two after sorting)
            eye1_center = (eyes[0][0] + eyes[0][2]//2, eyes[0][1] + eyes[0][3]//2)
            eye2_center = (eyes[1][0] + eyes[1][2]//2, eyes[1][1] + eyes[1][3]//2)

            # Eye distance (Euclidean distance between eye centers)
            features["eye_distance"] = float(np.sqrt((eye2_center[0] - eye1_center[0])**2 + (eye2_center[1] - eye1_center[1])**2))

            # Store individual eye positions
            features["eye1_x"] = eye1_center[0]
            features["eye1_y"] = eye1_center[1]
            features["eye2_x"] = eye2_center[0]
            features["eye2_y"] = eye2_center[1]

            # Eye sizes
            features["eye1_width"] = float(eyes[0][2])
            features["eye1_height"] = float(eyes[0][3])
            features["eye2_width"] = float(eyes[1][2])
            features["eye2_height"] = float(eyes[1][3])
            eyes_detected = True

        # If still no eyes detected, estimate based on face proportions
        if not eyes_detected:
            # Estimate eye positions based on typical facial proportions
            # Eyes are typically at 20-35% down from top of face, spaced about eye_width apart
            eye_y = int(h * 0.25)  # Eyes at 25% down the face height
            eye_width = int(w * 0.15)  # Eye width is about 15% of face width
            eye_height = int(h * 0.08)  # Eye height is about 8% of face height

            # Left eye position (centered in left half of face)
            left_eye_x = int(w * 0.25)
            # Right eye position (centered in right half of face)
            right_eye_x = int(w * 0.75)

            # Only estimate if positions are reasonable
            if left_eye_x + eye_width//2 < right_eye_x - eye_width//2:
                # Calculate estimated eye distance
                estimated_eye_distance = float(right_eye_x - left_eye_x)
                features["eye_distance"] = estimated_eye_distance
                features["eye_distance_estimated"] = True

                # Store estimated positions
                features["eye1_x"] = left_eye_x
                features["eye1_y"] = eye_y
                features["eye2_x"] = right_eye_x
                features["eye2_y"] = eye_y

                # Estimated eye sizes
                features["eye1_width"] = float(eye_width)
                features["eye1_height"] = float(eye_height)
                features["eye2_width"] = float(eye_width)
                features["eye2_height"] = float(eye_height)

        # Mouth detection for lip width - try multiple approaches
        mouth_found = False

        # Try smile cascade first (more restrictive)
        mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        mouths = mouth_cascade.detectMultiScale(face_roi, scaleFactor=1.5, minNeighbors=10)

        if len(mouths) > 0:
            mouth_found = True
            mx, my, mw, mh = mouths[0]
            features["lip_width"] = float(mw)
            features["lip_height"] = float(mh)
            features["mouth_x"] = mx
            features["mouth_y"] = my

        # If smile detection fails, try to find mouth region based on face proportions
        if not mouth_found:
            # Typical mouth region is in lower third of face
            mouth_region_y = int(h * 0.6)  # Start from 60% down the face
            mouth_region_h = int(h * 0.4)  # Lower 40% of face
            mouth_roi = face_roi[mouth_region_y:mouth_region_y + mouth_region_h, :]

            if mouth_roi.size > 0:
                # Use edge detection to find mouth-like features
                edges = cv2.Canny(mouth_roi, 50, 150)
                contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    # Find the largest contour in the mouth region
                    largest_contour = max(contours, key=cv2.contourArea)
                    area = cv2.contourArea(largest_contour)

                    if area > 50:  # Minimum area threshold
                        x, y, w, h = cv2.boundingRect(largest_contour)
                        features["lip_width"] = float(w)
                        features["lip_height"] = float(h)
                        features["mouth_area"] = float(area)
                        mouth_found = True

        # If still no mouth found, estimate based on face width
        if not mouth_found:
            # Estimate mouth width as roughly 1/3 of face width
            estimated_mouth_width = w * 0.35
            features["lip_width"] = float(estimated_mouth_width)
            features["lip_height"] = float(h * 0.08)  # Estimate height
            features["mouth_estimated"] = True


    # Body detection for pose estimation (knees, ankles)
    try:
        body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')
        if not body_cascade.empty():
            bodies = body_cascade.detectMultiScale(gray, 1.1, 3)

            if len(bodies) > 0:
                bx, by, bw, bh = bodies[0]

                # Approximate knee and ankle positions (basic approximation)
                knee_y = int(bh * 0.7)  # Approximate knee position
                ankle_y = int(bh * 0.9)  # Approximate ankle position

                if knee_y < bh and ankle_y < bh:
                    # Simple width measurements - use body width as approximation
                    features["knee_width"] = float(bw * 0.8)  # Approximate knee width
                    features["ankle_width"] = float(bw * 0.6)  # Approximate ankle width
    except:
        # Body cascade not available or failed
        pass

    # Hand detection for finger spread
    hand_cascade_path = cv2.data.haarcascades + 'haarcascade_hand.xml'
    if os.path.exists(hand_cascade_path):
        try:
            hand_cascade = cv2.CascadeClassifier(hand_cascade_path)
            if not hand_cascade.empty():
                hands = hand_cascade.detectMultiScale(gray, 1.1, 4)

                if len(hands) >= 2:
                    # Sort hands by x position
                    hands = sorted(hands, key=lambda h: h[0])
                    hand1_center = hands[0][0] + hands[0][2]//2
                    hand2_center = hands[1][0] + hands[1][2]//2

                    # Finger spread approximation (distance between hand centers)
                    features["finger_spread"] = float(abs(hand2_center - hand1_center))
        except:
            # Hand detection failed
            pass

    return {
        "input_type": "image",
        "landmark_features": features
    }

def extract_video_features(video_path):
    """Extract basic temporal features from video"""
    cap = cv2.VideoCapture(video_path)

    face_sizes = []
    motion_values = []
    lip_movement_values = []
    frames = 0
    prev_frame = None

    # Face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    # Mouth detection
    mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frames += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Face detection
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_sizes.append(w * h)

            # Mouth detection within face region
            face_roi = gray[y:y+h, x:x+w]
            mouths = mouth_cascade.detectMultiScale(face_roi, 1.5, 15)
            if len(mouths) > 0:
                mx, my, mw, mh = mouths[0]
                # Use mouth width as lip movement indicator
                lip_movement_values.append(float(mw))

        # Motion detection (simple frame difference)
        if prev_frame is not None:
            frame_diff = cv2.absdiff(gray, prev_frame)
            motion_values.append(float(np.mean(frame_diff)))
        prev_frame = gray

        # Limit to first 30 frames for efficiency
        if frames >= 30:
            break

    cap.release()

    features = {
        "frames_processed": frames,
        "face_size_variance": round(float(np.var(face_sizes)), 6) if face_sizes else 0.0,
        "motion_variance": round(float(np.var(motion_values)), 6) if motion_values else 0.0,
        "lip_movement_variance": round(float(np.var(lip_movement_values)), 6) if lip_movement_values else 0.0,
        "avg_face_size": round(float(np.mean(face_sizes)), 2) if face_sizes else 0.0,
        "avg_motion": round(float(np.mean(motion_values)), 2) if motion_values else 0.0,
        "avg_lip_movement": round(float(np.mean(lip_movement_values)), 2) if lip_movement_values else 0.0
    }

    return {
        "input_type": "video",
        "temporal_features": features
    }

def process_input(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".jpg", ".png", ".jpeg"]:
        return extract_image_features(file_path)
    elif ext in [".mp4", ".avi", ".mov"]:
        return extract_video_features(file_path)
    else:
        raise ValueError("Unsupported file type")
