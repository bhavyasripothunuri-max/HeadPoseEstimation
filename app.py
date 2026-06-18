import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Start webcam
cap = cv2.VideoCapture(0)

# Variables for smoothing
prev_yaw = 0
prev_pitch = 0
prev_roll = 0

# To reduce terminal spam
frame_count = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    h, w, _ = frame.shape

    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect face landmarks
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            face_2d = []
            face_3d = []

            # Landmark IDs:
            # 33  -> Left Eye
            # 263 -> Right Eye
            # 1   -> Nose Tip
            # 61  -> Left Mouth Corner
            # 291 -> Right Mouth Corner
            # 199 -> Chin
            landmark_ids = [33, 263, 1, 61, 291, 199]

            for idx, lm in enumerate(face_landmarks.landmark):

                if idx in landmark_ids:

                    x = int(lm.x * w)
                    y = int(lm.y * h)

                    face_2d.append([x, y])
                    face_3d.append([x, y, lm.z])

                    # Draw selected landmarks
                    cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

            # Convert to NumPy arrays
            face_2d = np.array(face_2d, dtype=np.float64)
            face_3d = np.array(face_3d, dtype=np.float64)

            # Camera Matrix
            focal_length = w

            cam_matrix = np.array(
                [
                    [focal_length, 0, w / 2],
                    [0, focal_length, h / 2],
                    [0, 0, 1]
                ]
            )

            dist_matrix = np.zeros((4, 1), dtype=np.float64)

            # Estimate Head Pose
            success, rot_vec, trans_vec = cv2.solvePnP(
                face_3d,
                face_2d,
                cam_matrix,
                dist_matrix
            )

            if success:

                # Rotation matrix
                rmat, jac = cv2.Rodrigues(rot_vec)

                # Get Euler angles
                angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

                pitch = angles[0] * 360
                yaw = angles[1] * 360
                roll = angles[2] * 360

                # Smooth values
                yaw = 0.8 * prev_yaw + 0.2 * yaw
                pitch = 0.8 * prev_pitch + 0.2 * pitch
                roll = 0.8 * prev_roll + 0.2 * roll

                prev_yaw = yaw
                prev_pitch = pitch
                prev_roll = roll

                # Determine direction
                if abs(yaw) >= 50:
                    direction = "Extreme Side Profile"
                elif yaw >= 15:
                    direction = "Looking Right"
                elif yaw <= -15:
                    direction = "Looking Left"
                else:
                    direction = "Looking Forward"

                # JSON Output
                head_pose = {
                    "yaw": int(yaw),
                    "pitch": int(pitch),
                    "roll": int(roll)
                }

                # Print every 15 frames
                frame_count += 1
                if frame_count % 15 == 0:
                    print(head_pose)

                # Display angles
                cv2.putText(
                    frame,
                    f"Yaw: {int(yaw)}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Pitch: {int(pitch)}",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Roll: {int(roll)}",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    direction,
                    (20, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2
                )

    cv2.imshow("Head Pose Estimation", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()