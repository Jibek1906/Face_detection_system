import cv2
import numpy as np
import logging
from datetime import datetime
from threading import Thread, Lock
import sys
import time
import gc
import psutil
from db import get_session, init_db
from models import Face, Visit, get_bishkek_time
from face_recognition import FaceRecognizer
from config import (
    CAMERA_INDEX, VIDEO_FPS, DISPLAY_WIDTH, DISPLAY_HEIGHT,
    SIMILARITY_THRESHOLD, API_HOST, API_PORT, CAMERA_SOURCE,
    IMOU_APP_ID, IMOU_APP_SECRET, IMOU_DEVICE_ID, IMOU_CHANNEL_ID,
    PROCESS_EVERY_N_FRAMES, DRAW_EVERY_N_FRAMES, STREAM_FPS
)
from api import run_api


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TrackedFace:
    """Временное отслеживание лица между кадрами"""
    def __init__(self, bbox, embedding, face_img):
        self.bbox = bbox
        self.embeddings = [embedding]
        self.person_id = None
        self.confidence_buffer = []
        self.frames_tracked = 0
        self.last_seen_frame = 0
        self.create_requested = False
        self.is_employee = False
        self.time_in_frame = 0.0
        self.last_update_time = time.time()
        self.avg_detection_confidence = 0.0
        self.face_img = face_img
        self.best_face_img = face_img
        self.best_confidence = 0.0
       
    def update(self, bbox, embedding, frame_num, detection_conf, face_img):
        self.bbox = bbox
        self.embeddings.append(embedding)
        if len(self.embeddings) > 10:
            self.embeddings.pop(0)
        self.frames_tracked += 1
        self.last_seen_frame = frame_num
        now = time.time()
        self.time_in_frame += now - self.last_update_time
        self.last_update_time = now
        self.avg_detection_confidence = (self.avg_detection_confidence * (self.frames_tracked - 1) + detection_conf) / self.frames_tracked
        
        if detection_conf > self.best_confidence:
            self.best_confidence = detection_conf
            self.best_face_img = face_img
       
    def get_averaged_embedding(self):
        if not self.embeddings:
            return None
        avg = np.mean(self.embeddings, axis=0)
        return avg / (np.linalg.norm(avg) + 1e-8)
   
    def iou(self, bbox):
        x1, y1, w1, h1 = self.bbox
        x2, y2, w2, h2 = bbox
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area
        return inter_area / (union_area + 1e-6)


class FaceRecognitionSystem:
    def __init__(self):
        self.recognizer = FaceRecognizer()
        self.is_running = False
        self.frame_count = 0
        self.active_faces = {}
        self.person_embeddings = {}
        self.person_to_face_id = {}
        self.person_is_employee = {}
        self.person_id_to_name = {}
        self.tracked_faces = []
        self.max_tracking_gap = 30
        self.min_frames_before_create = 6
        self.confidence_threshold = 0.7
        self.min_avg_detection_conf = 0.45
        self.imou_camera = None
       
        self.latest_frame = None
        self.frame_lock = Lock()
        self.last_frame = None
       
        self.last_visit_time = {}
        self.visit_cooldown = 60
       
    def initialize_database(self):
        try:
            init_db()
            logger.info("✓ Database initialized")
            self.load_all_embeddings()
        except Exception as e:
            logger.error(f"✗ Database initialization failed: {e}")
            raise
   
    def load_all_embeddings(self):
        """Загрузить ВСЕ эмбеддинги + статусы сотрудников"""
        try:
            db_session = get_session()
            all_faces = db_session.query(Face).all()
           
            self.person_embeddings = {}
            self.person_to_face_id = {}
            self.person_is_employee = {}
            self.person_id_to_name = {}

            for face in all_faces:
                person_id = face.person_id
                if person_id not in self.person_embeddings:
                    self.person_embeddings[person_id] = []
                    self.person_to_face_id[person_id] = face.id
                    self.person_is_employee[person_id] = (face.status == 'employee')
                    name = getattr(face, "full_name", None) or getattr(face, "name", None) or str(person_id)
                    self.person_id_to_name[person_id] = name

                embedding = np.array(
                    Face.embedding_to_list(face.embedding),
                    dtype=np.float32
                )
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
                self.person_embeddings[person_id].append(embedding)

            db_session.close()

            total_emb = sum(len(e) for e in self.person_embeddings.values())
            employees_count = sum(1 for is_emp in self.person_is_employee.values() if is_emp)
            logger.info(f"✓ Loaded {len(self.person_embeddings)} persons, {total_emb} embeddings")
            logger.info(f"✓ Employees (auto-ignored): {employees_count}")

        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
   
    def find_best_match(self, embedding: np.ndarray, use_strict=False):
        try:
            if not self.person_embeddings:
                return None, 0.0, False
           
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
           
            best_person_id = None
            best_score = 0.0
            is_employee = False
           
            for person_id, stored_embeddings in self.person_embeddings.items():
                if not stored_embeddings:
                    continue
               
                stored_array = np.array(stored_embeddings)
                similarities = np.dot(stored_array, embedding)
               
                max_score = float(np.max(similarities))
                top_n = min(5, len(similarities))
                top_indices = np.argsort(similarities)[-top_n:]
                avg_top = float(np.mean(similarities[top_indices]))
               
                final_score = 0.8 * max_score + 0.2 * avg_top
               
                if final_score > best_score:
                    best_score = final_score
                    best_person_id = person_id
                    is_employee = self.person_is_employee.get(person_id, False)
           
            import os
            strict_threshold = float(os.getenv("STRICT_SIMILARITY_THRESHOLD", "0.32"))
            normal_threshold = float(os.getenv("NORMAL_SIMILARITY_THRESHOLD", "0.38"))
            threshold = strict_threshold if use_strict else normal_threshold

            if best_score >= threshold:
                logger.debug(f"✓ Match found: Person {best_person_id}, Score: {best_score:.3f} (threshold: {threshold:.3f})")
                return best_person_id, best_score, is_employee
            else:
                logger.debug(f"✗ No match: Best score {best_score:.3f} < threshold {threshold:.3f}")
           
            return None, 0.0, False
           
        except Exception as e:
            logger.error(f"Error in find_best_match: {e}", exc_info=True)
            return None, 0.0, False
   
    def add_embedding_to_person(self, person_id: int, embedding: np.ndarray):
        try:
            if self.person_is_employee.get(person_id, False):
                return
           
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
           
            if person_id not in self.person_embeddings:
                self.person_embeddings[person_id] = []
           
            is_duplicate = False
            for existing_emb in self.person_embeddings[person_id]:
                sim = float(np.dot(embedding, existing_emb))
                if sim > 0.97:
                    is_duplicate = True
                    break
           
            if not is_duplicate:
                self.person_embeddings[person_id].append(embedding)
                if len(self.person_embeddings[person_id]) > 25:
                    self.person_embeddings[person_id].pop(0)
           
        except Exception as e:
            logger.error(f"Error adding embedding: {e}")
   
    def update_tracked_faces(self, detected_faces):
        current_frame = self.frame_count
        matched_tracks = set()
        matched_detections = set()
        now = time.time()
       
        EMBEDDING_SIM_THRESHOLD = 0.65

        for i, face_data in enumerate(detected_faces):
            bbox = (face_data['x'], face_data['y'], face_data['w'], face_data['h'])
            embedding = face_data.get('embedding')
            detection_conf = face_data.get('confidence', 0.0)
            face_img = face_data.get('face_img')

            if embedding is None or face_img is None:
                continue

            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            best_track_idx = None
            best_iou = 0.25
            best_combined_score = 0.0

            for j, track in enumerate(self.tracked_faces):
                if j in matched_tracks:
                    continue

                if current_frame - track.last_seen_frame > self.max_tracking_gap:
                    continue

                iou = track.iou(bbox)
                track_emb = track.embeddings[-1] if track.embeddings else None
                emb_sim = float(np.dot(embedding, track_emb)) if track_emb is not None else 0.0

                combined_score = 0.7 * iou + 0.3 * emb_sim

                if iou > best_iou and emb_sim > EMBEDDING_SIM_THRESHOLD and combined_score > best_combined_score:
                    best_iou = iou
                    best_combined_score = combined_score
                    best_track_idx = j

            if best_track_idx is not None:
                self.tracked_faces[best_track_idx].update(bbox, embedding, current_frame, detection_conf, face_img)
                matched_tracks.add(best_track_idx)
                matched_detections.add(i)
            else:
                new_track = TrackedFace(bbox, embedding, face_img)
                new_track.last_seen_frame = current_frame
                new_track.last_update_time = now
                new_track.avg_detection_confidence = detection_conf
                self.tracked_faces.append(new_track)
                matched_detections.add(i)

        max_gap_seconds = 1.5
        self.tracked_faces = [
            track for track in self.tracked_faces
            if (current_frame - track.last_seen_frame) / VIDEO_FPS <= max_gap_seconds
        ]

        return matched_detections
   
    def process_tracked_face(self, track: TrackedFace):
        try:
            avg_embedding = track.get_averaged_embedding()
            if avg_embedding is None:
                return None

            if track.avg_detection_confidence < self.min_avg_detection_conf:
                logger.debug(f"Skipped low-quality track: avg_conf={track.avg_detection_confidence:.3f}")
                return None

            db_session = get_session()

            try:
                matched_person_id, similarity, is_employee = self.find_best_match(avg_embedding)

                TEMPORAL_SIM_THRESHOLD = 0.30
                N_FRAMES = 5
                temp_buffer = track.confidence_buffer[-N_FRAMES:] if len(track.confidence_buffer) >= N_FRAMES else track.confidence_buffer
                avg_sim = np.mean(temp_buffer) if temp_buffer else similarity

                if matched_person_id and avg_sim > TEMPORAL_SIM_THRESHOLD:
                    track.person_id = matched_person_id
                    track.is_employee = is_employee
                    track.confidence_buffer.append(similarity)

                    face_id = self.person_to_face_id.get(matched_person_id)
                    face = db_session.query(Face).filter(Face.id == face_id).first()

                    if face:
                        now = get_bishkek_time()

                        if is_employee:
                            face.last_seen = now
                            db_session.commit()
                            logger.debug(f"🔒 EMPLOYEE #{matched_person_id} detected - IGNORED")
                            return {
                                "face_id": face.id,
                                "person_id": matched_person_id,
                                "similarity": similarity,
                                "tracked_frames": track.frames_tracked,
                                "is_employee": True
                            }
                        else:
                            should_record_visit = True
                            if matched_person_id in self.last_visit_time:
                                time_diff = (now - self.last_visit_time[matched_person_id]).total_seconds()
                                if time_diff < self.visit_cooldown:
                                    should_record_visit = False
                            
                            if should_record_visit:
                                if face.id not in self.active_faces:
                                    self.active_faces[face.id] = now
                                    face.detection_count += 1
                                    logger.info(f"✓ VISITOR #{matched_person_id} | Sim: {similarity:.3f} | AvgConf: {track.avg_detection_confidence:.3f}")

                                face.last_seen = now
                                self.add_embedding_to_person(matched_person_id, avg_embedding)

                                visit = Visit(face_id=face.id, timestamp=now)
                                db_session.add(visit)
                                db_session.commit()
                                
                                self.last_visit_time[matched_person_id] = now

                            return {
                                "face_id": face.id,
                                "person_id": matched_person_id,
                                "similarity": similarity,
                                "tracked_frames": track.frames_tracked,
                                "is_employee": False
                            }
               
                track.confidence_buffer.append(0.0)
               
                if track.frames_tracked >= self.min_frames_before_create and not track.create_requested:
                    if track.avg_detection_confidence < self.min_avg_detection_conf:
                        logger.debug(f"Rejected new person: low avg_conf={track.avg_detection_confidence:.3f}")
                        return None
                   
                    strict_match, strict_sim, is_employee = self.find_best_match(avg_embedding, use_strict=True)
                   
                    if strict_match:
                        logger.info(f"⚠ STRICT match: Person {strict_match}, sim={strict_sim:.3f}")
                        track.person_id = strict_match
                        track.is_employee = is_employee
                       
                        face_id = self.person_to_face_id.get(strict_match)
                        face = db_session.query(Face).filter(Face.id == face_id).first()
                       
                        if face:
                            now = get_bishkek_time()
                            face.last_seen = now
                           
                            if not is_employee:
                                should_record = True
                                if strict_match in self.last_visit_time:
                                    time_diff = (now - self.last_visit_time[strict_match]).total_seconds()
                                    if time_diff < self.visit_cooldown:
                                        should_record = False
                                
                                if should_record:
                                    if face.id not in self.active_faces:
                                        self.active_faces[face.id] = now
                                        face.detection_count += 1
                                    self.add_embedding_to_person(strict_match, avg_embedding)
                                    
                                    visit = Visit(face_id=face.id, timestamp=now)
                                    db_session.add(visit)
                                    self.last_visit_time[strict_match] = now
                           
                            db_session.commit()
                           
                            return {
                                "face_id": face.id,
                                "person_id": strict_match,
                                "similarity": strict_sim,
                                "tracked_frames": track.frames_tracked,
                                "is_employee": is_employee
                            }
                   
                    avg_confidence = np.mean(track.confidence_buffer[-10:]) if track.confidence_buffer else 0
                   
                    if avg_confidence < 0.30:
                        track.create_requested = True
                       
                        max_person_id = db_session.query(Face.person_id).order_by(
                            Face.person_id.desc()
                        ).first()
                        new_person_id = (max_person_id[0] + 1) if max_person_id and max_person_id[0] else 1
                       
                        last_embedding = track.embeddings[-1]

                        face_img = track.best_face_img

                        if face_img is not None and face_img.size > 0:
                            photo_base64 = self.recognizer.face_to_base64(face_img)
                            if not photo_base64:
                                logger.warning("photo_base64 is empty after encoding!")
                        else:
                            logger.warning("face_img is empty, cannot save photo_base64!")
                            photo_base64 = ""

                        embedding_json = Face.embedding_from_list(last_embedding)

                        new_face = Face(
                            person_id=new_person_id,
                            photo_base64=photo_base64,
                            embedding=embedding_json,
                            status='new',
                            total_time_seconds=0.0,
                            detection_count=1
                        )
                        db_session.add(new_face)
                        db_session.commit()
                        db_session.refresh(new_face)

                        self.person_embeddings[new_person_id] = []
                        self.person_to_face_id[new_person_id] = new_face.id
                        self.person_is_employee[new_person_id] = False

                        for emb in track.embeddings:
                            self.add_embedding_to_person(new_person_id, emb)

                        track.person_id = new_person_id
                        track.is_employee = False
                        self.active_faces[new_face.id] = get_bishkek_time()
                        
                        now = get_bishkek_time()
                        visit = Visit(face_id=new_face.id, timestamp=now)
                        db_session.add(visit)
                        db_session.commit()
                        self.last_visit_time[new_person_id] = now

                        logger.info(f"★ NEW VISITOR #{new_person_id} | Frames: {track.frames_tracked} | AvgConf: {track.avg_detection_confidence:.3f}")

                        return {
                            "face_id": new_face.id,
                            "person_id": new_person_id,
                            "similarity": 1.0,
                            "tracked_frames": track.frames_tracked,
                            "is_employee": False
                        }
               
                return None
                   
            finally:
                db_session.close()
           
        except Exception as e:
            logger.error(f"Error processing tracked face: {e}", exc_info=True)
            return None
   
    def update_face_times(self):
        """DEPRECATED: Больше не используется, минуты считаются через сессии"""
        pass

    def draw_faces(self, frame: np.ndarray, detected_faces: list) -> np.ndarray:
        """Рисуем только АКТИВНЫЕ треки"""
        for track in self.tracked_faces:
            if track.person_id is not None and self.frame_count - track.last_seen_frame <= 2:
                x, y, w, h = track.bbox
                person_id = track.person_id
               
                if self.person_is_employee.get(person_id, False):
                    label = "Employee"
                    color = (255, 220, 120)
                else:
                    label = f"Client {person_id}"
                    color = (180, 255, 180)
               
                font_scale = 0.45
                thickness = 1
                text_x = x + w // 2
                text_y = max(y - 5, 12)
               
                (text_w, text_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )
                text_x = text_x - text_w // 2
               
                cv2.putText(
                    frame, label, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA
                )
       
        return frame
   
    def initialize_camera(self):
        """Инициализировать камеру"""
        if CAMERA_SOURCE == "imou":
            logger.info("📹 Initializing Imou camera...")
            try:
                from imou_camera import ImouCamera
                self.imou_camera = ImouCamera()
                cap = self.imou_camera.get_video_capture()
                logger.info(f"✓ Imou camera connected: {IMOU_DEVICE_ID}")
                return cap
            except Exception as e:
                logger.error(f"✗ Failed to connect Imou camera: {e}")
                logger.info("Falling back to local camera...")
                return self._initialize_local_camera()
        else:
            return self._initialize_local_camera()
   
    def _initialize_local_camera(self):
        """Инициализировать локальную камеру"""
        logger.info("📹 Initializing local camera...")
        cap = cv2.VideoCapture(CAMERA_INDEX)
       
        if not cap.isOpened():
            logger.error("✗ Failed to open local camera")
            return None
       
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, VIDEO_FPS)
       
        logger.info(f"✓ Local camera: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT} @ {VIDEO_FPS}fps")
        return cap
   
    def run_video_capture(self):
        logger.info("Starting video capture...")
       
        cap = self.initialize_camera()
       
        if cap is None:
            logger.error("✗ Failed to initialize any camera")
            return
       
        logger.info(f"✓ Persons loaded: {len(self.person_embeddings)}")
        logger.info(f"✓ Employees (AUTO-IGNORED): {sum(1 for v in self.person_is_employee.values() if v)}")
        logger.info(f"✅ OPTIMIZATION: Processing every {PROCESS_EVERY_N_FRAMES} frames")
        logger.info(f"✅ OPTIMIZATION: Drawing every {DRAW_EVERY_N_FRAMES} frames")
        logger.info("Press 'q' to quit | 'r' to reload")
        logger.info(f"ADMIN: http://{API_HOST}:{API_PORT}/")
       
        camera_source_display = "Imou Cloud" if CAMERA_SOURCE == "imou" else "Local"
        logger.info(f"📹 Camera source: {camera_source_display}")
       
        self.is_running = True
        last_reload_status = time.time()

        try:
            process = psutil.Process()
            last_mem_log = time.time()
           
            while self.is_running:
                ret, frame = cap.read()

                current_visitors = set()
                current_employees = set()
               
                if time.time() - last_mem_log > 10:
                    mem_mb = process.memory_info().rss / 1024 / 1024
                    logger.info(f"[MEMORY] RSS: {mem_mb:.1f} MB")
                    last_mem_log = time.time()
               
                if not ret:
                    logger.error("Failed to read frame")
                   
                    if CAMERA_SOURCE == "imou" and self.imou_camera:
                        logger.info("🔄 Attempting to reconnect Imou camera...")
                        time.sleep(5)
                        try:
                            cap.release()
                            gc.collect()
                            cap = self.imou_camera.get_video_capture()
                            logger.info("✓ Imou camera reconnected")
                            continue
                        except Exception as e:
                            logger.error(f"✗ Reconnection failed: {e}")
                            break
                    else:
                        break
               
                self.frame_count += 1
               
                should_process = (self.frame_count % PROCESS_EVERY_N_FRAMES) == 0
                should_draw = (self.frame_count % DRAW_EVERY_N_FRAMES) == 0
               
                detected_faces = []
                if should_process:
                    detected_faces = self.recognizer.detect_faces(frame)
                    self.update_tracked_faces(detected_faces)
               
                    current_visitors = set()
                    current_employees = set()
                   
                    for track in self.tracked_faces:
                        if self.frame_count - track.last_seen_frame <= 2:
                            result = self.process_tracked_face(track)
                            if result and result.get("person_id"):
                                if result.get("is_employee"):
                                    current_employees.add(result["person_id"])
                                else:
                                    current_visitors.add(result["person_id"])
               
                current_time = time.time()
                if current_time - last_reload_status >= 10.0:
                    self.load_all_embeddings()
                    last_reload_status = current_time
               
                if should_draw:
                    active_tracks = len([t for t in self.tracked_faces
                                       if self.frame_count - t.last_seen_frame <= 2])
                   
                    camera_info = f"[{camera_source_display}]"
                    info_text = (f"{camera_info} Frame: {self.frame_count} | Tracking: {active_tracks} | "
                               f"Visitors: {len(current_visitors)} | Employees: {len(current_employees)} (ignored)")
                    cv2.putText(frame, info_text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                   
                    cv2.putText(frame, f"Admin: http://{API_HOST}:{API_PORT}/ | Q=Quit R=Reload", (10, DISPLAY_HEIGHT - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                   
                    frame = self.draw_faces(frame, detected_faces)
                    cv2.imshow("Face System", frame)

                with self.frame_lock:
                    self.latest_frame = frame
               
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Shutdown requested")
                    break
                elif key == ord('r'):
                    logger.info("Reloading embeddings...")
                    self.load_all_embeddings()
           
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Video capture error: {e}", exc_info=True)
        finally:
            self.last_frame = None
            with self.frame_lock:
                self.latest_frame = None
            gc.collect()
           
            self.is_running = False
            cap.release()
            cv2.destroyAllWindows()
            logger.info("✓ System stopped")


import threading
import os


def reload_watcher(system: FaceRecognitionSystem):
    while True:
        if os.path.exists("RELOAD_EMBEDDINGS.flag"):
            logger.info("Reloading embeddings due to flag...")
            system.load_all_embeddings()
            os.remove("RELOAD_EMBEDDINGS.flag")
        time.sleep(1)


def main():
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║    Face Recognition System v10.0 - FIXED ANALYTICS            ║
    ║    ✅ Правильные визиты  ✅ Фото сохраняются  ✅ Меньше CPU   ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)
   
    try:
        system = FaceRecognitionSystem()
        system.initialize_database()

        import video_state
        video_state.global_face_system = system
       
        logger.info(f"Starting API server on http://{API_HOST}:{API_PORT}...")
        logger.info(f"Admin panel: http://{API_HOST}:{API_PORT}/")
        api_thread = Thread(target=run_api, daemon=True)
        api_thread.start()

        watcher_thread = threading.Thread(target=reload_watcher, args=(system,), daemon=True)
        watcher_thread.start()
       
        time.sleep(2)
       
        system.run_video_capture()
       
        logger.info("✓ Shutdown complete")
       
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
