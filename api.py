from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
import cv2
from imou_camera import ImouCamera
import threading
import time
import numpy as np
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import desc, func, and_
from datetime import datetime, timedelta
import logging
import os
from db import get_db, init_db
from models import Face, Visit, group_visits_to_sessions
from config import API_HOST, API_PORT
from pydantic import BaseModel
import asyncio


logger = logging.getLogger(__name__)

app = FastAPI(title="Face Recognition API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FaceResponse(BaseModel):
    id: int
    status: str
    total_time_seconds: float
    detection_count: int
    first_seen: str
    last_seen: str


class FaceStatsResponse(BaseModel):
    id: int
    status: str
    last_seen: str
    first_seen: str
    visits_today: int
    visits_week: int
    visits_month: int


class FacesListResponse(BaseModel):
    total_count: int
    new_faces: int
    known_faces: int
    faces: list


@app.on_event("startup")
async def startup():
    init_db()
    logger.info("API startup complete")


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.get("/", tags=["Admin"])
async def admin_panel():
    """Вернуть админ панель"""
    admin_html_path = os.path.join(os.path.dirname(__file__), 'admin.html')
   
    if not os.path.exists(admin_html_path):
        raise HTTPException(
            status_code=404,
            detail="⚠️ Admin Dashboard Not Found\nСоздайте файл admin.html в корне проекта.\n\nAPI документация: /docs"
        )
   
    return FileResponse(admin_html_path)


@app.get("/faces", response_model=FacesListResponse, tags=["Faces"])
async def get_faces(db: Session = Depends(get_db)):
    """✅ ИСПРАВЛЕНО: Правильный подсчет визитов через сессии"""
    try:
        db.expire_all()
        faces = db.query(Face).order_by(desc(Face.last_seen)).all()
        new_count = len([f for f in faces if f.status == 'new'])
        known_count = len([f for f in faces if f.status == 'known'])

        now = datetime.utcnow()
        today_start = datetime(now.year, now.month, now.day)
        week_ago = now - timedelta(days=7)
        month_ago = now - timedelta(days=30)

        faces_data = []
        for f in faces:
            all_visits = db.query(Visit).filter(Visit.face_id == f.id).order_by(Visit.timestamp).all()
            
            visits_today_list = [v for v in all_visits if v.timestamp >= today_start]
            visits_week_list = [v for v in all_visits if v.timestamp >= week_ago]
            visits_month_list = [v for v in all_visits if v.timestamp >= month_ago]
            
            sessions_today, seconds_today = group_visits_to_sessions(visits_today_list)
            sessions_week, seconds_week = group_visits_to_sessions(visits_week_list)
            sessions_month, seconds_month = group_visits_to_sessions(visits_month_list)
            sessions_all, seconds_all = group_visits_to_sessions(all_visits)
            
            faces_data.append({
                "id": f.id,
                "person_id": f.person_id,
                "status": f.status,
                "first_seen": f.first_seen.isoformat(),
                "last_seen": f.last_seen.isoformat(),
                "photo_base64": f.photo_base64 if f.photo_base64 else "",
                "total_time_seconds": float(getattr(f, "total_time_seconds", 0.0)),
                
                "visits_today": len(sessions_today),
                "visits_week": len(sessions_week),
                "visits_month": len(sessions_month),
                "visits_all": len(sessions_all),
                "seconds_today": seconds_today,
                "seconds_week": seconds_week,
                "seconds_month": seconds_month,
                "seconds_all": seconds_all,
                "sessions_today": len(sessions_today),
                "sessions_week": len(sessions_week),
                "sessions_month": len(sessions_month),
            
                "visits": [v.timestamp.isoformat() for v in all_visits]
            })

        return FacesListResponse(
            total_count=len(faces),
            new_faces=new_count,
            known_faces=known_count,
            faces=faces_data
        )
    except Exception as e:
        logger.error(f"Error fetching faces: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/analytics/total", tags=["Analytics"])
async def get_total_analytics(db: Session = Depends(get_db)):
    """✅ ИСПРАВЛЕНО: Общая статистика за всё время"""
    try:
        total_unique_visitors = db.query(Face).filter(
            Face.status != 'employee'
        ).count()
        employee_ids = db.query(Face.id).filter(Face.status == 'employee').all()
        employee_ids = [eid[0] for eid in employee_ids]
        visitor_faces = db.query(Face).filter(Face.status != 'employee').all()
        
        total_sessions = 0
        for face in visitor_faces:
            visits = db.query(Visit).filter(Visit.face_id == face.id).order_by(Visit.timestamp).all()
            sessions, _ = group_visits_to_sessions(visits)
            total_sessions += len(sessions)
       
        return {
            "total_unique_visitors": total_unique_visitors,
            "total_visits": total_sessions
        }
    except Exception as e:
        logger.error(f"Error fetching total analytics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/faces/{face_id}", tags=["Faces"])
async def get_face_detail(face_id: int, db: Session = Depends(get_db)):
    """✅ ИСПРАВЛЕНО: Детальная информация с правильными сессиями"""
    try:
        face = db.query(Face).filter(Face.id == face_id).first()
        if not face:
            raise HTTPException(status_code=404, detail="Face not found")
    
        visits = db.query(Visit).filter(Visit.face_id == face_id).order_by(Visit.timestamp).all()
        sessions, total_seconds = group_visits_to_sessions(visits)
       
        return {
            "id": face.id,
            "person_id": face.person_id,
            "status": face.status,
            "first_seen": face.first_seen.isoformat(),
            "last_seen": face.last_seen.isoformat(),
            "photo_base64": face.photo_base64 if face.photo_base64 else "",
            "embedding_size": len(Face.embedding_to_list(face.embedding)),
            "visits": [v.timestamp.isoformat() for v in visits],
            "total_visits": len(sessions),
            "total_seconds": total_seconds,
            "sessions": [
                {
                    "start": s[0].isoformat(),
                    "end": s[1].isoformat(),
                    "duration_seconds": int((s[1] - s[0]).total_seconds())
                }
                for s in sessions
            ]
        }
    except Exception as e:
        logger.error(f"Error fetching face detail: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reset", tags=["Admin"])
async def reset_database(db: Session = Depends(get_db)):
    try:
        visits_count = db.query(Visit).delete()
        faces_count = db.query(Face).delete()
        db.commit()
        logger.warning(f"Database reset: {faces_count} faces and {visits_count} visits deleted")
       
        await notify_update()
       
        return {
            "message": f"Deleted {faces_count} faces and {visits_count} visits",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        db.rollback()
        logger.error(f"Error resetting database: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"WebSocket client connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(f"WebSocket client disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: str):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.error(f"Error broadcasting to client: {e}")
                disconnected.append(connection)
       
        for conn in disconnected:
            self.disconnect(conn)


manager = ConnectionManager()


@app.websocket("/ws/updates")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)


async def notify_update():
    await manager.broadcast("update")
    logger.info("📡 Broadcasted update to all WebSocket clients")


@app.post("/faces/{face_id}/status", tags=["Faces"])
async def update_face_status(face_id: int, status: str, db: Session = Depends(get_db)):
    """Обновить статус лица"""
    try:
        if status not in ['new', 'known', 'employee']:
            raise HTTPException(status_code=400, detail="Status must be 'new', 'known', or 'employee'")
       
        face = db.query(Face).filter(Face.id == face_id).first()
        if not face:
            raise HTTPException(status_code=404, detail="Face not found")
       
        old_status = face.status
        face.status = status
       
        db.commit()
       
        logger.info(f"✅ Face {face_id} status updated: {old_status} -> {status}")
       
        await notify_update()
       
        try:
            with open("RELOAD_EMBEDDINGS.flag", "w") as f:
                f.write("1")
            logger.info("🔄 Reload flag set for main process")
        except Exception as e:
            logger.error(f"Error setting reload flag: {e}")
       
        return {"id": face.id, "status": face.status, "message": "Status updated successfully"}
       
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error updating face status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/faces/{face_id}", tags=["Faces"])
async def delete_face(face_id: int, db: Session = Depends(get_db)):
    """Удалить запись лица"""
    try:
        face = db.query(Face).filter(Face.id == face_id).first()
        if not face:
            raise HTTPException(status_code=404, detail="Face not found")
       
        person_id = face.person_id
       
        db.query(Visit).filter(Visit.face_id == face_id).delete()
        db.delete(face)
        db.commit()
       
        logger.warning(f"🗑️ Face {face_id} (Person {person_id}) and all visits deleted")
       
        await notify_update()
       
        try:
            with open("RELOAD_EMBEDDINGS.flag", "w") as f:
                f.write("1")
        except Exception as e:
            logger.error(f"Error setting reload flag: {e}")
       
        return {"message": "Face deleted successfully", "face_id": face_id}
       
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error deleting face: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reload_embeddings", tags=["Admin"])
async def reload_embeddings():
    """Принудительная перезагрузка эмбеддингов"""
    try:
        with open("RELOAD_EMBEDDINGS.flag", "w") as f:
            f.write("1")
        logger.info("🔄 Manual reload flag set")
        return {"message": "Reload flag set", "timestamp": datetime.utcnow().isoformat()}
    except Exception as e:
        logger.error(f"Error setting reload flag: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/video_feed")
def video_feed():
    """✅ ОПТИМИЗИРОВАННЫЙ MJPEG видеопоток"""
    import video_state

    def mjpeg_stream():
        last_frame_id = None
        failed_reads = 0
        max_failed_reads = 30
       
        while True:
            try:
                system = getattr(video_state, "global_face_system", None)
               
                if not system:
                    logger.warning("System not ready")
                    time.sleep(0.5)
                    continue
               
                with system.frame_lock:
                    frame = system.latest_frame
               
                if frame is None:
                    failed_reads += 1
                    if failed_reads > max_failed_reads:
                        logger.error("No frames for 6 seconds, stream timeout")
                        break
                    time.sleep(0.2)
                    continue
               
                failed_reads = 0
               
                current_frame_id = id(frame)
                if current_frame_id == last_frame_id:
                    time.sleep(0.1)
                    continue
               
                last_frame_id = current_frame_id
               
                ret, jpeg = cv2.imencode('.jpg', frame, [
                    cv2.IMWRITE_JPEG_QUALITY, 80,
                    cv2.IMWRITE_JPEG_OPTIMIZE, 1
                ])
               
                if ret:
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
                else:
                    logger.warning("Failed to encode frame")
               
                time.sleep(0.15)
               
            except Exception as e:
                logger.error(f"Stream error: {e}")
                time.sleep(0.5)
                break

    return StreamingResponse(
        mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "close"
        }
    )


@app.get("/calendar_stats", tags=["Calendar"])
async def calendar_stats(year: int, month: int, db: Session = Depends(get_db)):
    """✅ ИСПРАВЛЕНО: Правильная статистика для календаря по СЕССИЯМ"""
    from collections import defaultdict
    from calendar import monthrange

    days_in_month = monthrange(year, month)[1]
    start_date = datetime(year, month, 1)
    end_date = datetime(year, month, days_in_month, 23, 59, 59)

    faces = db.query(Face).filter(Face.status != 'employee').all()
   
    day_stats = {}
    for day in range(1, days_in_month + 1):
        day_date = datetime(year, month, day)
        day_stats[day] = {
            "date": day_date.strftime("%Y-%m-%d"),
            "unique_visitors": 0,
            "total_sessions": 0,
            "total_seconds": 0
        }

    for face in faces:
        visits = db.query(Visit).filter(
            and_(
                Visit.face_id == face.id,
                Visit.timestamp >= start_date,
                Visit.timestamp <= end_date
            )
        ).order_by(Visit.timestamp).all()
       
        if not visits:
            continue
       
        visits_by_day = defaultdict(list)
        for v in visits:
            visits_by_day[v.timestamp.day].append(v)
       
        for day, vlist in visits_by_day.items():
            sessions, seconds = group_visits_to_sessions(vlist)
            day_stats[day]["unique_visitors"] += 1
            day_stats[day]["total_sessions"] += len(sessions)
            day_stats[day]["total_seconds"] += seconds

    return {
        "year": year,
        "month": month,
        "days": day_stats
    }


def run_api():
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")
