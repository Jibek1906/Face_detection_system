from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Date
from sqlalchemy.orm import relationship
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime, date
import pytz
import json


Base = declarative_base()
bishkek_tz = pytz.timezone("Asia/Bishkek")


def get_bishkek_time():
    utc_now = datetime.utcnow()
    bishkek_now = pytz.utc.localize(utc_now).astimezone(bishkek_tz)
    return bishkek_now.replace(tzinfo=None)


class Face(Base):
    __tablename__ = "faces"
   
    id = Column(Integer, primary_key=True, index=True)
    person_id = Column(Integer, index=True, nullable=True)
    photo_base64 = Column(String(length=None), nullable=True)
    embedding = Column(String(length=None), nullable=False)
    status = Column(String(50), default='new', index=True)
    total_time_seconds = Column(Float, default=0.0)
    first_seen = Column(DateTime, default=get_bishkek_time, index=True)
    last_seen = Column(DateTime, default=get_bishkek_time)
    detection_count = Column(Integer, default=1)
   
    def __repr__(self):
        return f"<Face id={self.id} person_id={self.person_id} status={self.status}>"
   
    def to_dict(self):
        return {
            "id": self.id,
            "person_id": self.person_id,
            "status": self.status,
            "total_time_seconds": round(self.total_time_seconds, 2),
            "detection_count": self.detection_count,
            "first_seen": self.first_seen.isoformat() if self.first_seen else None,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "photo_base64": self.photo_base64[:100] + "..." if self.photo_base64 else None,
            "is_employee": self.status == 'employee'
        }
   
    @staticmethod
    def embedding_to_list(embedding_json: str) -> list:
        return json.loads(embedding_json)
   
    @staticmethod
    def embedding_from_list(embedding_list) -> str:
        if hasattr(embedding_list, 'tolist'):
            embedding_list = embedding_list.tolist()
        return json.dumps(embedding_list)


class Visit(Base):
    """✅ Каждая запись = момент когда человек был замечен (с cooldown 60 сек)"""
    __tablename__ = "visits"
    id = Column(Integer, primary_key=True)
    face_id = Column(Integer, ForeignKey("faces.id"), index=True)
    timestamp = Column(DateTime, default=get_bishkek_time, index=True)
    face = relationship("Face", backref="visits", lazy="joined")


class PersonDailyVisits(Base):
    """Точное количество визитов (сессий) по каждому человеку за каждый день"""
    __tablename__ = "person_daily_visits"
    id = Column(Integer, primary_key=True)
    face_id = Column(Integer, ForeignKey("faces.id"), index=True)
    date = Column(Date, default=date.today, index=True)
    session_count = Column(Integer, default=0)

    face = relationship("Face", backref="person_daily_visits")


class DailyStats(Base):
    """Статистика по дням для каждого посетителя"""
    __tablename__ = "daily_stats"
    id = Column(Integer, primary_key=True)
    date = Column(Date, default=date.today, index=True)
    face_id = Column(Integer, ForeignKey("faces.id"), index=True)
    visit_count = Column(Integer, default=0)
    total_minutes = Column(Float, default=0.0)
   
    face = relationship("Face", backref="daily_stats")


def group_visits_to_sessions(visits, session_gap_minutes=10):
    """
    ✅ ИСПРАВЛЕНО: Группирует посещения в сессии

    Если между визитами прошло больше session_gap_minutes - это новая сессия.
    Теперь каждая сессия имеет минимум 60 секунд длительности.

    Args:
        visits: список объектов Visit
        session_gap_minutes: минимальный промежуток между сессиями (по умолчанию 10 мин)

    Returns:
        sessions: список кортежей (start_time, end_time)
        total_seconds: общее время всех сессий в секундах
    """
    if not visits:
        return [], 0

    visits_sorted = sorted(visits, key=lambda v: v.timestamp)
    sessions = []
    session_start = visits_sorted[0].timestamp
    session_end = visits_sorted[0].timestamp
    total_seconds = 0

    for v in visits_sorted[1:]:
        delta = (v.timestamp - session_end).total_seconds() / 60
        if delta > session_gap_minutes:
            session_duration = (session_end - session_start).total_seconds()
            session_duration = max(60, min(session_duration, 3600))
            total_seconds += session_duration
            sessions.append((session_start, session_end))
            session_start = v.timestamp
        session_end = v.timestamp

    session_duration = (session_end - session_start).total_seconds()
    session_duration = max(60, min(session_duration, 3600))
    total_seconds += session_duration
    sessions.append((session_start, session_end))

    return sessions, int(round(total_seconds))


def get_visit_stats_by_period(face_id, db_session, start_date=None, end_date=None):
    """
    ✅ ИСПРАВЛЕНО: Получить детальную статистику визитов за период

    Returns:
        total_sessions: общее количество сессий
        total_minutes: общее время в минутах
        unique_days: количество уникальных дней посещения
        visits_by_day: dict {date: {"sessions": N, "minutes": M}}
    """
    from datetime import timedelta

    face = db_session.query(Face).filter(Face.id == face_id).first()
    if not face:
        return 0, 0, 0, {}

    if start_date and start_date.tzinfo is None:
        import pytz
        start_date = pytz.timezone("Asia/Bishkek").localize(start_date).replace(tzinfo=None)
    if end_date and end_date.tzinfo is None:
        import pytz
        end_date = pytz.timezone("Asia/Bishkek").localize(end_date).replace(tzinfo=None)

    visits = face.visits
    if start_date:
        visits = [v for v in visits if v.timestamp >= start_date]
    if end_date:
        visits = [v for v in visits if v.timestamp <= end_date]

    if not visits:
        return 0, 0, 0, {}
   
    from collections import defaultdict
    visits_by_day = defaultdict(list)
    for v in visits:
        day = v.timestamp.date()
        visits_by_day[day].append(v)
   
    day_stats = {}
    total_sessions = 0
    total_minutes = 0
   
    for day, day_visits in visits_by_day.items():
        sessions, minutes = group_visits_to_sessions(day_visits)
        day_stats[day] = {
            "sessions": len(sessions),
            "minutes": minutes,
            "first_seen": min(v.timestamp for v in day_visits),
            "last_seen": max(v.timestamp for v in day_visits)
        }
        total_sessions += len(sessions)
        total_minutes += minutes
   
    return total_sessions, total_minutes, len(visits_by_day), day_stats


def get_visit_stats(face_id, db_session, period_days=None):
    """
    ✅ ИСПРАВЛЕНО: Получить статистику посещений для лица
    
    Args:
        face_id: ID лица
        db_session: сессия БД
        period_days: None (все время), 1 (день), 7 (неделя), 30 (месяц)
   
    Returns:
        sessions_count: количество сессий (не просто детекций)
        total_minutes: общее время в минутах
    """
    from datetime import timedelta
   
    face = db_session.query(Face).filter(Face.id == face_id).first()
    if not face:
        return 0, 0
   
    now = get_bishkek_time()
   
    if period_days:
        start_date = now - timedelta(days=period_days)
        visits = [v for v in face.visits if v.timestamp >= start_date]
    else:
        visits = face.visits
   
    if not visits:
        return 0, 0
   
    sessions, total_minutes = group_visits_to_sessions(visits)
   
    return len(sessions), total_minutes
