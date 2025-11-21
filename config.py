import os
from dotenv import load_dotenv

load_dotenv()

DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "1234")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "facerecognition")

DATABASE_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.55))

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", 9100))

VIDEO_FPS = 30
CAMERA_INDEX = 0
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

PROCESS_EVERY_N_FRAMES = int(os.getenv("PROCESS_EVERY_N_FRAMES", 3))
DRAW_EVERY_N_FRAMES = int(os.getenv("DRAW_EVERY_N_FRAMES", 2))
STREAM_FPS = int(os.getenv("STREAM_FPS", 7))

IMOU_APP_ID = os.getenv("IMOU_APP_ID", "")
IMOU_APP_SECRET = os.getenv("IMOU_APP_SECRET", "")
IMOU_DEVICE_ID = os.getenv("IMOU_DEVICE_ID", "8H0902APAZC373D")
IMOU_CHANNEL_ID = os.getenv("IMOU_CHANNEL_ID", "0")

CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "local")

print("IMOU_APP_ID:", IMOU_APP_ID, repr(IMOU_APP_ID))
print("IMOU_APP_SECRET:", IMOU_APP_SECRET, repr(IMOU_APP_SECRET))
IMOU_REGION = os.getenv("IMOU_REGION", "sg")
print("IMOU_REGION:", IMOU_REGION, repr(IMOU_REGION))
print(f"✅ OPTIMIZATION: Process every {PROCESS_EVERY_N_FRAMES} frames")
print(f"✅ OPTIMIZATION: Draw every {DRAW_EVERY_N_FRAMES} frames")
print(f"✅ OPTIMIZATION: Stream target {STREAM_FPS} FPS")