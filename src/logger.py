# logger.py
import logging
from logging.handlers import RotatingFileHandler
# from config.config import settings

logger = logging.getLogger("doctorcf")
logger.setLevel(logging.INFO)

handler = RotatingFileHandler(
    "app.log",
    # maxBytes=settings.log_max_bytes,
    # backupCount=settings.log_backup_count,
    encoding="utf-8",
)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(filename)s - %(funcName)s:%(lineno)d - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)
