import os
from dotenv import load_dotenv
load_dotenv()
BASE_URL = os.getenv("ECONAGENT_BASE_URL", "").rstrip("/")
API_KEY = os.getenv("ECONAGENT_API_KEY", "")
MODEL = os.getenv("ECONAGENT_MODEL", "")
