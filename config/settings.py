from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    flood_classify_path: str = str(BASE_DIR / "models" /"classification_models"/ "floodclassifybest.pt")
    fire_classify_path: str = str(BASE_DIR / "models" / "classification_models" / "fireclassifybest.pt")
    accident_classify_path: str = str(BASE_DIR / "models" / "classification_models" / "accidentclassifybestv2.pt")

    flood_detect_path: str = str(BASE_DIR / "models" / "detection_models" / "flooddetectbest.pt")
    fire_detect_path: str = str(BASE_DIR / "models" / "detection_models" / "firedetectbest.pt")
    accident_detect_path: str = str(BASE_DIR / "models" / "detection_models" / "accidentdetectbest.pt")

    confidence_threshold: float = 0.6
    flood_min_confidence: float = 0.25

settings = Settings()
