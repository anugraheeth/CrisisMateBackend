import json
import io
from PIL import Image
from fastapi import UploadFile
from schemas.disaster import DetectionRequest

# ALLOWED IMAGE FORMATS
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


async def validate_and_open_image(file: UploadFile) -> tuple[Image.Image, bytes]:
    """
    Validates the uploaded file:
    checks extension is allowed
    checks file size doesn't exceed limit
    opens and returns a PIL Image + raw bytes

    Raises ValueError with a clear message on any failure.
    """
    # Check extension
    filename = file.filename or ""
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Invalid file type '{suffix}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Read file content
    content = await file.read()

    # Check size
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            f"File exceeds max size of {MAX_FILE_SIZE_MB}MB "
            f"(received {len(content) / (1024 * 1024):.2f}MB)"
        )

    # Open as PIL Image
    try:
        image = Image.open(io.BytesIO(content))
        image.verify()                           # catches corrupted files
        image = Image.open(io.BytesIO(content))  # re-open after verify (verify closes stream)
        return image, content
    except Exception as e:
        raise ValueError(f"Could not read image: {str(e)}")


def parse_request_params(params: str) -> DetectionRequest:
    """
    Parses the JSON string sent as a form field into a DetectionRequest.
    The user sends coordinates + disaster_type as a JSON string alongside
    the image file (multipart/form-data requires this split).
    """
    try:
        data = json.loads(params)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in params: {str(e)}")

    try:
        return DetectionRequest(**data)
    except Exception as e:
        raise ValueError(f"Validation error in params: {str(e)}")