import requests
from pathlib import Path

base_dir = Path(__file__).resolve().parent

print("Select disaster type")
print("FR - Fire")
print("FL - Flood")
print("AC - Accident")

disaster_type = input("Enter disaster type: ").strip().upper()

match disaster_type:
    case "FR":
        image_path = base_dir / "Test_data" / "Fire" / "fire2.jpg"
    case "FL":
        # image_path = base_dir / "Test_data" / "Flood" / "flooded_road.jpg"
        image_path = base_dir / "Test_data" / "Flood" / "Flood3.jpg"
    case "AC":
        image_path = base_dir / "Test_data" / "Accident" / "Accident.jpg"
    case _:
        print("Invalid disaster type")
        exit(1)

files = {
    "image": open(image_path, "rb")
}

data = {
    "params": '{"coordinates": {"latitude": 12.97, "longitude": 77.59}, "disaster_type": "' + disaster_type + '"}'
}

response = requests.post(
    "http://localhost:8000/api/v1/detect",
    files=files,
    data=data
)

result = response.json()

print(f"Detected: {result['prediction']['detected']}")
print(f"Label: {result['prediction']['label']}")
print(f"Confidence: {result['prediction']['confidence']}")
# print(f"Location: {data['params']['coordinates']} ")
