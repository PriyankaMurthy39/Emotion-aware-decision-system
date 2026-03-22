import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "journal_text": "I feel exhausted and stressed",
    "sleep_hours": 4,
    "stress_level": 5,
    "energy_level": 2
}

response = requests.post(url, json=data)

print(response.json())