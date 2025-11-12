import requests

url_predict = "http://127.0.0.1:8000/predict/"

player_data = {
    "player_positions" : "ST",
    "overall" : 80,
    "potential" : 87,
    "age" : 18
}


res = requests.post(url=url_predict, json=player_data)
print(res.json())


url_update = "http://127.0.0.1:8000/update-model/"

res = requests.post(url = url_update, json={"version" : 2})

print(res)


