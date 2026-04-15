import urllib.request, json

url = "http://localhost:5000/api/data/BTC-USD"
resp = urllib.request.urlopen(url, timeout=10)
data = json.loads(resp.read())
print(f"Status: {resp.status}")
print(f"Candles: {data['count']}")
if data['count'] > 0:
    print(f"First: {data['candles'][0]}")
    print(f"Last:  {data['candles'][-1]}")
else:
    print("NO DATA RETURNED")
