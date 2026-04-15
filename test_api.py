"""Test all API endpoints."""
import urllib.request
import json

BASE = "http://localhost:5000"

def test(method, path, payload=None):
    try:
        url = BASE + path
        if payload:
            data = json.dumps(payload).encode()
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        else:
            req = urllib.request.Request(url)
        resp = urllib.request.urlopen(req, timeout=5)
        body = json.loads(resp.read().decode())
        keys = list(body.keys()) if isinstance(body, dict) else f"{len(body)} items"
        print(f"  ✅ {method:4s} {path:32s} → {resp.status} | {keys}")
        return True
    except urllib.error.HTTPError as e:
        print(f"  ⚠️  {method:4s} {path:32s} → {e.code} {e.reason}")
        return False
    except Exception as e:
        print(f"  ❌ {method:4s} {path:32s} → {str(e)[:60]}")
        return False

print("=" * 65)
print("  QuantBot AI — API Endpoint Test")
print("=" * 65)

passed = 0
total = 0

# GET endpoints
for ep in [
    "/api/status",
    "/api/portfolio",
    "/api/trades",
    "/api/signals",
    "/api/performance",
    "/api/models",
    "/api/config",
    "/api/equity-curve",
]:
    total += 1
    if test("GET", ep):
        passed += 1

print()

# POST endpoints
for ep, payload in [
    ("/api/start-bot", {"mode": "paper"}),
    ("/api/stop-bot", {}),
]:
    total += 1
    if test("POST", ep, payload):
        passed += 1

print()
print("=" * 65)
print(f"  Results: {passed}/{total} endpoints passed")
print("=" * 65)
