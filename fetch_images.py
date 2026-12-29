"""Download sample photos from Wikimedia Commons and record their source and licence in SOURCES.md."""
import json, time, urllib.request, urllib.parse, urllib.error
from pathlib import Path

UA = {"User-Agent": "student-cv-coursework/1.0"}
# file: (search words, which search result to take)
WANT = {
    "Task01/data/urban_01": ("Oxford Street London pedestrians bus", 0),
    "Task01/data/urban_02": ("London street bus people", 0),
    "Task01/data/urban_03": ("India road traffic", 0),
    "Task01/data/urban_04": ("street pedestrians cars buildings", 0),
    "Task01/data/urban_05": ("city intersection cars pedestrians", 0),
    "Task02/data/road": ("pothole asphalt", 0),
    "Task02/data/bridge": ("highway bridge concrete", 0),
    "Task02/data/building": ("office building facade", 0),
    "Task02/data/public_wall": ("cracked concrete wall", 0),
}

def get(url):
    for attempt in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60)
            if not r.headers.get("mediawiki-api-error"):
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
        time.sleep(10 * (attempt + 1))
    raise RuntimeError("server busy: " + url)

log = Path("SOURCES.json")
sources = json.loads(log.read_text()) if log.exists() else {}
for name, (words, pick) in WANT.items():
    path = Path(name + ".jpg")
    if path.exists():
        continue
    query = urllib.parse.urlencode({"action": "query", "format": "json", "generator": "search",
        "gsrsearch": words + " filetype:bitmap", "gsrnamespace": 6, "gsrlimit": pick + 1,
        "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": 1280})
    try:
        pages = json.loads(get("https://commons.wikimedia.org/w/api.php?" + query)).get("query", {}).get("pages", {})
        page = sorted(pages.values(), key=lambda p: p["index"])[pick]
        info = page["imageinfo"][0]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(info["thumburl"]))
    except Exception as e:
        print("FAILED", name, repr(e)[:150])
        continue
    sources[name + ".jpg"] = [page["title"], info["descriptionurl"],
                              info["extmetadata"].get("LicenseShortName", {}).get("value", "?")]
    log.write_text(json.dumps(sources, indent=1))
    print(name, page["title"])
    time.sleep(5)

rows = "".join(f"| {f} | [{t}]({u}) | {lic} |\n" for f, (t, u, lic) in sorted(sources.items()))
Path("SOURCES.md").write_text("# Image sources\n\n| File | Wikimedia Commons page | Licence |\n|---|---|---|\n" + rows, encoding="utf-8")
