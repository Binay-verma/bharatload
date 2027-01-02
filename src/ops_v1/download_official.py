"""Loads public data for the demand study. Run it on a computer in India:   python download_official.py

1. Official forecasts and forecast errors: Grid-India (week ahead, whole country), southern, western and northern load despatch centres
2. Archived temperature forecasts of four more weather models for 23 places (Open-Meteo, free service for non-commercial use)

It can be stopped at any time (Ctrl+C) and started again: finished files are not loaded twice. Only public pages are read, at most
two files at a time from each site, with a pause after each. At the end it writes send_1.zip, send_2.zip, ... into demand_downloads.
"""
import gzip
import html
import io
import json
import re
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote, unquote, urljoin

try:
    import requests, pypdf, truststore
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "requests", "pypdf", "truststore"])
    import requests, pypdf, truststore
truststore.inject_into_ssl()                                   # uses the certificates of the operating system, like the browser

OUT = Path(__file__).resolve().parent / "demand_downloads"
RAW, SEND = OUT / "originals", OUT / "send"
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
state, lock = {}, threading.Lock()


def say(part, text):
    with lock:
        if state.get(part) != text:
            state[part] = text
            print(f"{time.strftime('%H:%M:%S')}  {part:<18} {text}", flush=True)


def get(s, url, tries=4, **k):
    """Content of an address, None if it does not exist, an exception if the site does not answer."""
    m = k.pop("method", "GET")
    for n in range(tries):
        try:
            r = s.request(m, url, timeout=120, **k)
            if r.status_code == 404:
                return None
            if r.ok:
                return r
            err = f"answer {r.status_code}"
        except requests.exceptions.RequestException as e:
            err = type(e).__name__
        time.sleep(5 * (n + 1))
    raise RuntimeError(err)


def session():
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0 (student research on demand forecasting, RV University; python-requests)"
    return s


def clean(name):
    return re.sub(r"[^\w .'-]", "_", name).strip()


def text_of(data):
    return "\n<<page>>\n".join(p.extract_text() or "" for p in pypdf.PdfReader(io.BytesIO(data)).pages)


def many(part, jobs, keep):
    """jobs: (name, address). keep 'text': the text of a PDF is sent, the PDF stays here; 'file': the file itself is sent."""
    s, raw, out = session(), RAW / part, SEND / part
    raw.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    count = dict(done=0, missing=0, failed=0)
    samples = {n for n, _ in jobs[:: max(1, len(jobs) // 6)]}

    def one(job):
        name, url = job
        f = raw / clean(name)
        try:
            if not f.exists():
                r = get(s, url)
                time.sleep(.4)
                if r is None or r.content[:4] not in (b"%PDF", b"PK\x03\x04"):
                    count["missing"] += 1
                    return
                f.with_suffix(".part").write_bytes(r.content)
                f.with_suffix(".part").replace(f)
            t = out / (f.name + ".txt.gz")
            if keep == "file" or name in samples:
                (out / f.name).write_bytes(f.read_bytes())
            if keep == "text" and not t.exists():
                x = text_of(f.read_bytes())
                if sum(c.isdigit() for c in x) < 5:                       # a picture without text: send the file
                    (out / f.name).write_bytes(f.read_bytes())
                with gzip.open(t, "wt", encoding="utf8") as g:
                    g.write(x)
            count["done"] += 1
        except Exception as e:
            count["failed"] += 1
            with lock, open(OUT / "problems.txt", "a", encoding="utf8") as g:
                g.write(f"{part}\t{name}\t{type(e).__name__} {e}\n")
        n = sum(count.values())
        if n % 25 == 0 or n == len(jobs):
            say(part, f"{n} of {len(jobs)} files" + (f", {count['missing']} not there" if count["missing"] else "") + (f", {count['failed']} failed" if count["failed"] else ""))

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, jobs))
    return count["failed"]


# ---------------------------------------------------------------- official sources
def grid_india(kind, part, keep):
    """The list comes from the service that the page of Grid-India itself asks."""
    s = session()
    r = get(s, "https://webapi.grid-india.in/api/v1/file", json=dict(_source="GRDW", _type=kind, _fileDate="", _month="00"), method="POST")
    (SEND / part).mkdir(parents=True, exist_ok=True)
    (SEND / part / "list.json").write_text(r.text, encoding="utf8")
    jobs = {}

    def walk(x):
        if isinstance(x, dict):
            [walk(v) for v in x.values()]
        elif isinstance(x, list):
            [walk(v) for v in x]
        elif isinstance(x, str) and x.lower().strip().endswith(".pdf") and "/" in x:
            x = unquote(x.strip())
            u = x if x.startswith("http") else "https://webcdn.grid-india.in/" + (x.lstrip("/") if x.lstrip("/").startswith("files") else "files/grdw/" + x.lstrip("/"))
            jobs[x.split("/")[-1]] = quote(u, safe=":/")
    walk(r.json())
    say(part, f"{len(jobs)} files in the list")
    return many(part, list(jobs.items()), keep)


def south():
    days = [date(2023, 10, 1) + timedelta(k) for k in range((date(2026, 12, 31) - date(2023, 10, 1)).days + 1)]
    return many("south", [(f"{d}.pdf", f"https://www.srldc.in/var/ftp/reports/Forecast_Error/{d.year}/{MON[d.month - 1]}{d.year % 100:02d}/{d}.pdf") for d in days], "text")


def west():
    """Folders 'Day Ahead Intra Day' and 'Week Ahead' of the report site of the western centre."""
    s, base = session(), "https://reports.wrldc.in/"
    todo, seen, jobs = ["LoadForecastErrors/Day Ahead Intra Day", "LoadForecastErrors/Week Ahead"], set(), {}
    while todo:
        p = todo.pop(0); seen.add(p)
        t = get(s, base + "Default.aspx?path=" + quote(p, safe="")).text
        for h, label in re.findall(r'<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', t, re.S):
            h, label = html.unescape(h), html.unescape(re.sub(r"<[^>]+>", "", label)).strip()
            if "Download.ashx" in h and label.lower().endswith(".pdf"):
                jobs[label] = urljoin(base, h)
            elif "path=" in h:
                q = unquote(h.split("path=")[1].split("&")[0].replace("+", " ")).replace("\\", "/")
                if q.startswith(p + "/") and q not in seen and q not in todo:
                    todo.append(q)
        say("west", f"reading the folders, {len(jobs)} files so far") if len(seen) % 8 == 0 else None
        time.sleep(.3)
    return many("west", sorted(jobs.items()), "text")


NORTH = {2024: [19774, 19775, 19776, 19777, 19778, 20199, 19780, 19781, 19782], 2025: [19783, 19784, 19785, 20321, 23462, 25957, 25958, 25959, 27585, 28015, 29057, 29521],
         2026: [29840, 29841, 29842, 29843, 29844, 29845, 29846, 29847, 29864, 29848, 29849, 29850]}


def north():
    s, page, jobs = session(), "https://nrldc.in/forecast/day-ahead-forecast", {}
    get(s, page)
    s.headers.update({"X-Requested-With": "XMLHttpRequest", "Referer": page})
    col = ["title", "file_name", "created_at", "action", "file_date_sort", "title_sort"]
    for i in [i for v in NORTH.values() for i in v]:
        q = {"draw": 1, "start": 0, "length": 50, "search": "", "order[0][column]": 2, "order[0][dir]": "Desc", "order[0][name]": "file_date_sort"}
        for k, c in enumerate(col):
            q |= {f"columns[{k}][data]": c, f"columns[{k}][name]": ["title_sort", "file_name", "file_date_sort", "action", "", ""][k], f"columns[{k}][searchable]": "true",
                  f"columns[{k}][orderable]": "false" if c == "action" else "true", f"columns[{k}][search][value]": "", f"columns[{k}][search][regex]": "false"}
        t = html.unescape(get(s, f"https://nrldc.in/get-others-list-datatable/{i}", params=q).text.replace("\\/", "/").replace('\\"', '"'))
        for u in re.findall(r'https://nrldc\.in/download-file\?any=[^"\'<> ]+', t):
            jobs[unquote(u).split("/")[-1].split("-w-")[-1]] = u
        time.sleep(.3)
    say("north", f"{len(jobs)} files in the list")
    return many("north", sorted(jobs.items()), "file")


# ---------------------------------------------------------------- weather
MODELS = ["icon_global", "gem_global", "jma_gsm", "ecmwf_aifs025_single"]


def weather():
    """Daily means of temperature forecasts made 1 to 7 days before, 23 places; the free service allows 5,000 units an hour and 10,000 a day."""
    s, part = session(), SEND / "weather"
    part.mkdir(parents=True, exist_ok=True)
    names = [f"temperature_2m_previous_day{k}" for k in range(1, 8)]
    starts = [date(y, m, 1) for y in (2024, 2025, 2026) for m in (1, 4, 7, 10)]
    todo = [(m, a) for m in MODELS for a in starts if not (part / f"{m}_{a}.csv.gz").exists()]
    for n, (m, a) in enumerate(todo):
        b = min(date(a.year + (a.month == 10), (a.month + 2) % 12 + 1, 1) - timedelta(1), date(2026, 12, 31))
        rows = ["id,date," + ",".join(f"lead{k},n{k}" for k in range(1, 8))]
        for group in (PLACES[:12], PLACES[12:]):
            q = dict(latitude=",".join(str(p[1]) for p in group), longitude=",".join(str(p[2]) for p in group), hourly=",".join(names), models=m, timezone="Asia/Kolkata", start_date=str(a), end_date=str(b))
            while True:
                try:
                    r = s.get("https://previous-runs-api.open-meteo.com/v1/forecast", params=q, timeout=240)
                except requests.exceptions.RequestException as e:
                    say("weather", f"no answer ({type(e).__name__}), trying again"); time.sleep(30); continue
                if r.ok:
                    break
                if "aily" in r.text:
                    say("weather", f"daily limit reached after {n} of {len(todo)} files. Start the script again tomorrow for the rest"); return 1
                if r.status_code != 429:
                    raise RuntimeError(r.text[:200])
                say("weather", "waiting for the hourly limit, up to one hour" if "ourly" in r.text else "short pause asked by the service")
                time.sleep(300 if "ourly" in r.text else 65)
            j = r.json()
            for p, x in zip(group, j if isinstance(j, list) else [j]):
                h = x["hourly"]; d = {}
                for i, t in enumerate(h["time"]):
                    for k, c in enumerate(names):
                        if h[c][i] is not None:
                            d.setdefault(t[:10], [[] for _ in names])[k].append(h[c][i])
                rows += [f"{p[0]},{t}," + ",".join(f"{sum(v) / len(v):.3f},{len(v)}" if v else ",0" for v in c) for t, c in d.items()]
            time.sleep(12)
        with gzip.open(part / "tmp.part", "wt") as g:
            g.write("\n".join(rows))
        (part / "tmp.part").replace(part / f"{m}_{a}.csv.gz")
        say("weather", f"{n + 1} of {len(todo)} files")
    return 0


PLACES = [("MH1", 18.52, 73.86), ("GJ1", 23.02, 72.57), ("UP1", 26.85, 80.95), ("TN1", 13.08, 80.27), ("RJ1", 26.91, 75.79), ("KA1", 12.97, 77.59), ("MP1", 23.26, 77.41), ("TS1", 17.39, 78.49), ("AP1", 16.51, 80.65), ("PB1", 30.9, 75.85), ("HR1", 28.46, 77.03), ("WB1", 22.57, 88.36), ("BR1", 25.59, 85.14), ("OD1", 20.3, 85.82), ("CG1", 21.25, 81.63), ("DL1", 28.61, 77.21), ("KL1", 9.93, 76.27), ("DV1", 23.8, 86.43), ("JK1", 32.73, 74.86), ("UK1", 30.32, 78.03), ("JH1", 23.34, 85.31), ("AS1", 26.14, 91.74), ("HP1", 31.1, 77.17)]   # one place per large state


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "problems.txt").unlink(missing_ok=True)
    parts = {"country week": lambda: grid_india("DEMAND_FORECAST", "country week", "file"), "country week error": lambda: grid_india("DEMAND_FORECAST_ERROR_WEEKLY", "country week error", "text"),
             "south": south, "west": west, "north": north, "weather": weather}
    result = {}

    def run(k):
        try:
            result[k] = parts[k]()
        except Exception as e:
            result[k] = f"{type(e).__name__}: {e}"
            say(k, f"stopped: {result[k]}"[:150])
    T = [threading.Thread(target=run, args=(k,), daemon=True) for k in parts]
    [t.start() for t in T]
    while any(t.is_alive() for t in T):
        time.sleep(1)
    (SEND / "result.json").write_text(json.dumps({k: str(v) for k, v in result.items()}, indent=1))
    if (OUT / "problems.txt").exists():
        (SEND / "problems.txt").write_bytes((OUT / "problems.txt").read_bytes())
    [f.unlink() for f in OUT.glob("send_*.zip")]
    n, size, z = 0, 1e12, None
    for f in sorted(x for x in SEND.rglob("*") if x.is_file() and x.suffix != ".part"):
        if size + f.stat().st_size > 20e6:
            z and z.close()
            n, size = n + 1, 0
            z = zipfile.ZipFile(OUT / f"send_{n}.zip", "w", zipfile.ZIP_DEFLATED)
        z.write(f, f.relative_to(SEND)); size += f.stat().st_size
    z.close()
    print("\nResult:", *(f"  {k:<18} {'complete' if v == 0 else v if isinstance(v, str) else 'not complete, start the script again'}" for k, v in result.items()), sep="\n")
    print(f"\nFinished. Please attach the {n} file(s) send_1.zip ... from this folder to the chat:\n{OUT}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Start the script again to go on.")
