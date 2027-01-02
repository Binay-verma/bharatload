"""Loads public data for the demand study. Run it on a computer in India:   python download_official.py

1. Official forecasts and forecast errors: Grid-India (week ahead, whole country), southern, western, northern and eastern load despatch centres
2. Forecast errors of single states: annexures of the southern and minutes of the western regional power committee
3. Archived temperature forecasts of four more weather models for 23 places (Open-Meteo, free service for non-commercial use)

python download_official.py east states      loads only the parts that are named (west, south, north, east, states, weather), also while another run is going on in a second window
python download_official.py 2027             once a month from January to July 2027: the new files since 25 December 2026 for the comparison of docs/ops_v1/OFFICIAL_2027.md

It can be stopped at any time (Ctrl+C) and started again: finished files are not loaded twice. Only public pages are read, at most
two files at a time from each site, with a pause after each. At the end it writes send_1.zip, send_2.zip, ... into demand_downloads.
"""
import gzip
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urljoin

try:
    import requests, pypdf, pypdfium2, truststore
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "requests", "pypdf", "pypdfium2", "truststore"])
    import requests, pypdf, pypdfium2, truststore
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


class Answer:
    def __init__(self, status, content, span=""):
        self.status_code, self.content, self.ok, self.span = status, content, 200 <= status < 400, span

    @property
    def text(self):
        return self.content.decode("utf8", "replace")


def new_file():
    i, f = tempfile.mkstemp()
    os.close(i)
    return f


WINDOWS = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/curl.exe"
CURL = str(WINDOWS) if WINDOWS.exists() else shutil.which("curl") or "curl"


class Refused(Exception):
    pass


class Site:
    """Loads pages with Python's own connection or, where that fails, with the curl program of the computer (on Windows it uses the connection and the certificate check of Windows)."""
    agent = "Mozilla/5.0 (student research on demand forecasting, RV University)"

    def __init__(self):
        self.s, self.headers, self.way = requests.Session(), {"User-Agent": self.agent}, None
        self.jar = new_file()

    def python(self, url, body=None, more={}, form=None):
        r = self.s.request("POST" if body or form else "GET", url, timeout=180, headers=self.headers | more, json=body, data=form)
        return Answer(r.status_code, r.content, r.headers.get("Content-Range", ""))

    def curl(self, url, body=None, more={}, form=None):
        f, g, h = new_file(), None, new_file()
        cmd = [CURL, "-sS", "-L", "--globoff", "--max-time", "180", "-o", f, "-D", h, "-w", "%{http_code}", "-b", self.jar, "-c", self.jar]
        cmd += ["--ssl-revoke-best-effort"] if os.name == "nt" else []
        if body:
            g = new_file(); Path(g).write_text(json.dumps(body))
            cmd += ["--data-binary", "@" + g, "-H", "Content-Type: application/json"]
        for k, v in (form or {}).items():
            cmd += ["--data-urlencode", f"{k}={v}"]
        for k, v in (self.headers | more).items():
            cmd += ["-H", f"{k}: {v}"]
        try:
            r = subprocess.run(cmd + [url], capture_output=True, text=True)
            if r.returncode:
                raise OSError(r.stderr.strip() or f"curl error {r.returncode}")
            span = re.findall(r"(?im)^content-range:\s*(.+?)\s*$", Path(h).read_text("latin1"))
            return Answer(int(r.stdout[-3:]), Path(f).read_bytes(), span[-1] if span else "")
        finally:
            [Path(x).unlink(missing_ok=True) for x in (f, g, h) if x]

    def get(self, url, tries=3, body=None, more={}, form=None):
        """The answer, None if the page does not exist; an exception if no way works."""
        err = {}
        for n in range(tries):
            missing = 0
            for way in [self.way] if self.way else ["python", "curl"]:
                try:
                    r = getattr(self, way)(url, body, more, form)
                    if r.ok:
                        self.way = way
                        return r
                    if r.status_code in (401, 403):
                        raise Refused(f"the site refuses the request (answer {r.status_code})")
                    missing += r.status_code == 404
                    err[way] = f"answer {r.status_code}"
                except Refused:
                    raise
                except Exception as e:
                    err[way] = str(e)[-260:]
            if missing:
                return None
            time.sleep(4 * (n + 1))
        raise RuntimeError("; ".join(f"{k}: {v}" for k, v in err.items()))


def clean(name):
    return re.sub(r"[^\w .'-]", "_", name).strip()


def text_of(data):
    return "\n<<page>>\n".join(p.extract_text() or "" for p in pypdf.PdfReader(io.BytesIO(data)).pages)


def many(part, jobs, keep, s=None):
    """jobs: (name, address or list of addresses to try). keep 'text': the text of a PDF is sent, the PDF stays here; 'file': the file itself is sent."""
    s, raw, out = s or Site(), RAW / part, SEND / part
    raw.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    count, last = dict(done=0, missing=0, failed=0), [""]
    samples = {n for n, _ in jobs[:: max(1, len(jobs) // 6)]}

    def one(job):
        name, url = job
        f = raw / clean(name)
        if count["failed"] + count["missing"] >= 12 and not count["done"]:            # the site does not work: no use in asking a thousand times
            return
        try:
            if not f.exists():
                for u in [url] if isinstance(url, str) else url:
                    r = s.get(u)
                    time.sleep(.3)
                    if r is not None:
                        break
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
            count["failed"] += 1; last[0] = str(e)
            with lock, open(OUT / "problems.txt", "a", encoding="utf8") as g:
                g.write(f"{part}\t{name}\t{type(e).__name__} {e}\n")
        n = sum(count.values())
        if n % 25 == 0 or n == len(jobs):
            say(part, f"{n} of {len(jobs)} files" + (f", {count['missing']} not there" if count["missing"] else "") + (f", {count['failed']} failed" if count["failed"] else ""))

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, jobs))
    if not count["done"]:
        raise RuntimeError(last[0] or "none of the files was found")
    return count["failed"]


# ---------------------------------------------------------------- official sources
# month of the folder: first day of the week and number in the file name
NEW_WEEKS = """2027/01 040127 265; 2026/12 281226 312 211226 568 141226 426 071226 491; 2026/11 301126 631 231126 507 161126 554 091126 430
2026/10 021126 140 261026 413 191026 404 121026 784 051026 184; 2026/09 280926 718 210926 974 140926 361 070926 267
2026/08 310826 963 240826 254 170826 611 100826 819 030826 678; 2026/07 270726 911 200726 135 130726 731 060726 395
2026/06 290626 221 220626 189 150626 141 080626 117; 2026/05 010626 936 250526 480 180526 703 110526 395
2026/04 040526 776 270426 536 200426 807 130426 451 060426 297; 2026/03 300326 389 230326 382 160326 989 090326 663
2026/02 020326 514 230226 156 160226 212 090226 729; 2026/01 020226 203 260126 805 190126 170 120126 599
2025/12 050126 632 291225 354 221225 213 151225 680 081225 210; 2025/11 011225 746 241125 959 171125 339 101125 671
2025/10 031125 271 271025 155 201025 124 131025 214 061025 877; 2025/09 290925 620 220925 733 150925 171 080925 192 060925 345
2025/08 300825 313 230825 688 160825 135 090825 566 020825 806; 2025/07 260725 316 190725 841 120725 315 050725 830
2025/06 280625 520 210625 654 140625 409 070625 459; 2025/05 310525 322 240525 183 170525 748 100525 443 030525 815 260425 285 190425 841"""
NEW_ERRORS = """2026/12 301126 181 231126 206; 2026/11 161126 362 091126 644 021126 109 261026 952; 2026/10 191026 349 121026 717 051026 134 280926 582 210926 929
2026/09 140926 225 070926 592 310826 515 240826 207; 2026/08 170826 515 100826 672 030826 762 270726 875; 2026/07 200726 542 130726 452 060726 891 290626 740 220626 283
2026/06 150626 902 080626 511 010626 917 250526 929; 2026/05 180526 172 110526 257 040526 531 270426 545 200426 529
2026/04 130426 360 060426 728 300326 719 230326 924; 2026/03 160326 337 090326 364 020326 353 230226 170; 2026/02 160226 450 090226 107 020226 581 260126 836
2026/01 190126 224 120126 515 050126 207 291225 967; 2025/12 221225 371 151225 447 081225 904 011225 767 241125 733; 2025/11 171125 873 101125 692 031125 680 271025 487 201025 735 131025 445 061025 949 290925 159
2025/09 220925 529 150925 461 080925 632 060925 617 300825 779 230825 499
2025/08 160825 978 090825 830 020825 816 260725 925 190725 893 120725 400 050725 117 280625 830 210625 776 140625 423 070625 219 310525 167 240525 607 170525 211 100525 304 030525 809 260425 384 190425 678 120425 510 050425 782 290325 270 220325 326 150325 128 080325 697 010325 413 220225 463 150225 153 080225 992 010225 262 250125 568 180125 502 110125 818 040125 724 281224 869 211224 720"""
OLD = "uploads/download-manager-files/"
ODD = {"190322": "Week-ahead-all India demand forecast -19-Mar-2022-to-25-Mar-2022", "160422": "week-ahead-all-india-demand-forecast-16-Apr-2022-to-22-Apr-2022", "230422": "Week-ahead-all-India-demand-forecast- 23-Apr-2022 to 29-Apr-2022",
       "300422": "Week-ahead-all-India-demand-forecast 30-Apr-2022 to 06-May-2022", "070522": "Week ahead all India demand forecast 07-May-2022 to 13- May-2022", "140522": "Week ahead demand forecast 14th May 2022-20th May 2022",
       "040323": "Week ahead all India demand forecast 04-Mar-2023 to 10-Mar-2023_", "140924": "Week ahead all India demand forecast 14-Sep-2024 to 20-Sep-2024.", "150225": "Week ahead all India demand forecast 15-Feb-2025 to  21-Feb-2025",
       "060424": "Week ahead all India demand forecast 06-Apr-2024 to 12-Apr-2024 (1)", "231223": None, "270124": None,
       **{f"{a}0125": f"Week ahead all India demand forecast {a}-Jan-2024 to {b}-Jan-2025" for a, b in (("04", "10"), ("11", "17"), ("18", "24"), ("25", "31"))}}


def week_lists():
    """Addresses below files/grdw/: week-ahead forecasts and weekly errors. Blanks before .pdf are left out here; half of the old files have one."""
    day = lambda x: date(2000 + int(x[4:]), int(x[2:4]), int(x[:2]))
    long, short = (lambda d: f"{d.day:02d}-{MON[d.month - 1]}-{d.year}"), (lambda d: d.strftime("%d-%m-%y"))

    def new(text):
        for block in text.replace("\n", ";").split(";"):
            m, *x = block.split()
            for a, n in zip(x[::2], x[1::2]):
                yield m, day(a), n
    weeks, errors, W = [], [], timedelta(6)
    for m, a, n in new(NEW_WEEKS):
        name = "All_Regions_Demand_Forecast " if date(2025, 8, 2) <= a <= date(2025, 8, 23) else "Week ahead all India demand forecast " + (" " if date(2025, 8, 30) <= a <= date(2025, 10, 6) else "")
        weeks.append(f"{m}/{name}{long(a)} to {long(a + W)}_{n}.pdf")
    weeks.append("2026/05/Week ahead all India demand forecast 25-May-2026 to 31-May-2026_R1_161.pdf")
    a = date(2022, 3, 19)
    while a <= date(2025, 4, 19):
        name = ODD.get(a.strftime("%d%m%y"), f"Week ahead all India demand forecast {long(a)} to {long(a + W)}")
        weeks += [OLD + name + ".pdf"] if name else []
        a += timedelta(7)
    for m, a, n in new(NEW_ERRORS):
        x = {date(2026, 1, 19): "19 -01-26", date(2026, 1, 12): "12 -01-26", date(2026, 1, 5): "05-11-26"}.get(a, short(a))
        errors.append(f"{m}/{x} to {short(a + W)}_{n}.pdf")
    a = date(2023, 9, 30)
    while a <= date(2024, 12, 14):
        errors.append(f"uploads/forecast-error/weekly-reports/{'2023-2024' if a < date(2024, 4, 6) else '2024-2025'}/{short(a)} to {short(a + W)}.pdf")
        a += timedelta(7)
    return weeks, errors


def grid_india(part, names, keep):
    """Some of the old files have a blank before .pdf; both spellings are tried."""
    base = "https://webcdn.grid-india.in/files/grdw/"
    (SEND / part).mkdir(parents=True, exist_ok=True)
    (SEND / part / "list.txt").write_text("\n".join(names), encoding="utf8")
    return many(part, [(n.split("/")[-1], [base + quote(n, safe="/()"), base + quote(n[:-4] + " .pdf", safe="/()")][: 1 if n.startswith("20") else 2]) for n in names], keep)


def south():
    days = [date(2023, 10, 1) + timedelta(k) for k in range((date(2026, 12, 31) - date(2023, 10, 1)).days + 1)]
    return many("south", [(f"{d}.pdf", f"https://www.srldc.in/var/ftp/reports/Forecast_Error/{d.year}/{MON[d.month - 1]}{d.year % 100:02d}/{d}.pdf") for d in days], "text")


def west():
    """Folders 'Day Ahead Intra Day' and 'Week Ahead' of the report site of the western centre."""
    s, base = Site(), "https://reports.wrldc.in/"
    todo, seen, jobs = ["LoadForecastErrors/Day Ahead Intra Day", "LoadForecastErrors/Week Ahead"], set(), {}
    while todo:
        p = todo.pop(0); seen.add(p)
        t = s.get(base + "Default.aspx?path=" + quote(p, safe="")).text
        for _, h, label in re.findall(r"""<a[^>]*href=(["'])(.*?)\1[^>]*>(.*?)</a>""", t, re.S):
            h, label = html.unescape(h), html.unescape(re.sub(r"<[^>]+>", "", label)).strip()
            if "Download.ashx" in h and label.lower().endswith(".pdf"):
                jobs[label] = urljoin(base, h)
            elif "path=" in h:
                q = unquote(h.split("path=")[1].split("&")[0].replace("+", " ")).replace("\\", "/")
                if q.startswith(p + "/") and q not in seen and q not in todo:
                    todo.append(q)
        say("west", f"reading folder {len(seen)}, {len(jobs)} files so far") if len(seen) % 5 == 0 else None
        time.sleep(.3)
    return many("west", sorted(jobs.items()), "text", s)


NORTH = {2024: [19774, 19775, 19776, 19777, 19778, 20199, 19780, 19781, 19782], 2025: [19783, 19784, 19785, 20321, 23462, 25957, 25958, 25959, 27585, 28015, 29057, 29521],
         2026: [29840, 29841, 29842, 29843, 29844, 29845, 29846, 29847, 29864, 29848, 29849, 29850]}


def north():
    s, page, jobs = Site(), "https://nrldc.in/forecast/day-ahead-forecast", {}
    s.get(page)
    s.headers.update({"X-Requested-With": "XMLHttpRequest", "Referer": page})
    col = ["title", "file_name", "created_at", "action", "file_date_sort", "title_sort"]
    for i in [i for v in NORTH.values() for i in v]:
        q = {"draw": 1, "start": 0, "length": 50, "search": "", "order[0][column]": 2, "order[0][dir]": "Desc", "order[0][name]": "file_date_sort"}
        for k, c in enumerate(col):
            q |= {f"columns[{k}][data]": c, f"columns[{k}][name]": ["title_sort", "file_name", "file_date_sort", "action", "", ""][k], f"columns[{k}][searchable]": "true",
                  f"columns[{k}][orderable]": "false" if c == "action" else "true", f"columns[{k}][search][value]": "", f"columns[{k}][search][regex]": "false"}
        t = html.unescape(s.get(f"https://nrldc.in/get-others-list-datatable/{i}?" + urlencode(q)).text.replace("\\/", "/").replace('\\"', '"'))
        for u in re.findall(r'https://nrldc\.in/download-file\?any=[^"\'<> ]+', t):
            jobs[unquote(u).split("/")[-1].split("-w-")[-1]] = u
        time.sleep(.3)
    say("north", f"{len(jobs)} files in the list")
    return many("north", sorted(jobs.items()), "file", s)


# ---------------------------------------------------------------- eastern centre and the errors of single states
def east():
    """Daily and weekly forecast errors of the eastern centre. The page asks its server for the list of files and gets a number for each."""
    s, base, jobs = Site(), "https://erldc.in/api//", []
    s.headers["Referer"] = "https://erldc.in/systemoperation/forecasting/dayaheadforecastingerror"
    for kind, short in (("DayAheadForecastingError", "day"), ("WeekAheadForecastingError", "week")):
        q = {"filterOptions": {"filterBy": "Date Range", "filterRange": ["2018-01-01T00:00:00.000Z", f"{date.today()}T23:59:59.000Z"], "filterFY": None, "filterQuarter": None, "defaultFiltering": None}, "targetTableClass": kind}
        for p in json.loads(s.get(base + "fetchAllStandardData", body=q).text)["data"]["products"]:
            day = date(1970, 1, 1) + timedelta(seconds=p["fileDate"] / 1000 + 19800)          # midnight in India
            jobs.append((f"{short} {day} {p['id'][:8]} {p['fileName']}", f"{base}downloadFile/{kind}/{p['id']}"))
    say("east", f"{len(jobs)} files in the list")
    return many("east", sorted(jobs), "text", s)


FORECAST = re.compile(r"(?i)forecast\w*\s*error|error\w*\s*(in|of)\s*(\w+\s*){0,3}forecast|\bMAPE\b|\bRMSE\b")


def pages(data, name, out):
    """Keeps only the pages of a long PDF that speak of forecast errors."""
    d, text = pypdfium2.PdfDocument(data), {}
    for i in range(len(d)):
        x = d[i].get_textpage().get_text_bounded()
        if FORECAST.search(x):
            text[i] = x
    if text:
        few = pypdfium2.PdfDocument.new()
        few.import_pages(d, list(text))
        few.save(str(out / f"{name} pages.pdf"))
    (out / f"{name}.txt").write_text(f"{len(d)} pages, {len(text)} with forecast errors\n" + "\n".join(f"<<page {i + 1}>>\n{x}" for i, x in text.items()), encoding="utf8")
    return len(text)


class Far(io.RawIOBase):
    """A file on a server, read in pieces, so that single files can be taken out of a large archive."""
    def __init__(self, s, url):
        self.s, self.url, self.at = s, url, 0
        r = s.get(url, more={"Range": "bytes=0-15"})
        if r is None or not r.span:
            raise RuntimeError("the site does not give parts of this file")
        self.size = int(r.span.split("/")[-1])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.at

    def seek(self, n, how=0):
        self.at = n + (0, self.at, self.size)[how]
        return self.at

    def readinto(self, room):
        n = min(len(room), self.size - self.at)
        if n <= 0:
            return 0
        b = self.s.get(self.url, more={"Range": f"bytes={self.at}-{self.at + n - 1}"}).content
        if len(b) != n:
            raise RuntimeError("a part of the file has the wrong length")
        room[:n] = b; self.at += n
        time.sleep(.2)
        return n


def rar_blocks(f, size):
    """Blocks of a RAR archive: kind (main, file, end, other), name, first byte, number of bytes, True for a solid archive."""
    f.seek(0); head = f.read(8)
    five = head[6] == 1
    o = 8 if five else 7
    yield "start", "", 0, o, False
    while o < size - 6:
        f.seek(o); b = f.read(min(1500, size - o)); q = 4

        def number():
            nonlocal q
            x = k = 0
            while True:
                c = b[q]; q += 1
                x |= (c & 127) << k; k += 7
                if c < 128:
                    return x
        if five:
            n = number(); first = q; kind, flags = number(), number()
            if flags & 1:
                number()
            data = number() if flags & 2 else 0
            total, name, solid = first + n + data, "", False
            if kind == 1:
                solid = bool(number() & 4)
            if kind == 2:
                ff = number(); number(); number()
                q += 4 * bool(ff & 2) + 4 * bool(ff & 4)
                number(); number(); n = number()
                name = b[q:q + n].decode("utf8", "replace")
            kind = {1: "main", 2: "file", 5: "end"}.get(kind, "other")
        else:
            i = lambda a, k: int.from_bytes(b[a:a + k], "little")
            kind, flags, n = b[2], i(3, 2), i(5, 2)
            total, name, solid = n + (i(7, 4) if flags & 0x8000 or kind == 0x74 else 0), "", kind == 0x73 and bool(flags & 8)
            if kind == 0x74:
                q = 32 + 8 * bool(flags & 0x100)
                name = b[q:q + i(26, 2)].split(b"\0")[0].decode("utf8", "replace")
            kind = {0x73: "main", 0x74: "file", 0x7B: "end"}.get(kind, "other")
        yield kind, name, o, total, solid
        o += total
        if kind == "end" or total < 7:
            return


def rar_cut(f, size, want):
    """A small RAR archive that holds only the wanted files (bytes), or None if there are none. Works for archives that are not solid."""
    out, names, keep = b"", [], False
    for kind, name, a, n, solid in rar_blocks(f, size):
        if solid:
            raise RuntimeError("solid archive")
        if kind == "file":
            keep = bool(want.search(name)); names += [name] * keep
        if kind in ("start", "main", "end") or kind == "file" and keep:
            f.seek(a); out += f.read(n)
    return (out, names) if names else None


COMMITTEE = "https://srpc.gov.in/"
SOUTH_ERRORS = """wp-content/uploads/2026/10/moma243occma.zip wp-content/uploads/2026/09/moma242occma.zip wp-content/uploads/2026/07/moma240occma.zip website/2026/meetings/occ/moma237occma.rar website/2023/meetings/occ/moma213occma.zip website/2023/meetings/occ/moma211occma.rar"""
WEST_MINUTES = """010120271736537174610_OCCM_18_12_26_Minutes.pdf
171220261758521563609th%20OCCM%20Minutes%20with%20annexure.pdf
271120261847248010608_Minutes_Annexure.pdf
141020261717055317607_OCC_Minutes_Final.pdf
280820261806069483606th%20OCCM%20Minutes-17.08.26.pdf
280720261757104868605%20OCCM%20Minutes%20Final.pdf
090720261336055637604-OCC-Minutes%20final.pdf
090720261337506831603_Minutes_Final.pdf
150520261751301495602_OCC_Minutes.pdf
210420261342132889601_MOM.pdf
210420261154432986600_OCCM_Sipat.pdf
220420261110371582599_Minutes.pdf
2104202612424395172.598_Minutes.pdf
210420261121251819181220251542579611597_Minutes.pdf
210420261101545388061120251223050710596_OCC_Minutes.pdf"""
WANT = re.compile(r"(?i)forecast|demand.*error|load.*error|errors occ")


def states():
    """Forecast errors of single states: annexures of the southern committee and pages of the minutes of the western committee."""
    out, raw, failed = SEND / "states", RAW / "states", 0
    out.mkdir(parents=True, exist_ok=True); raw.mkdir(parents=True, exist_ok=True)
    s = Site()
    for u in SOUTH_ERRORS.split():
        name = u.split("/")[-1]
        done = out / f"south {name}.done"
        if done.exists():
            continue
        try:
            f = io.BufferedReader(Far(s, COMMITTEE + u), 1 << 18)
            size, got = f.raw.size, []
            if u.endswith(".zip"):
                z = zipfile.ZipFile(f)
                for i in z.infolist():
                    if WANT.search(i.filename) and not i.is_dir():
                        (out / clean(f"south {name[:-4]} {i.filename.split('/')[-1]}")).write_bytes(z.read(i)); got.append(i.filename)
            else:
                c = rar_cut(f, size, WANT)
                if c:
                    (out / f"south {name[:-4]} part.rar").write_bytes(c[0]); got = c[1]
            done.write_text("\n".join(got), encoding="utf8")
            say("states", f"south {name}: {len(got)} files with forecast errors")
        except Exception as e:
            failed += 1; say("states", f"south {name}: {type(e).__name__} {e}"[:300])
    s = Site()
    for u in WEST_MINUTES.splitlines():
        name = clean("west " + unquote(u.strip()).split("/")[-1][:-4])
        if (out / f"{name}.txt").exists():
            continue
        try:
            f = raw / f"{name}.pdf"
            if not f.exists():
                r = s.get("https://www.wrpc.gov.in/allfile/" + quote(unquote(u.strip()), safe="()&"))
                if r is None or r.content[:4] != b"%PDF":
                    raise RuntimeError("no PDF")
                f.write_bytes(r.content)
            say("states", f"{name}: {pages(f.read_bytes(), name, out)} pages with forecast errors")
        except Exception as e:
            failed += 1; say("states", f"{name}: {type(e).__name__} {e}"[:300])
    return failed

# ---------------------------------------------------------------- weather
MODELS = ["icon_global", "gem_global", "jma_gsm", "ecmwf_aifs025_single"]


# ---------------------------------------------------------------- new files of 2027
SINCE = date(2026, 12, 25)


def new_east():
    s, base = Site(), "https://erldc.in/api//"
    s.headers["Referer"] = "https://erldc.in/systemoperation/forecasting/dayaheadforecastingerror"
    q = {"filterOptions": {"filterBy": "Date Range", "filterRange": [f"{SINCE - timedelta(1)}T18:30:00.000Z", f"{date.today()}T18:29:59.000Z"], "filterFY": None, "filterQuarter": None, "defaultFiltering": None}, "targetTableClass": "DayAheadForecastingError"}
    for p in json.loads(s.get(base + "fetchAllStandardData", body=q).text)["data"]["products"]:
        day = date(1970, 1, 1) + timedelta(seconds=p["fileDate"] / 1000 + 19800)
        if day >= SINCE:
            yield "east", f"day {day} {p['id'][:8]} {p['fileName']}", lambda i=p["id"]: s.get(f"{base}downloadFile/DayAheadForecastingError/{i}")


def new_north():
    """The page asks its server for the folders of a year and the files of a month."""
    s, page = Site(), "https://nrldc.in/forecast/day-ahead-forecast"
    token = re.search(r'name="_token"[^>]*value="([^"]+)"', s.get(page).text)[1]
    s.headers.update({"X-Requested-With": "XMLHttpRequest", "X-CSRF-TOKEN": token, "Referer": page, "Accept": "application/json"})
    folders = lambda i: re.findall(r'data-folderid="(\d+)" data-foldername="([^"]+)"', s.get(f"https://nrldc.in/get-files-list/{i}", form={"currentRoute": "day ahead forecast", "_token": token}).text.replace("\\", ""))
    months, d = set(), SINCE
    while d <= date.today():
        months.add(MON[d.month - 1]); d += timedelta(1)
    for year, label in folders(148):
        if max(map(int, re.findall(r"\d{4}", label))) < SINCE.year:
            continue
        for i, month in folders(year):
            if month[:3] not in months:
                continue
            q = {"draw": 1, "start": 0, "length": 100, "search": "", "order[0][column]": 2, "order[0][dir]": "Desc", "order[0][name]": "file_date_sort"}
            for k, c in enumerate(["title", "file_name", "created_at", "action", "file_date_sort", "title_sort"]):
                q |= {f"columns[{k}][data]": c, f"columns[{k}][name]": ["title_sort", "file_name", "file_date_sort", "action", "", ""][k], f"columns[{k}][searchable]": "true",
                      f"columns[{k}][orderable]": "false" if c == "action" else "true", f"columns[{k}][search][value]": "", f"columns[{k}][search][regex]": "false"}
            t = html.unescape(s.get(f"https://nrldc.in/get-others-list-datatable/{i}?" + urlencode(q)).text.replace("\\/", "/").replace('\\"', '"'))
            for u in re.findall(r'https://nrldc\.in/download-file\?any=[^"\'<> ]+', t):
                name = unquote(u).split("/")[-1].split("-w-")[-1]
                x = re.search(r"(\d\d)[-_](\d\d)[-_](\d{4})", name)
                if x and date(int(x[3]), int(x[2]), int(x[1])) >= SINCE:
                    yield "north", name, lambda u=u: s.get(u)


def new_south():
    """The files of the south appear weeks later, so every missing day is asked for again."""
    s = Site()
    for k in range((date.today() - SINCE).days):
        d = SINCE + timedelta(k)
        yield "south", f"{d}.pdf", lambda d=d: s.get(f"https://www.srldc.in/var/ftp/reports/Forecast_Error/{d.year}/{MON[d.month - 1]}{d.year % 100:02d}/{d}.pdf")


def new_country():
    """Week-ahead charts and weekly errors of Grid-India. The daily notes are only listed, because the registered test reads them from another source."""
    s, notes = Site(), []
    for year in ("2026-27", "2027-28"):
        for kind, folder in (("DEMAND_FORECAST", "country week"), ("DEMAND_FORECAST_ERROR_WEEKLY", "country week error"), ("DEMAND_FORECAST_ERROR_DAILY", "")):
            j = json.loads(s.get("https://webapi.grid-india.in/api/v1/file", body={"_source": "GRDW", "_type": kind, "_fileDate": year, "_month": "ALL"}).text)
            for x in j.get("retData") or []:
                if not folder:
                    notes.append((str(x["Field2"]), x["Title_"]))
                elif str(x["Field2"])[:10] >= str(SINCE - timedelta(10)):
                    yield folder, unquote(x["FilePath"]).split("/")[-1], lambda f=x["FilePath"]: s.get("https://webcdn.grid-india.in/" + f.replace(" ", "%20"))
    yield "newest daily notes", "newest_daily_notes.txt", lambda: Answer(200, "\n".join("\t".join(n) for n in sorted(set(notes))[-5:]).encode(), "")


def collect_new(out, known=(), raw=None):
    """Loads the files that are not known yet; a PDF is kept as its text, except for the charts. Returns the answer of every source."""
    state = []
    for source, files in (("east", new_east), ("north", new_north), ("south", new_south), ("country", new_country)):
        n = there = miss = 0
        try:
            for folder, name, load in files():
                name = clean(name)
                f = Path(raw) / folder / name if raw else None
                if name in known:
                    continue
                if f and f.exists():
                    data = f.read_bytes(); there += 1
                else:
                    r = load()
                    time.sleep(.4)
                    if r is None or not r.content:
                        miss += 1
                        if miss == 10 and source == "south":
                            break
                        continue
                    data = r.content; n += 1
                    if f and not name.startswith("newest"):
                        f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(data)
                (out / folder).mkdir(parents=True, exist_ok=True)
                if data[:4] == b"%PDF" and folder != "country week":
                    with gzip.open(out / folder / f"{name}.txt.gz", "wt", encoding="utf8") as g:
                        g.write(text_of(data))
                else:
                    (out / folder / name).write_bytes(data)
            state.append((source, f"{n} new files" + (f", {there} loaded before" if there else "")))
        except Exception as e:
            state.append((source, f"{type(e).__name__}: {str(e)[:160]}"))
        say(*state[-1])
    return state


def new_2027():
    (SEND / "2027").mkdir(parents=True, exist_ok=True)
    state = collect_new(SEND / "2027", raw=RAW / "2027")
    (SEND / "2027" / "answers.json").write_text(json.dumps(dict(state), indent=1))
    bad = [a for a, b in state if "new files" not in b]
    return f"no answer from: {', '.join(bad)}; start the script again" if bad else 0


def weather():
    """Daily means of temperature forecasts made 1 to 7 days before, 23 places; the free service allows 5,000 units an hour and 10,000 a day."""
    s, part = requests.Session(), SEND / "weather"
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
    weeks, errors = week_lists()
    parts = {"country week": lambda: grid_india("country week", weeks, "file"), "country week error": lambda: grid_india("country week error", errors, "text"),
             "south": south, "west": west, "north": north, "east": east, "states": states, "weather": weather, "2027": new_2027}
    parts = {k: v for k, v in parts.items() if k in (sys.argv[1:] or [p for p in parts if p != "2027"])}
    result = {}
    print("Files that are complete are not loaded again. Most parts report after 25 files; this can take a few minutes.", flush=True)

    def run(k):
        try:
            result[k] = parts[k]()
        except Exception as e:
            result[k] = f"{type(e).__name__}: {e}"
            say(k, f"stopped: {result[k]}"[:700])
    T = [threading.Thread(target=run, args=(k,), daemon=True) for k in parts]
    [t.start() for t in T]
    while any(t.is_alive() for t in T):
        time.sleep(1)
    (SEND / "result.json").write_text(json.dumps({k: str(v) for k, v in result.items()}, indent=1))
    if (OUT / "problems.txt").exists():
        (SEND / "problems.txt").write_bytes((OUT / "problems.txt").read_bytes())
    [f.unlink() for f in OUT.glob("send_*.zip")]
    n, size, z = 0, 1e12, None
    for f in sorted(x for x in SEND.rglob("*") if x.is_file() and x.suffix != ".part" and (x.parent == SEND or x.relative_to(SEND).parts[0] in parts)):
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
