import getpass
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin

import requests

BASE = input("Paste your Codespaces Clipsmith URL: ").strip().rstrip("/") + "/"
TOKEN = getpass.getpass("Local downloader token: ").strip()
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

print("\nClipsmith local downloader running. Keep this window open.\n")

while True:
    try:
        response = SESSION.get(urljoin(BASE, "api/local/next"), timeout=30)
        response.raise_for_status()
        job = response.json().get("job")

        if not job:
            time.sleep(3)
            continue

        job_id = job["id"]
        print(f"\nDownloading job {job_id}...")

        with tempfile.TemporaryDirectory(prefix="clipsmith_") as temp:
            folder = Path(temp)
            output = folder / "video.%(ext)s"

            command = [
                "yt-dlp",
                "--cookies-from-browser", "chrome",
                "--no-playlist",
                "--format", "bv*+ba/b",
                "--merge-output-format", "mp4",
                "--output", str(output),
                job["url"],
            ]

            result = subprocess.run(command)
            videos = [
                p for p in folder.glob("video.*")
                if p.is_file() and p.suffix.lower() in
                (".mp4", ".mov", ".mkv", ".webm")
            ]

            if result.returncode != 0 or not videos:
                raise RuntimeError(
                    "Download failed. Check that Chrome is installed, "
                    "signed into YouTube, and FFmpeg is available."
                )

            video = videos[0]
            print(f"Uploading {video.name} to Clipsmith...")

            with video.open("rb") as stream:
                response = SESSION.post(
                    urljoin(BASE, f"api/local/complete/{job_id}"),
                    files={"file": (video.name, stream, "application/octet-stream")},
                    timeout=(30, 7200),
                )
            response.raise_for_status()

        print(f"Job {job_id} transferred successfully.")

    except KeyboardInterrupt:
        print("\nDownloader stopped.")
        break
    except Exception as exc:
        print(f"ERROR: {exc}")
        time.sleep(5)
