import asyncio
import json
import os
import re
import subprocess
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import edge_tts
import requests
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from PIL import Image, ImageDraw, ImageFont

# ---------------- CONFIG ----------------
VIEWS_THRESHOLD = int(os.getenv("VIEWS_THRESHOLD", "5000"))
MAX_WATCH_DAYS = int(os.getenv("MAX_WATCH_DAYS", "5"))
MAX_PARTS = int(os.getenv("MAX_PARTS", "4"))
PRIVACY_STATUS = os.getenv("PRIVACY_STATUS", "private")  # Change to "public" after testing
GEMINI_MODEL = "gemini-3.8-flash"
VOICE = "en-US-ChristopherNeural"
STORIES_FILE = "stories.json"
USED_TOPICS_FILE = "used_topics.json"
WORK_DIR = "build"
os.makedirs(WORK_DIR, exist_ok=True)


# ---------------- HELPERS ----------------
def load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_youtube_client():
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
        scopes=[
            "https://www.googleapis.com/auth/youtube.upload",
            "https://www.googleapis.com/auth/youtube.readonly",
        ],
    )
    return build("youtube", "v3", credentials=creds)


# ---------------- STEP 0: CHECK VIEWS ----------------
def check_stories_for_sequel(youtube, stories):
    watching = [s for s in stories if s.get("status") == "watching" and s.get("video_id")]
    if not watching:
        return None

    ids = ",".join(s["video_id"] for s in watching[:50])
    resp = youtube.videos().list(part="statistics", id=ids).execute()
    stats_map = {item["id"]: int(item["statistics"].get("viewCount", 0)) for item in resp.get("items", [])}

    now = datetime.now(timezone.utc)
    candidate = None

    for s in watching:
        views = stats_map.get(s["video_id"], 0)
        s["last_views"] = views
        created = datetime.fromisoformat(s["created_at"])
        age_days = (now - created).days

        if views >= s.get("views_threshold", VIEWS_THRESHOLD):
            if candidate is None or views > candidate.get("last_views", 0):
                candidate = s
        elif age_days >= MAX_WATCH_DAYS and views < s.get("views_threshold", VIEWS_THRESHOLD):
            s["status"] = "stopped"

    return candidate


# ---------------- STEP 1: TREND SEARCH ----------------
def fetch_trending_topic(used_topics):
    url = "https://trends.google.com/trending/rss?geo=US"
    try:
        r = requests.get(url, timeout=15)
        root = ET.fromstring(r.content)
        for item in root.findall(".//item/title"):
            topic = item.text.strip()
            if topic.lower() not in {t.lower() for t in used_topics}:
                return topic
    except Exception as e:
        print(f"Trend fetch fallback triggered: {e}")

    # Fallback: Wikipedia most-read
    today = datetime.now(timezone.utc)
    wiki_url = f"https://en.wikipedia.org/api/rest_v1/feed/featured/{today.year}/{today.month:02d}/{today.day:02d}"
    r = requests.get(wiki_url, timeout=15, headers={"User-Agent": "AutoYTBot/1.0"})
    articles = r.json().get("mostread", {}).get("articles", [])
    for a in articles:
        title = a.get("titles", {}).get("normalized", "")
        if title and title.lower() not in {t.lower() for t in used_topics}:
            return title
    return "Unsolved Deep Sea Mysteries"


# ---------------- STEP 2: GEMINI PROMPTING ----------------
def generate_video_plan(mode, topic=None, story=None):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    if mode == "sequel":
        next_part = story["part"] + 1
        is_final = next_part >= story.get("max_parts", MAX_PARTS)
        prompt = f"""
You are writing Part {next_part} of a viral YouTube Short story series.
Story Bible (keep exact consistency): {story['story_bible']}
Previous Part Summary: {story['last_script_summary']}
Cliffhanger to open on: {story['next_hook']}
Is this the final part? {"YES - give a satisfying payoff ending." if is_final else "NO - end on a strong cliffhanger for the next part."}

Return ONLY valid JSON matching this schema:
{{
  "series_title": "same series title",
  "script": "110-140 word punchy spoken narration (no stage directions, no emojis)",
  "visual_queries": ["5 to 7 concise 2-3 word Pixabay stock video search terms matching each beat"],
  "title": "YouTube Short title under 70 chars including Part {next_part}",
  "description": "Engaging 2-3 sentence description + relevant hashtags including #shorts",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
  "thumbnail_text": "2-4 BOLD WORDS",
  "story_bible": "updated concise story bible",
  "last_script_summary": "2-sentence summary of what happened in this part",
  "next_hook": "1-sentence cliffhanger for next part (or empty string if final)"
}}
"""
    else:
        prompt = f"""
Turn this trending topic into a gripping Part 1 YouTube Short story or mystery hook: "{topic}"
End on a curiosity-gap cliffhanger so viewers comment/follow for Part 2.

Return ONLY valid JSON matching this schema:
{{
  "series_title": "short catchy series name",
  "script": "110-140 word punchy spoken narration (no stage directions, no emojis)",
  "visual_queries": ["5 to 7 concise 2-3 word Pixabay stock video search terms matching each beat"],
  "title": "YouTube Short title under 70 chars ending with (Part 1)",
  "description": "Engaging 2-3 sentence description + relevant hashtags including #shorts",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
  "thumbnail_text": "2-4 BOLD WORDS",
  "story_bible": "characters, tone, setting, and visual style to keep consistent across sequels",
  "last_script_summary": "2-sentence summary of Part 1",
  "next_hook": "1-sentence cliffhanger for Part 2"
}}
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(response.text)


# ---------------- STEP 3: VOICEOVER & SUBTITLES ----------------
async def create_voiceover(text, audio_path, srt_path):
    communicate = edge_tts.Communicate(text, VOICE, boundary="WordBoundary")
    submaker = edge_tts.SubMaker()
    with open(audio_path, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                submaker.feed(chunk)

    srt_content = submaker.get_srt().strip()
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_content)


# ---------------- STEP 4: FETCH STOCK CLIPS (PIXABAY) ----------------
def download_pixabay_clips(queries, count=5):
    api_key = os.environ["PIXABAY_API_KEY"]
    clip_paths = []
    for idx, q in enumerate(queries[:count]):
        url = (
            f"https://pixabay.com/api/videos/?key={api_key}"
            f"&q={requests.utils.quote(q)}&video_type=film&per_page=3"
        )
        r = requests.get(url, timeout=20).json()
        hits = r.get("hits", [])
        if not hits:
            continue
        videos = hits[0].get("videos", {})
        chosen = videos.get("large") or videos.get("medium") or videos.get("small")
        if not chosen or not chosen.get("url"):
            continue
        out_path = os.path.join(WORK_DIR, f"clip_{idx}.mp4")
        with requests.get(chosen["url"], stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in resp.iter_content(8192):
                    f.write(chunk)
        clip_paths.append(out_path)
    if not clip_paths:
        raise RuntimeError("No Pixabay video clips could be downloaded.")
    return clip_paths


def get_duration(path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ]
    return float(subprocess.check_output(cmd).decode().strip())


# ---------------- STEP 5: EDIT VIDEO (FFMPEG) ----------------
def render_video(clip_paths, audio_path, srt_path, output_path):
    audio_dur = get_duration(audio_path)
    per_clip = max(2.0, audio_dur / len(clip_paths))

    norm_paths = []
    for i, clip in enumerate(clip_paths):
        norm = os.path.join(WORK_DIR, f"norm_{i}.mp4")
        cmd = [
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", clip,
            "-t", f"{per_clip:.2f}",
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,format=yuv420p",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", norm
        ]
        subprocess.run(cmd, check=True)
        norm_paths.append(norm)

    concat_txt = os.path.join(WORK_DIR, "concat.txt")
    with open(concat_txt, "w", encoding="utf-8") as f:
        for p in norm_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")

    merged_video = os.path.join(WORK_DIR, "merged.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", merged_video],
        check=True
    )

    if os.path.exists(srt_path) and os.path.getsize(srt_path) > 0:
        srt_escaped = os.path.abspath(srt_path).replace("\\", "/").replace(":", "\\:")
        style = "FontName=DejaVu Sans,FontSize=18,Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=3,Alignment=2,MarginV=120"
        subprocess.run([
            "ffmpeg", "-y", "-i", merged_video, "-i", audio_path,
            "-vf", f"subtitles='{srt_escaped}':force_style='{style}'",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "192k", "-shortest", output_path
        ], check=True)
    else:
        print("Warning: subs.srt is empty, rendering without burned-in captions.")
        subprocess.run([
            "ffmpeg", "-y", "-i", merged_video, "-i", audio_path,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", output_path
        ], check=True)


# ---------------- STEP 6: THUMBNAIL (PILLOW) ----------------
def create_thumbnail(video_path, text, out_path):
    frame_path = os.path.join(WORK_DIR, "thumb_frame.jpg")
    subprocess.run(
        ["ffmpeg", "-y", "-ss", "1.5", "-i", video_path, "-vframes", "1", "-q:v", "2", frame_path],
        check=True
    )
    img = Image.open(frame_path).convert("RGB")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 95))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(font_path, 110) if os.path.exists(font_path) else ImageFont.load_default()
    clean_text = re.sub(r"\s+", " ", text).upper().strip()

    bbox = draw.textbbox((0, 0), clean_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = max(40, (w - tw) // 2), (h - th) // 2
    draw.text((x, y), clean_text, font=font, fill="yellow", stroke_width=8, stroke_fill="black")
    img.save(out_path, quality=92)


# ---------------- STEP 7: UPLOAD TO YOUTUBE ----------------
def upload_to_youtube(youtube, video_path, thumb_path, plan):
    body = {
        "snippet": {
            "title": plan["title"][:100],
            "description": plan["description"],
            "tags": plan.get("tags", []),
            "categoryId": "24",  # Entertainment
        },
        "status": {
            "privacyStatus": PRIVACY_STATUS,
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(video_path, chunksize=-1, resumable=True, mimetype="video/mp4")
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = req.execute()
    video_id = response["id"]

    try:
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg")
        ).execute()
    except Exception as e:
        print(f"Thumbnail upload skipped/failed: {e}")

    return video_id


# ---------------- MAIN ----------------
def main():
    youtube = get_youtube_client()
    stories = load_json(STORIES_FILE, [])
    used_topics = load_json(USED_TOPICS_FILE, [])

    sequel_target = check_stories_for_sequel(youtube, stories)

    if sequel_target:
        mode = "sequel"
        print(f"SEQUEL MODE triggered for '{sequel_target['title']}' (views: {sequel_target.get('last_views', 0)})")
        plan = generate_video_plan("sequel", story=sequel_target)
    else:
        mode = "trend"
        topic = fetch_trending_topic(used_topics)
        print(f"TREND MODE triggered for topic: {topic}")
        plan = generate_video_plan("trend", topic=topic)
        used_topics.append(topic)

    audio_path = os.path.join(WORK_DIR, "voice.mp3")
    srt_path = os.path.join(WORK_DIR, "subs.srt")
    video_path = os.path.join(WORK_DIR, "final_short.mp4")
    thumb_path = os.path.join(WORK_DIR, "thumbnail.jpg")

    asyncio.run(create_voiceover(plan["script"], audio_path, srt_path))
    clips = download_pixabay_clips(plan["visual_queries"])
    render_video(clips, audio_path, srt_path, video_path)
    create_thumbnail(video_path, plan["thumbnail_text"], thumb_path)

    video_id = upload_to_youtube(youtube, video_path, thumb_path, plan)
    print(f"Uploaded successfully! Video ID: {video_id}")

    # ---------------- STEP 8: UPDATE STORIES STATE ----------------
    now_iso = datetime.now(timezone.utc).isoformat()
    if mode == "sequel":
        sequel_target["part"] += 1
        sequel_target["video_id"] = video_id
        sequel_target["created_at"] = now_iso
        sequel_target["story_bible"] = plan["story_bible"]
        sequel_target["last_script_summary"] = plan["last_script_summary"]
        sequel_target["next_hook"] = plan["next_hook"]
        sequel_target["status"] = "completed" if sequel_target["part"] >= sequel_target.get("max_parts", MAX_PARTS) else "watching"
    else:
        stories.append({
            "series_id": str(uuid.uuid4())[:8],
            "title": plan["series_title"],
            "part": 1,
            "max_parts": MAX_PARTS,
            "video_id": video_id,
            "created_at": now_iso,
            "views_threshold": VIEWS_THRESHOLD,
            "last_views": 0,
            "status": "watching",
            "story_bible": plan["story_bible"],
            "last_script_summary": plan["last_script_summary"],
            "next_hook": plan["next_hook"],
        })

    save_json(STORIES_FILE, stories)
    save_json(USED_TOPICS_FILE, used_topics)


if __name__ == "__main__":
    main()
