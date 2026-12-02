from flask import Flask, request, render_template, session
import pickle
import os
import uuid
import re
from urllib.parse import urlparse, parse_qs

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from googleapiclient.discovery import build


# =========================================================
# YOUTUBE API KEY
# =========================================================

API_KEY = "AIzaSyDxcDfVHMGmHusqKl2GGCkNiMJtTgNkk-U"


# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)
app.secret_key = "sentiment_analysis_secret_key"

analysis_data = {}

base = os.path.dirname(os.path.abspath(__file__))


# =========================================================
# LOAD TRAINED MODEL AND VECTORIZER
# =========================================================

with open(os.path.join(base, "Model.pkl"), "rb") as file:
    model = pickle.load(file)

with open(os.path.join(base, "Vectorize.pkl"), "rb") as file:
    vectorizer = pickle.load(file)


# =========================================================
# CLEAN TEXT
# =========================================================

def clean(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    # Preserve apostrophes inside contractions
    text = re.sub(
        r"(?<=\w)['’](?=\w)",
        "",
        text
    )

    # Remove punctuation and emojis without joining words
    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
        flags=re.UNICODE
    )

    # Normalize extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text

# =========================================================
# EXTRACT YOUTUBE VIDEO ID
# =========================================================

def extract_video_id(url):
    try:
        url = url.strip()
        parsed_url = urlparse(url)
        host = parsed_url.netloc.lower()
        video_id = ""

        if host.endswith("youtu.be"):
            video_id = parsed_url.path.strip("/").split("/")[0]

        elif host.endswith("youtube.com") or host.endswith("youtube-nocookie.com"):
            if parsed_url.path == "/watch":
                video_id = parse_qs(parsed_url.query).get("v", [""])[0]

            elif parsed_url.path.startswith(("/shorts/", "/embed/", "/live/")):
                parts = parsed_url.path.strip("/").split("/")
                if len(parts) >= 2:
                    video_id = parts[1]

        if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            return video_id

        return None

    except Exception as e:
        print("Video ID Error:", e)
        return None

# =========================================================
# FETCH YOUTUBE COMMENTS
# =========================================================

def fetch_youtube_comments(video_id):
    youtube = build(
        "youtube",
        "v3",
        developerKey=API_KEY
    )

    comments = []
    next_page_token = None

    while True:
        response = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            pageToken=next_page_token,
            textFormat="plainText"
        ).execute()

        print("API ITEMS:", len(response.get("items", [])))

        for item in response.get("items", []):
            top_comment = (
                item["snippet"]["topLevelComment"]["snippet"]
            )

            text = top_comment.get("textDisplay", "")

            if text:
                comments.append(text)

            # Fetch replies, if any
            total_replies = item["snippet"].get(
                "totalReplyCount", 0
            )

            if total_replies > 0:
                try:
                    reply_response = youtube.comments().list(
                        part="snippet",
                        parentId=item["id"],
                        maxResults=100,
                        textFormat="plainText"
                    ).execute()

                    for reply_item in reply_response.get("items", []):
                        reply_text = reply_item["snippet"].get(
                            "textDisplay", ""
                        )

                        if reply_text:
                            comments.append(reply_text)

                except Exception as reply_error:
                    print("Reply Error:", reply_error)

        next_page_token = response.get("nextPageToken")

        if not next_page_token:
            break

    return comments


# =========================================================
# HOME PAGE
# =========================================================

@app.route("/", methods=["GET", "POST"])
def home():
    return render_template("Home.html")


# =========================================================
# ANALYZE YOUTUBE COMMENTS
# =========================================================

@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    result = None
    comment = ""

    platform_url = ""
    youtube_url = ""
    youtube_comments = []
    youtube_results = []

    youtube_count = 0
    youtube_pos = 0
    youtube_neg = 0
    youtube_neu = 0
    youtube_graph = ""

    if request.method == "POST":
        print("POST REQUEST RECEIVED")

        platform_url = request.form.get(
            "platform_url", ""
        ).strip()

        youtube_url = platform_url

        print("PLATFORM: youtube")
        print("URL:", platform_url)

        try:
            if not platform_url:
                raise ValueError("Please enter a YouTube video URL.")

            video_id = extract_video_id(platform_url)

            print("VIDEO ID:", video_id)
            print("API KEY PRESENT:", bool(API_KEY and API_KEY != "YOUR_YOUTUBE_API_KEY"))

            if not video_id:
                raise ValueError("Invalid YouTube video URL.")

            if not API_KEY or API_KEY == "YOUR_YOUTUBE_API_KEY":
                raise ValueError(
                    "Please add your YouTube Data API key in app.py."
                )

            # Fetch comments
            youtube_comments = fetch_youtube_comments(video_id)

            print(
                "Total YouTube comments fetched:",
                len(youtube_comments)
            )

            # ---------------------------------------------
            # SENTIMENT PREDICTION
            # ---------------------------------------------

            for text in youtube_comments:
                try:
                    cleaned = clean(text)
                    normalized = " ".join(
                        str(text).lower().split()
                    ).strip()

                    # Specific phrase corrections
                    neutral_phrases =[
                        "cumbum",
                        "location",
                        "address",
                        "address please",
                        "address send me",
                        "address sollunga",
                        "address podunga",
                        "market address",
                        "where to buy",
                        "where is the shop",
                        "where is your shop",
                        "exact location",
                        "online available",
                        "online order",
                        "online available irukka",
                        "online available ah",
                        "online order unda",
                        "number please",
                        "phone number",
                        "time bro",
                        "time sollunga",
                        "timing solluga",
                        "market timings",
                        "monday market",
                        "monday evening",
                        "monday night",
                        "sunday evening",
                        "panneer selvam park",
                        "post office opposite",
                        "how can i order",
                        "how can i ordar it",
                        "where to buy",
                        "1 piece available",
                        "each shop number",
                        "bro location update",
                        "can you tell exact location",
                        "ero de",
                        "erode",
                        "anna",
                        "hi brother",
                        "yes",
                        "yes it's true",
                        "no it's true",
                        "ipavum unda",
                        "ஏரியா",
                        "என்ன கிழமை",
                        "விலை எவ்வளவு",
                        "ஆன்லைன் ஆர்டர் உண்டா",
                        "இடம்",
                        "நேரம் சொல்லுங்க",
                        "எந்த ஊரு",
                        "கடை எங்கே",
                        "எங்கே கிடைக்கும்",
                        "எவ்வளவு விலை",
                    ]

                    positive_phrases = [
                        "super",
                        "super video",
                        "super video bro",
                        "super quality",
                        "nice",
                        "nice pa",
                        "good",
                        "good afternoon",
                        "good morning",
                        "very interesting video",
                        "thank you",
                        "thank you sir",
                        "thank you so much",
                        "congratulations",
                        "excellent",
                        "excellent quality",
                        "விலை குறைவு தரம் நிறைவு",
                        "நன்றி",
                        "மிகவும் நல்லது",
                        "தரம் நன்றாக உள்ளது",
                        "சூப்பர்",
                        "நல்ல தரம்",
                    ]

                    negative_phrases = [
                        "total fraud",
                        "fraud",
                        "worst quality",
                        "worst",
                        "waste",
                        "don't buy",
                        "do not buy",
                        "total time waste",
                        "watching this video total time waste",
                        "over rate",
                        "rate is too high",
                        "price is very costly",
                        "nallave illa",
                        "vathanthi",
                        "poi yemath",
                        "emathitanga",
                        "emathuringa",
                        "yemaradhenga",
                        "yemathuttan",
                        "unmai thanaa",
                        "suththa fraud",
                        "சுத்த பிராடு",
                        "விலை அதிகம்",
                        "விலை மிகவும் அதிகம்",
                        "முற்றிலும் பொய்",
                        "ஏமாற்றுகிறார்கள்",
                        "தரம் சரியில்லை",
                        "நம்பாதீங்க",
                        "போகாதீங்க",
                        "போகாதீர்கள்",
                        "மோசமான தரம்",
                        "நல்லவே இல்லை",
                    ]

                    if any(
                        phrase in normalized
                        for phrase in negative_phrases
                    ):
                        sentiment = "negative"

                    elif any(
                        normalized == phrase
                        or normalized.startswith(phrase + " ")
                        for phrase in positive_phrases
                    ):
                        sentiment = "positive"

                    elif any(
                        normalized == phrase
                        or normalized.startswith(phrase + " ")
                        for phrase in neutral_phrases
                    ):
                        sentiment = "neutral"

                    else:
                        vector = vectorizer.transform([cleaned])
                        prediction = model.predict(vector)[0]
                        sentiment = str(prediction).strip().lower()

                except Exception as prediction_error:
                    print(
                        "YouTube prediction error:",
                        prediction_error
                    )
                    sentiment = "neutral"

                if sentiment == "positive":
                    label = "Positive"
                    youtube_pos += 1

                elif sentiment == "negative":
                    label = "Negative"
                    youtube_neg += 1

                else:
                    label = "Neutral"
                    youtube_neu += 1

                youtube_results.append({
                    "comment": text,
                    "sentiment": label
                })

            youtube_count = len(youtube_results)

            print("Total comments analyzed:", youtube_count)
            print("Positive:", youtube_pos)
            print("Negative:", youtube_neg)
            print("Neutral:", youtube_neu)
            # ---------------------------------------------
            # CREATE BAR GRAPH
            # ---------------------------------------------

            static_folder = os.path.join(base, "static")
            os.makedirs(static_folder, exist_ok=True)

            labels = ["Positive", "Negative", "Neutral"]
            counts = [youtube_pos, youtube_neg, youtube_neu]

            plt.figure(figsize=(7, 5))

            plt.bar(
                labels,
                counts,
                color=["green", "red", "gold"]
            )

            plt.title(
                "YouTube Sentiment Analysis",
                fontsize=16,
                fontweight="bold"
            )

            plt.xlabel("Sentiment")
            plt.ylabel("Number of Comments")
            plt.tight_layout()

            graph_path = os.path.join(
                static_folder,
                "youtube_graph.png"
            )

            plt.savefig(
                graph_path,
                dpi=150,
                bbox_inches="tight"
            )

            plt.close()

            youtube_graph = "youtube_graph.png"

        except Exception as e:
            print("YouTube Analysis Error:", e)
            result = str(e)

    # ---------------------------------------------
    # SAVE ANALYSIS DATA FOR COMMENTS PAGE
    # ---------------------------------------------

    if request.method == "POST" and youtube_results:
        analysis_id = uuid.uuid4().hex

        analysis_data[analysis_id] = {
            "platform": "youtube",
            "platform_url": platform_url,
            "youtube_results": youtube_results,
            "youtube_pos": youtube_pos,
            "youtube_neg": youtube_neg,
            "youtube_neu": youtube_neu,
            "youtube_count": youtube_count,
            "youtube_graph": youtube_graph
        }

        session["analysis_id"] = analysis_id

    return render_template(
        "Index.html",
        result=result,
        comment=comment,
        platform_url=platform_url,
        platform="youtube",
        youtube_url=youtube_url,
        youtube_comments=youtube_comments,
        youtube_count=youtube_count,
        youtube_results=youtube_results,
        youtube_pos=youtube_pos,
        youtube_neg=youtube_neg,
        youtube_neu=youtube_neu,
        youtube_graph=youtube_graph
    )


# =========================================================
# COMMENTS PAGE
# =========================================================

@app.route("/comments")
def comments():
    analysis_id = session.get("analysis_id")

    data = analysis_data.get(analysis_id, {})

    return render_template(
        "Comments.html",
        platform="youtube",
        platform_url=data.get("platform_url", ""),
        youtube_results=data.get("youtube_results", [])
    )


# =========================================================
# GRAPH PAGE
# =========================================================

@app.route("/graph")
def graph():
    return render_template(
        "Graph.html",
        graph_file="youtube_graph.png",
        title="YouTube Sentiment Analysis",
        platform="youtube"
    )


# =========================================================
# RUN FLASK APP
# =========================================================

if __name__ == "__main__":
    import webbrowser
    import threading

    threading.Timer(
        2,
        lambda: webbrowser.open("http://127.0.0.1:5000")
    ).start()

    app.run(debug=False)