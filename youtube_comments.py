from googleapiclient.discovery import build
import csv

API_KEY = "AIzaSyDxcDfVHMGmHusqKl2GGCkNiMJtTgNkk-U"
youtube = build(
    "youtube",
    "v3",
    developerKey=API_KEY,
    cache_discovery=False
)

video_id = "uiCW4He-PVo"
print("VIDEO ID:",video_id)

comments = []
next_page_token = None

while len(comments) < 500:

    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=100,
        pageToken=next_page_token,
        textFormat="plainText"
    )

    response = request.execute()

    for item in response.get("items", []):

        comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]

        if comment not in comments:
            comments.append(comment)

        if len(comments) >= 500:
            break

    print("Comments collected:", len(comments))

    next_page_token = response.get("nextPageToken")

    if not next_page_token:
        break

with open(
    "youtube_comments.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow(["comment"])

    for comment in comments:
        writer.writerow([comment])

print("\nTotal comments fetched:", len(comments))
print("Comments saved to youtube_comments.csv")