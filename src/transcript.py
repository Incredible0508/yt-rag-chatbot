from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from src.config import VIDEO_ID, LANGUAGES


def fetch_transcript(video_id=VIDEO_ID, languages=LANGUAGES):
    try:
        transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=list(languages)).to_raw_data()
        transcript = " ".join(chunk["text"] for chunk in transcript_list)
        return transcript
        
    except TranscriptsDisabled:
        print("No captions available for this video")
        return ""

    except Exception as e:
        print(f"An error occurred: {e}")
        return ""