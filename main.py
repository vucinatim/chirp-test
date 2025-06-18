"""
Real-time speech translation using Google Cloud Speech-to-Text API (Chirp-2 model).
"""

import os
import numpy as np

from google.api_core.client_options import ClientOptions
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech
import sounddevice as sd
from google.api_core.exceptions import NotFound

from terminal_ui import (
    initialize_ui,
    update_loudness_meter,
    add_text,
    cleanup_ui,
    AnsiColors,
    log_event,  # Explicitly import for logging errors if needed outside add_text
)

# Set environment variable for Google Cloud credentials
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "credentials-google.json"

# Constants
PROJECT_ID = "servicetests-1578282082602"
LOCATION = "us-central1"
API_ENDPOINT = f"{LOCATION}-speech.googleapis.com"
RECOGNIZER_NAME = "chirp-test-recognizer"
RECOGNIZER_PATH = (
    f"projects/{PROJECT_ID}/locations/{LOCATION}/recognizers/{RECOGNIZER_NAME}"
)

SAMPLE_RATE = 16000
CHUNK_DURATION_SECONDS = 0.5
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_SECONDS)

source_language = "en-US"  # User added
target_language = "de-DE"  # User added


def microphone_stream():
    """Yields audio data from the microphone in chunks."""
    # These prints will appear before UI initialization and be cleared.
    # Consider using log_event for pre-UI init messages if they need to be in the log.
    print(
        f"Starting microphone stream with {SAMPLE_RATE} Hz, {CHUNK_SAMPLES} samples per chunk..."
    )
    print("Speak into the microphone. Press Ctrl+C to stop.")
    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=CHUNK_SAMPLES
    ) as stream:
        while True:
            audio_chunk, overflowed = stream.read(CHUNK_SAMPLES)
            if overflowed:
                add_text("Warning: Input audio overflowed", AnsiColors.RED)
            rms_val = np.sqrt(np.mean(np.square(audio_chunk.astype(np.float32))))
            update_loudness_meter(rms_val)
            yield audio_chunk.tobytes()


def get_or_create_recognizer(
    client: SpeechClient, project_id: str, location: str, recognizer_id: str
) -> cloud_speech.Recognizer | None:
    recognizer_path = client.recognizer_path(project_id, location, recognizer_id)
    try:
        # These prints are fine, they occur before UI init or if it fails.
        print(f"Attempting to get recognizer: {recognizer_path}")
        recognizer = client.get_recognizer(name=recognizer_path)
        print(f"Found existing recognizer: {recognizer.name}")
        return recognizer
    except NotFound:
        print(f"Recognizer '{recognizer_id}' not found. Creating a new one...")
        recognizer_config = cloud_speech.RecognitionConfig(
            model="chirp_2",
            language_codes=[source_language],
            features=cloud_speech.RecognitionFeatures(
                enable_automatic_punctuation=True
            ),
            auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
        )
        recognizer_obj = cloud_speech.Recognizer(
            default_recognition_config=recognizer_config, display_name=recognizer_id
        )
        request = cloud_speech.CreateRecognizerRequest(
            parent=f"projects/{project_id}/locations/{location}",
            recognizer=recognizer_obj,
            recognizer_id=recognizer_id,
        )
        try:
            print(
                f"Creating recognizer '{recognizer_id}' for '{source_language}' (model: chirp_2)..."
            )
            operation = client.create_recognizer(request=request)
            recognizer = operation.result()
            print(f"Successfully created recognizer: {recognizer.name}")
            return recognizer
        except Exception as e:
            print(f"Error creating recognizer '{recognizer_id}': {e}")
            return None
    except Exception as e:
        print(f"Error getting recognizer '{recognizer_id}': {e}")
        return None


def main():
    print("Real-time Google Chirp-2 translation script starting...")
    try:
        client = SpeechClient(client_options=ClientOptions(api_endpoint=API_ENDPOINT))
        print("Speech client initialized successfully.")
    except Exception as e:
        print(f"Error initializing Speech client: {e}")  # User's preferred simple error
        # No traceback.format_exc()
        return

    recognizer = get_or_create_recognizer(client, PROJECT_ID, LOCATION, RECOGNIZER_NAME)
    if not recognizer:
        print("Failed to get or create a recognizer. Exiting.")
        return
    print(f"Using recognizer: {recognizer.name}")

    recognition_config_override = cloud_speech.RecognitionConfig(
        model="chirp_2",
        language_codes=[source_language],
        explicit_decoding_config=cloud_speech.ExplicitDecodingConfig(
            encoding=cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=SAMPLE_RATE,
            audio_channel_count=1,
        ),
        features=cloud_speech.RecognitionFeatures(enable_automatic_punctuation=True),
        translation_config=cloud_speech.TranslationConfig(
            target_language=target_language
        ),
    )
    streaming_config = cloud_speech.StreamingRecognitionConfig(
        config=recognition_config_override,
        streaming_features=cloud_speech.StreamingRecognitionFeatures(
            interim_results=True, enable_voice_activity_events=True
        ),
    )

    def request_generator(r_path, s_config, audio_gen):
        yield cloud_speech.StreamingRecognizeRequest(
            recognizer=r_path, streaming_config=s_config
        )
        for audio_chunk_bytes in audio_gen:
            yield cloud_speech.StreamingRecognizeRequest(audio=audio_chunk_bytes)

    audio_input_generator = microphone_stream()
    requests = request_generator(
        RECOGNIZER_PATH, streaming_config, audio_input_generator
    )

    initialize_ui()
    add_text(
        f"(Listening {source_language} -> {target_language}. Press Ctrl+C to stop)",
        AnsiColors.MAGENTA,
    )

    try:
        responses = client.streaming_recognize(requests=requests)
        for response in responses:
            if not response.results:
                continue
            result = response.results[0]
            if not result.alternatives:
                continue
            alternative = result.alternatives[0]
            if alternative.transcript:  # User's preferred display logic
                add_text(
                    f"({result.language_code}): {alternative.transcript}",
                    AnsiColors.GREEN if result.is_final else AnsiColors.WHITE,
                )
    except KeyboardInterrupt:
        add_text("Streaming stopped by user.", AnsiColors.RED)
    except Exception as e:
        # Log the error to the file, then cleanup UI, then print to console
        log_event(f"ERROR_STREAMING: {e}")  # Explicitly log the error to file
        cleanup_ui()  # Cleanup UI before printing error to console
        print(
            f"\nAn error occurred during streaming: {e}"
        )  # User's preferred simple error
        # No traceback.format_exc()
    finally:
        cleanup_ui()


if __name__ == "__main__":
    main()
