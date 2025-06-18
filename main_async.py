"""
Real-time speech translation using Google Cloud Speech-to-Text API (Chirp-2 model) - ASYNC VERSION.
"""

import os
import numpy as np
import asyncio

from google.api_core.client_options import ClientOptions
from google.cloud.speech_v2 import SpeechAsyncClient
from google.cloud.speech_v2.types import cloud_speech
import sounddevice as sd
from google.api_core.exceptions import NotFound

from terminal_ui import (
    initialize_ui,
    update_loudness_meter,
    add_text,
    cleanup_ui,
    AnsiColors,
    log_event,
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


async def microphone_stream():
    """Yields audio data from the microphone in chunks asynchronously."""
    # These prints will appear before UI initialization and be cleared.
    # Consider using log_event for pre-UI init messages if they need to be in the log.
    print(
        f"Starting microphone stream with {SAMPLE_RATE} Hz, {CHUNK_SAMPLES} samples per chunk..."
    )
    print("Speak into the microphone. Press Ctrl+C to stop.")
    loop = asyncio.get_running_loop()
    # Use a try-finally to ensure stream is closed if the generator is stopped prematurely
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=CHUNK_SAMPLES
    )
    try:
        stream.start()
        while True:
            audio_chunk, overflowed = await loop.run_in_executor(
                None, stream.read, CHUNK_SAMPLES
            )
            if overflowed:
                add_text("Warning: Input audio overflowed", AnsiColors.RED)
            rms_val = np.sqrt(np.mean(np.square(audio_chunk.astype(np.float32))))
            update_loudness_meter(rms_val)
            yield audio_chunk.tobytes()
    finally:
        stream.stop()
        stream.close()
        log_event("Microphone stream stopped and closed.")


async def get_or_create_recognizer(
    client: SpeechAsyncClient, project_id: str, location: str, recognizer_id: str
) -> cloud_speech.Recognizer | None:
    recognizer_path = client.recognizer_path(project_id, location, recognizer_id)
    try:
        # These prints are fine, they occur before UI init or if it fails.
        print(f"Attempting to get recognizer: {recognizer_path}")
        recognizer = await client.get_recognizer(name=recognizer_path)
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
        request_create = cloud_speech.CreateRecognizerRequest(
            parent=f"projects/{project_id}/locations/{location}",
            recognizer=recognizer_obj,
            recognizer_id=recognizer_id,
        )
        try:
            print(
                f"Creating recognizer '{recognizer_id}' for '{source_language}' (model: chirp_2)..."
            )
            operation = await client.create_recognizer(request=request_create)
            recognizer = await operation.result()
            print(f"Successfully created recognizer: {recognizer.name}")
            return recognizer
        except Exception as e:
            print(f"Error creating recognizer '{recognizer_id}': {e}")
            return None
    except Exception as e:
        print(f"Error getting/creating recognizer '{recognizer_id}': {e}")
        return None


async def main():
    print("Real-time Google Chirp-2 translation script (ASYNC) starting...")
    initialize_ui()  # Initialize UI once at the beginning

    try:
        async with SpeechAsyncClient(
            client_options=ClientOptions(api_endpoint=API_ENDPOINT)
        ) as client:
            log_event("SpeechAsyncClient initialized and context entered.")
            add_text("Speech client initialized.", AnsiColors.CYAN)

            recognizer = await get_or_create_recognizer(
                client, PROJECT_ID, LOCATION, RECOGNIZER_NAME
            )
            if not recognizer:
                add_text(
                    "Failed to get or create a recognizer. Exiting.", AnsiColors.RED
                )
                log_event("ERROR: Failed to get or create recognizer.")
                return
            add_text(f"Using recognizer: {recognizer.name}", AnsiColors.CYAN)
            log_event(f"Using recognizer: {recognizer.name}")

            recognition_config_override = cloud_speech.RecognitionConfig(
                model="chirp_2",
                language_codes=[source_language],
                explicit_decoding_config=cloud_speech.ExplicitDecodingConfig(
                    encoding=cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
                    sample_rate_hertz=SAMPLE_RATE,
                    audio_channel_count=1,
                ),
                features=cloud_speech.RecognitionFeatures(
                    enable_automatic_punctuation=True
                ),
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

            async def request_generator(r_path, s_config, audio_gen_async):
                yield cloud_speech.StreamingRecognizeRequest(
                    recognizer=r_path, streaming_config=s_config
                )
                async for audio_chunk_bytes in audio_gen_async:
                    yield cloud_speech.StreamingRecognizeRequest(
                        audio=audio_chunk_bytes
                    )

            audio_input_generator = microphone_stream()
            requests = request_generator(
                RECOGNIZER_PATH, streaming_config, audio_input_generator
            )

            add_text(
                f"(Listening {source_language} -> {target_language}. Press Ctrl+C to stop)",
                AnsiColors.MAGENTA,
            )
            log_event(f"Streaming started: {source_language} -> {target_language}")

            # Corrected: await the call to streaming_recognize, then iterate.
            response_stream = await client.streaming_recognize(requests=requests)
            async for response in response_stream:
                if not response.results:
                    continue
                result = response.results[0]
                if not result.alternatives:
                    continue
                alternative = result.alternatives[0]
                if alternative.transcript:
                    add_text(
                        f"({result.language_code}): {alternative.transcript}",
                        AnsiColors.GREEN if result.is_final else AnsiColors.WHITE,
                    )
            log_event("Finished processing streaming responses.")
        log_event("SpeechAsyncClient context exited, client closed.")

    except KeyboardInterrupt:
        add_text("Streaming/application stopped by user.", AnsiColors.RED)
        log_event("KeyboardInterrupt: Streaming/application stopped by user.")
    except Exception as e:
        error_message = f"An error occurred in main: {e}"
        log_event(f"ERROR_ASYNC_MAIN: {error_message}")
        add_text(error_message, AnsiColors.RED)
        print(f"\n{error_message}")
    finally:
        cleanup_ui()
        log_event("UI cleanup finished.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # This will likely be caught inside main() first, but as a safeguard:
        log_event("Application forcefully terminated (Ctrl+C at asyncio.run level).")
        print("\033[?25h")  # Show cursor
    except Exception as e_outer:
        log_event(f"ERROR_ASYNC_OUTER: Unhandled exception at top level: {e_outer}")
        print(f"Unhandled exception at top level: {e_outer}")
        print("\033[?25h")
