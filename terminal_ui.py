"""
Terminal UI functions for the real-time speech translation script.
Handles loudness meter, colored text, scrollable text area, and file logging.
"""

import sys
import os
import datetime

# --- Log File Configuration ---
LOG_FILE_NAME = "app_log.txt"
_log_file = None


# ANSI escape codes for colors (simple examples)
class AnsiColors:
    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    HEADER = "\033[95m"  # Example for headers
    LOUDNESS_BAR = "\033[92m"  # Green for loudness bar


# --- UI Configuration ---
LOUDNESS_METER_LINE = 1  # Line number for the loudness meter (1-indexed from top)
HEADER_LINE = 2  # Line for the static header
TEXT_AREA_START_LINE = (
    4  # Line number where the scrollable text starts (adjusted for header)
)
TEXT_AREA_HEIGHT = 20  # Number of lines for the scrollable text area
LOUDNESS_BAR_WIDTH = 50  # Width of the loudness bar in characters

# --- Internal State ---
_text_lines = []  # Stores current lines in the scrollable text area
_ui_initialized = False


# --- Logging Functions ---
def _get_timestamp():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def start_log_file():
    global _log_file
    try:
        _log_file = open(LOG_FILE_NAME, "a", encoding="utf-8")
        log_event("--- Log Started ---")
    except IOError as e:
        print(f"Error opening log file {LOG_FILE_NAME}: {e}", file=sys.stderr)
        _log_file = None


def log_event(message: str):
    """Logs a message directly to the file with a timestamp."""
    if _log_file:
        try:
            _log_file.write(f"{_get_timestamp()} | {message}\n")
            _log_file.flush()  # Ensure it's written immediately
        except IOError as e:
            print(f"Error writing to log file: {e}", file=sys.stderr)


def close_log_file():
    global _log_file
    if _log_file:
        log_event("--- Log Ended ---")
        try:
            _log_file.close()
        except IOError as e:
            print(f"Error closing log file: {e}", file=sys.stderr)
        _log_file = None


# --- Cursor Manipulation ---
def _move_cursor(line, column=1):
    sys.stdout.write(f"\033[{line};{column}H")


def _clear_line():
    sys.stdout.write("\033[K")


def _hide_cursor():
    sys.stdout.write("\033[?25l")


def _show_cursor():
    sys.stdout.write("\033[?25h")


def _clear_screen():
    # Clears the screen and moves cursor to top-left for some terminals
    # For more robust clearing, platform-specific commands might be needed,
    # but this is a common one.
    sys.stdout.write("\033[2J\033[H")


# --- Public UI Functions ---


def initialize_ui():
    """Clears the screen, prepares for UI rendering, and starts logging."""
    global _ui_initialized, _text_lines
    start_log_file()
    log_event("UI: Initializing...")
    if os.name == "nt":  # Windows
        os.system("cls")
    else:  # Linux/macOS
        os.system("clear")
    _hide_cursor()
    _text_lines = []
    for _ in range(TEXT_AREA_HEIGHT):
        _text_lines.append("")

    _move_cursor(HEADER_LINE)
    _clear_line()
    sys.stdout.write(
        AnsiColors.HEADER
        + "--- Live Transcription & Translation ---"
        + AnsiColors.RESET
    )
    update_loudness_meter(0.0)
    _ui_initialized = True
    log_event("UI: Initialized.")
    sys.stdout.flush()


def update_loudness_meter(rms_value: float, max_rms: float = 1000.0):
    """
    Updates the loudness meter at the top of the screen.
    rms_value: Current RMS value of the audio.
    max_rms: The RMS value that corresponds to a full bar.
    """
    if not _ui_initialized:
        return

    _move_cursor(LOUDNESS_METER_LINE)
    _clear_line()

    normalized_rms = min(max(rms_value / max_rms, 0.0), 1.0)
    bar_fill_width = int(normalized_rms * LOUDNESS_BAR_WIDTH)
    bar = (
        AnsiColors.LOUDNESS_BAR
        + "❚" * bar_fill_width
        + AnsiColors.RESET
        + " " * (LOUDNESS_BAR_WIDTH - bar_fill_width)
    )

    label = "Loudness: "
    sys.stdout.write(label + f"[{bar}] {rms_value:.2f}")
    sys.stdout.flush()
    # Log RMS value too, but maybe less frequently or only if significant change
    # For now, not logging every RMS update to avoid overly verbose logs.


def add_text(text: str, color: str = AnsiColors.WHITE):
    """Adds text to UI and logs it (without color codes)."""
    global _text_lines
    # Log the raw text first
    log_event(f"UI_TEXT: {text}")

    if not _ui_initialized:
        print(f"{color}{text}{AnsiColors.RESET}")
        return

    _text_lines.append(f"{color}{text}{AnsiColors.RESET}")
    if len(_text_lines) > TEXT_AREA_HEIGHT:
        _text_lines.pop(0)

    for i, line_text in enumerate(_text_lines):
        _move_cursor(TEXT_AREA_START_LINE + i)
        _clear_line()
        sys.stdout.write(line_text)

    _move_cursor(TEXT_AREA_START_LINE + TEXT_AREA_HEIGHT)
    _clear_line()
    sys.stdout.flush()


def cleanup_ui():
    """Restores cursor, cleans UI, and closes log file."""
    log_event("UI: Cleaning up...")
    if _ui_initialized:
        _move_cursor(TEXT_AREA_START_LINE + TEXT_AREA_HEIGHT + 1)
        _clear_line()
        _show_cursor()
        sys.stdout.write(AnsiColors.RESET)
        sys.stdout.flush()
    log_event("UI: Cleanup complete.")
    close_log_file()


if __name__ == "__main__":
    # Example usage / test
    import time

    try:
        initialize_ui()
        add_text("System Initialized.", AnsiColors.CYAN)
        log_event("TEST: System Initialized event logged directly.")
        time.sleep(1)

        for i in range(TEXT_AREA_HEIGHT + 5):  # Test scrolling
            rms = (i * 100) % (LOUDNESS_BAR_WIDTH * 20)  # Simulate changing RMS
            update_loudness_meter(rms, max_rms=LOUDNESS_BAR_WIDTH * 20)
            if i % 5 == 0:  # Log RMS periodically
                log_event(f"TEST: RMS value {rms:.2f}")

            color = AnsiColors.WHITE
            if i % 3 == 0:
                color = AnsiColors.YELLOW
                log_event(f"TEST: Adding yellow text event #{i + 1}")
            elif i % 3 == 1:
                color = AnsiColors.GREEN
            add_text(f"Event message #{i + 1} with details.", color)
            if i == 5:
                add_text("This is a longer message.", AnsiColors.MAGENTA)
            time.sleep(0.2)

        add_text("Test complete.", AnsiColors.BLUE)
        time.sleep(1)

    except KeyboardInterrupt:
        log_event("TEST: User interrupted with Ctrl+C.")
        # cleanup_ui will be called in finally
    except Exception as e_test:
        log_event(f"TEST: An error occurred in test: {e_test}")
    finally:
        cleanup_ui()
        # The final print to console is fine here as UI is cleaned up.
        print(f"Test finished. Check {LOG_FILE_NAME} for detailed logs.")
