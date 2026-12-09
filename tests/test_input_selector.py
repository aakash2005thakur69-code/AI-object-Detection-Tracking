"""Tests for the interactive input menu and the connect/retry flow."""

import pytest

from input_sources.ip_camera import StreamConnectionError
from input_sources.selector import (
    IMAGE,
    IP_CAMERA,
    VIDEO,
    WEBCAM,
    InputChoice,
    ask_reconnect,
    connect_ip_camera,
    prompt_input_choice,
    prompt_stream_url,
)


class Script:
    """Feeds scripted answers to input() and records everything printed."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []
        self.out = []

    def input(self, prompt=""):
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def print(self, text=""):
        self.out.append(text)

    @property
    def text(self):
        return "\n".join(self.out)


def choose(*answers):
    s = Script(*answers)
    return prompt_input_choice(s.input, s.print), s


def test_menu_shows_all_four_sources():
    _, s = choose("q")
    for line in ("1. Laptop Webcam", "2. Phone IP Camera", "3. Video File", "4. Static Image"):
        assert line in s.text


def test_choice_webcam():
    choice, _ = choose("1")
    assert choice == InputChoice(WEBCAM)


def test_choice_phone_ip_camera_with_runtime_url():
    choice, s = choose("2", "http://192.168.1.77:4747/video")
    assert choice == InputChoice(IP_CAMERA, "http://192.168.1.77:4747/video")


def test_different_url_each_launch():
    a, _ = choose("2", "http://10.0.0.2:8080/video")
    b, _ = choose("2", "rtsp://10.0.0.9:8554/live")
    assert a.value != b.value


def test_invalid_url_loop_inside_prompt():
    s = Script("ftp://1.2.3.4/x", "http://1.2.3.4:99999/v", "http://192.168.0.9:8080/video")
    stream = prompt_stream_url(s.input, s.print)
    assert stream.url == "http://192.168.0.9:8080/video"
    assert "Unsupported protocol" in s.text and "port" in s.text


def test_missing_protocol_is_fixed_and_user_told():
    s = Script("192.168.0.9:8080/video")
    stream = prompt_stream_url(s.input, s.print)
    assert stream.url == "http://192.168.0.9:8080/video"
    assert "'http://' was added" in s.text


def test_empty_url_returns_to_menu():
    choice, _ = choose("2", "", "1")
    assert choice == InputChoice(WEBCAM)


def test_invalid_menu_choice_reprompts():
    choice, s = choose("9", "abc", "1")
    assert choice == InputChoice(WEBCAM)
    assert s.text.count("Invalid choice") == 2


def test_quit():
    choice, _ = choose("Q")
    assert choice is None


def test_eof_falls_back_to_webcam():
    choice, s = choose()
    assert choice == InputChoice(WEBCAM)
    assert "webcam" in s.text.lower()


def test_video_and_image_paths(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    image = tmp_path / "pic.jpg"
    image.write_bytes(b"x")

    choice, _ = choose("3", f'"{video}"')
    assert choice == InputChoice(VIDEO, str(video))

    choice, s = choose("4", str(tmp_path / "missing.jpg"), str(image))
    assert choice == InputChoice(IMAGE, str(image))
    assert "File not found" in s.text


# ---------------------------------------------------------------- connect flow
class FakeCapture:
    def __init__(self, stream, fail=False, **options):
        self.stream = stream
        self.fail = fail
        self.released = False
        self.options = options

    def start(self):
        if self.fail:
            raise StreamConnectionError("Timed out connecting to the phone.")

    def release(self):
        self.released = True


def factory_sequence(*fail_flags):
    created = []
    flags = list(fail_flags)

    def make(stream, **options):
        cap = FakeCapture(stream, fail=flags.pop(0), **options)
        created.append(cap)
        return cap

    return make, created


def test_connect_success_prints_expected_messages():
    make, created = factory_sequence(False)
    s = Script()
    cap = connect_ip_camera("http://192.168.1.2:8080/video", s.input, s.print, capture_factory=make)
    assert cap is created[0] and not cap.released
    assert "Connecting to phone camera..." in s.text and "Connection successful." in s.text
    assert cap.stream.url == "http://192.168.1.2:8080/video"


def test_connect_failure_then_retry_same_url_succeeds():
    make, created = factory_sequence(True, False)
    s = Script("r")
    cap = connect_ip_camera("http://192.168.1.2:8080/video", s.input, s.print, capture_factory=make)
    assert cap is created[1]
    assert "Connection failed: Timed out" in s.text
    assert len(created) == 2


def test_connect_failure_then_new_url():
    make, created = factory_sequence(True, False)
    s = Script("n", "http://192.168.1.50:8080/video")
    cap = connect_ip_camera("http://192.168.1.2:8080/video", s.input, s.print, capture_factory=make)
    assert cap.stream.url == "http://192.168.1.50:8080/video"


def test_connect_failure_then_quit_returns_none():
    make, _ = factory_sequence(True)
    s = Script("q")
    assert connect_ip_camera("http://192.168.1.2:8080/video", s.input, s.print, capture_factory=make) is None


def test_non_interactive_failure_returns_none_without_prompting():
    make, _ = factory_sequence(True)
    s = Script()
    cap = connect_ip_camera("http://192.168.1.2:8080/video", s.input, s.print,
                            interactive=False, capture_factory=make)
    assert cap is None and s.prompts == []


def test_malformed_cli_url_reported_and_new_url_offered():
    make, created = factory_sequence(False)
    s = Script("n", "http://192.168.1.9:8080/video")
    cap = connect_ip_camera("ftp://nope", s.input, s.print, capture_factory=make)
    assert "Invalid URL" in s.text and "Unsupported protocol" in s.text
    assert cap.stream.url == "http://192.168.1.9:8080/video"
    # 'retry' is not offered for a malformed URL
    assert "[R]etry" not in s.prompts[0]


def test_unexpected_exception_releases_capture():
    class Boom(FakeCapture):
        def start(self):
            raise OSError("socket exploded")

    made = []

    def make(stream, **o):
        made.append(Boom(stream))
        return made[-1]

    s = Script("q")
    assert connect_ip_camera("http://1.2.3.4/v", s.input, s.print, capture_factory=make) is None
    assert made[0].released and "unexpectedly" in s.text


def test_capture_options_are_forwarded():
    make, created = factory_sequence(False)
    connect_ip_camera("http://1.2.3.4/v", capture_factory=make, open_timeout=3.0)
    assert created[0].options == {"open_timeout": 3.0}


@pytest.mark.parametrize("answer, expected", [("r", "retry"), ("", "retry"), ("n", "new"), ("q", "quit")])
def test_ask_reconnect(answer, expected):
    s = Script(answer)
    assert ask_reconnect(s.input, s.print) == expected


def test_ask_reconnect_eof_quits():
    s = Script()
    assert ask_reconnect(s.input, s.print) == "quit"
