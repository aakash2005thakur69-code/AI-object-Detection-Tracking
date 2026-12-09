"""End-to-end tests of src/main.py: menu -> paste URL -> connect -> run -> lost -> reconnect."""

import builtins
import functools
import sys

import cv2
import pytest

# Imported first: installs stand-ins for torch/ultralytics-dependent modules when they are absent.
from test_pipeline_ip_camera import kill_server, make_pipeline  # noqa: F401,I001

import main as main_module  # noqa: E402
from input_sources import selector  # noqa: E402
from input_sources.ip_camera import IPCameraCapture  # noqa: E402
from mjpeg_server import MJPEGServer  # noqa: E402


@pytest.fixture
def fast_camera(monkeypatch):
    """Short timeouts so a vanished 'phone' is detected in about a second."""
    monkeypatch.setattr(
        selector,
        "IPCameraCapture",
        functools.partial(
            IPCameraCapture, open_timeout=4, read_timeout=0.5,
            max_reconnect_attempts=1, reconnect_delay=0.05,
        ),
    )


def use_pipeline(monkeypatch, pipeline):
    """Make main.py use `pipeline` (keeping ProcessingPipeline's static helpers available)."""
    real = main_module.ProcessingPipeline
    stand_in = type("StandIn", (real,), {"__new__": lambda cls, config_path=None: pipeline})
    monkeypatch.setattr(main_module, "ProcessingPipeline", stand_in)


def run_main(monkeypatch, argv, answers):
    """Run main.main() with scripted terminal input. Returns the list of prompts shown."""
    prompts = []
    queue = list(answers)

    def fake_input(prompt=""):
        prompts.append(prompt)
        if not queue:
            raise EOFError
        return queue.pop(0)

    monkeypatch.setattr(builtins, "input", fake_input)
    monkeypatch.setattr(sys, "argv", ["main.py", *argv])
    main_module.main()
    return prompts, queue


def test_menu_phone_flow_end_to_end(make_pipeline, fast_camera, monkeypatch, capsys):  # noqa: F811
    with MJPEGServer(fps=40) as server:
        def on_frame(n):
            if n == 12:
                kill_server(server)

        real_build = make_pipeline(on_frame=on_frame)  # patches classes, returns a pipeline
        use_pipeline(monkeypatch, real_build)

        # menu: 2 (phone) -> paste URL ; after the phone vanishes: 'q' (quit)
        prompts, left = run_main(monkeypatch, ["--no-display"], ["2", server.url("/video"), "q"])

    out = capsys.readouterr().out
    assert "Select input source:" in out and "2. Phone IP Camera" in out
    assert "Connecting to phone camera..." in out
    assert "Connection successful." in out
    assert "Starting real-time detection and tracking..." in out and "Press Q to quit." in out
    assert "The phone camera connection was lost." in out
    assert real_build.tracker.frames >= 12
    assert real_build.capture is None
    assert left == []  # every scripted answer was consumed


def test_bad_url_then_failed_connection_exits_with_error(make_pipeline, fast_camera, monkeypatch, capsys):  # noqa: F811
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()

    built = []
    def _boom(cls, config_path=None):
        built.append(1)
        raise AssertionError("model must not load")
    monkeypatch.setattr(main_module, "ProcessingPipeline",
                        type("Boom", (main_module.ProcessingPipeline,), {"__new__": _boom}))

    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, [], ["2", "not a url", f"http://127.0.0.1:{port}/video", "q"])

    out = capsys.readouterr().out
    assert exc.value.code == 1
    assert "Invalid URL" in out                  # malformed input explained
    assert "refused" in out                      # unreachable/closed port explained
    assert built == []                           # model never loaded for a dead camera


def test_cli_flag_reconnect_with_new_url_without_restart(make_pipeline, fast_camera, monkeypatch, capsys, tmp_path):  # noqa: F811
    save = tmp_path / "rec" / "run.mp4"
    with MJPEGServer(fps=40) as first, MJPEGServer(fps=40) as second:
        def on_frame(n):
            if n == 12:
                kill_server(first)
            if n == 40:
                kill_server(second)

        pipeline = make_pipeline(on_frame=on_frame)
        use_pipeline(monkeypatch, pipeline)

        # URL given on the command line; after the first loss choose [N]ew URL, paste the 2nd URL; then quit
        run_main(
            monkeypatch,
            ["--ip-camera", first.url("/video"), "--no-display", "--save", str(save)],
            ["n", second.url("/video"), "q"],
        )

    out = capsys.readouterr().out
    assert out.count("Connection successful.") == 2
    assert pipeline.tracker.frames >= 40
    assert save.exists() and (tmp_path / "rec" / "run_2.mp4").exists()  # reconnect did not overwrite run 1


def test_source_url_is_detected_as_ip_camera(make_pipeline, fast_camera, monkeypatch):  # noqa: F811
    with MJPEGServer(fps=40) as server:
        pipeline = make_pipeline(on_frame=lambda n: kill_server(server) if n == 8 else None)
        use_pipeline(monkeypatch, pipeline)
        run_main(monkeypatch, ["--source", server.url("/video"), "--no-display"], ["q"])
    assert pipeline.tracker.frames >= 8


def test_menu_webcam_choice_uses_configured_webcam(make_pipeline, monkeypatch):  # noqa: F811
    class FakeVC:
        def __init__(self, src): FakeVC.src = src; self.n = 3
        def isOpened(self): return True
        def set(self, *a): return True
        def get(self, p): return 0.0
        def read(self):
            import numpy as np
            if self.n:
                self.n -= 1
                return True, np.zeros((48, 64, 3), np.uint8)
            return False, None
        def release(self): pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeVC)
    pipeline = make_pipeline()
    use_pipeline(monkeypatch, pipeline)
    run_main(monkeypatch, ["--no-display"], ["1"])
    assert FakeVC.src == 0 and pipeline.tracker.frames == 3  # (cleanup() resets processed_frames)


def test_legacy_source_arguments_unchanged(make_pipeline, monkeypatch, tmp_path):  # noqa: F811
    import numpy as np

    image = tmp_path / "a.jpg"
    cv2.imwrite(str(image), np.zeros((60, 80, 3), np.uint8))
    pipeline = make_pipeline()
    use_pipeline(monkeypatch, pipeline)
    run_main(monkeypatch, ["--source", str(image), "--no-display"], [])  # no menu, no prompts
    assert pipeline.tracker.frames == 1


def test_no_terminal_falls_back_to_webcam_without_crashing(make_pipeline, monkeypatch):  # noqa: F811
    class FakeVC:
        def __init__(self, src): pass
        def isOpened(self): return False
    monkeypatch.setattr(cv2, "VideoCapture", FakeVC)
    pipeline = make_pipeline()
    use_pipeline(monkeypatch, pipeline)
    # stdin is empty (EOF) -> menu picks webcam; the (fake) webcam can't open -> existing RuntimeError
    with pytest.raises(RuntimeError, match="Unable to open video source"):
        run_main(monkeypatch, [], [])


def test_both_source_and_ip_camera_is_rejected(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--source", "0", "--ip-camera", "http://1.2.3.4/v"])
    with pytest.raises(SystemExit) as exc:
        main_module.parse_arguments()
    assert exc.value.code == 2


def test_attempt_save_path_naming():
    assert main_module.attempt_save_path(None, 3) is None
    assert main_module.attempt_save_path("out/a.mp4", 1) == "out/a.mp4"
    assert main_module.attempt_save_path("out/a.mp4", 2).replace("\\", "/") == "out/a_2.mp4"
