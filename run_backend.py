"""Start the web API:  python run_backend.py   (the desktop CLI, src/main.py, is unchanged)."""
import uvicorn

if __name__ == "__main__":
    # One worker only: the single YOLO model + pipeline lives inside this process.
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, log_level="info")
