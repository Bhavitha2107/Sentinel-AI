
import sys
import uvicorn

SERVICES = {
    "motion": ("motion_api:app", 8001),
    "audio": ("backend.main:app", 8002),
    "emotion": ("backend.main:app", 8003),
    "history": ("history_api:app", 8004),
}

if __name__ == "__main__":

    if len(sys.argv) < 2 or sys.argv[1] not in SERVICES:
        raise SystemExit(
            "Usage: sentinel_backend.exe "
            "[motion|audio|emotion|history]"
        )

    service, port = SERVICES[sys.argv[1]]

    uvicorn.run(
        service,
        host="127.0.0.1",
        port=port,
        workers=1,
        log_config=None,
        access_log=False,
    )
