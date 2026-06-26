from __future__ import annotations

import uvicorn

from .config import load_config


def main() -> None:
    config = load_config()
    server = config.section("server")
    uvicorn.run(
        "ltxstudio.main:app",
        host=str(server.get("host", "0.0.0.0")),
        port=int(server.get("port", 7860)),
        reload=False,
    )


if __name__ == "__main__":
    main()
