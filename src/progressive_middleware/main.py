import asyncio
import logging

import uvicorn
from fastapi import FastAPI

from progressive_middleware.api.stream import router as stream_router

logging.basicConfig(level=logging.INFO)

app = FastAPI()  # defining FastAPI application
app.include_router(stream_router)  # adding /stream router to the application


async def _main():
    """
    Boots the Uvicorn server on the asyncio event loop.
    """
    config = uvicorn.Config(
        app=app,
        host="0.0.0.0",
        port=8000,
        loop="asyncio",
        log_level="info",
    )
    server = uvicorn.Server(config)
    await server.serve()


def main():
    asyncio.run(_main())


if __name__ == "__main__":
    main()

# to launch the app you have to be in the progressive-middleware directory
# and run the following command:

# python -m progressive_middleware.main


# to make a request
# curl -X POST "http://127.0.0.1:8000/stream" \
# -H "Content-Type: application/json" \
# -d '{
#       "url": "https://www.aviz.fr/nyc-taxi/green_tripdata*.csv.bz2",
#       "seed": 42
#     }' \
# --output streamed.arrow
# or
# $body = \
# @{ url = "https://www.aviz.fr/nyc-taxi/green_tripdata*.csv.bz2", seed = 42 }\
# | ConvertTo-Json
# Invoke-WebRequest -Uri "http://127.0.0.1:8000/stream" `
#     -Method POST `
#     -ContentType "application/json" `
#     -Body $body `
#     -OutFile "streamed.arrow"
