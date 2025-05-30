from fastapi import FastAPI
from src.app.api import stream

app = FastAPI() # defining FastAPI application
app.include_router(stream.router) # adding /stream router to the application

# to launch the app
# uvicorn src.app.main:app --reload


# to make a request
#curl -X POST "http://127.0.0.1:8000/stream" \
#      -H "Content-Type: application/json" \
#      -d '{"url": "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-11.csv.bz2", "seed": 42}' \
#      --output streamed.arrow
#or
#$body = @{ url = "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-11.csv.bz2", seed = 42 } | ConvertTo-Json
#Invoke-WebRequest -Uri "http://127.0.0.1:8000/stream" `
#     -Method POST `
#     -ContentType "application/json" `
#     -Body $body `
#     -OutFile "streamed.arrow"