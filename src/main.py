import asyncio
from progressive_middleware_config import ProgressiveMiddlewareConfig
from progressive_middleware import ProgressiveMiddleware

async def receive_chunks(queue: asyncio.Queue) -> None:
    """
    Consumes shuffled chunks from the queue.
    """
    chunk_id = 1
    while True:
        chunk = await queue.get()
        if chunk is None:
            print("Consumer received termination signal.")
            break
        print(f"Consumer got chunk: {chunk_id}, rows={len(chunk)}")
        chunk_id += 1

async def main():
    url = "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-11.csv.bz2"

    # Initialize config and middleware
    config = ProgressiveMiddlewareConfig(base_url=url)
    middleware = ProgressiveMiddleware(config)

    # Create a queue with limited size (RAM control)
    queue = asyncio.Queue(maxsize=5)

    # Launch producer (streaming and shuffling) and consumer (processing)
    producer = asyncio.create_task(middleware.stream_chunks_async(queue))
    consumer = asyncio.create_task(receive_chunks(queue))

    await asyncio.gather(producer, consumer)

if __name__ == "__main__":
    asyncio.run(main())