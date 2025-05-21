import asyncio
from file_manager import FileManager

async def receive_chunks(queue):
    chunk_id = 1
    while True:
        chunk = await queue.get()
        if chunk is None:
            break
        print("Consumer got chunk:", chunk_id)
        chunk_id += 1

async def main():
    url = "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-11.csv.bz2"
    fm = FileManager(url)

    queue = asyncio.Queue(maxsize=5)  # RAM limit
    producer = asyncio.create_task(fm._stream_chunks_async(queue))
    consumer = asyncio.create_task(receive_chunks(queue))

    await asyncio.gather(producer, consumer)

asyncio.run(main())