import fsspec
import asyncio
import random
import time

class FileManager:
    def __init__(
            self,
            base_url,
            target_protocol='http',
            cache_storage_path = '../../../Data'
        ):
        self.base_url = base_url
        self.fs = fsspec.filesystem(
            "simplecache",
            target_protocol="http",
            cache_storage=cache_storage_path
        )

    def __repr__(self):
        return f"<FileManager url={self.base_url}, file_system={self.fs}>"

    def list_files(self, pattern):
        full_pattern_url = f"{self.base_url}{pattern}"
        return self.fs.glob(full_pattern_url)
    
    def download_files_sync(self, files):
        print("\nSynchronous download")
        start = time.perf_counter()
        for path in files:
            with self.fs.open(path, "rb") as f:
                _ = f.read()
                print(f"Downloaded (sync): {path.split('/')[-1]}")
        end = time.perf_counter()
        print(f"\nTotal sync download time: {end - start:.2f} seconds")

    async def _fetch_file_async(self, path):
        async_fs = fsspec.filesystem("http", asynchronous=True)
        session = await async_fs.set_session()
        out = await async_fs._cat([path])
        print(f"Downloaded (async): {path.split('/')[-1]}")
        await session.close()

    async def download_files_async(self, files, batch_size=2):
        print("\nAsynchronous download (batched)")
        start = time.perf_counter()
        batches = [files[i:i + batch_size] for i in range(0, len(files), batch_size)]
        print(batches)
        for batch in batches:
            await asyncio.gather(*(self._fetch_file_async(f) for f in batch))
        end = time.perf_counter()
        print(f"\nTotal async download time: {end - start:.2f} seconds")