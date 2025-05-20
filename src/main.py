from file_manager import FileManager
import random
import asyncio

url = "https://www.aviz.fr/nyc-taxi/"
pattern="green_tripdata_2016-1*.csv.bz2"

fm = FileManager(url)

csv_files = fm.list_files(pattern)
print(f"Found {len(csv_files)} files")

# Pick 10 random files
selected_files = random.sample(csv_files, 2)
print("Selected files:")
for f in selected_files:
    print(f)

# # Sync download
# fm.download_files_sync(selected_files)

# Async download
asyncio.run(fm.download_files_async(selected_files, batch_size=5))


