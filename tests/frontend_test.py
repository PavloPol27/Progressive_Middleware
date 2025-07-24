import requests
import pyarrow as pa
headers = {"Content-Type": "application/json"}
data_ = '{"url": "https://www.aviz.fr/nyc-taxi/green_tripdata*.csv.bz2", "seed": 42}'
req = requests.post("http://127.0.0.1:8000/stream",
                    stream=True,
                    headers=headers,
                    data=data_,
                    )
buf = req.raw
counter = 0
while True:
    print("ITER:", counter, ", bytes read before:", buf.tell())
    print("==============")
    try:
        with pa.ipc.open_stream(buf) as reader:
            #schema = reader.schema
            #print(schema)
            batches = [b for b in reader]
            if not len(batches):
                print("There are no batches here! ")
                continue
            if len(batches) > 1:
                print("Read more batches here! ", len(batches))
            print(batches[0])
        counter += 1
    except pa.lib.ArrowInvalid:  # Tried reading schema message, was null or length 0
        break
print("bytes read finally:", buf.tell())