import fsspec
# import polars as pl

class FileManager:
    def __init__(self, url, extension):
        self.url = url
        self.extension = extension if extension.startswith('.') else f".{extension}"

    def __repr__(self):
        return f"<FileManager url={self.url}, extension={self.extension}>"

    def list_files(self):
        fs = fsspec.filesystem("http")
        try:
            files = fs.ls(self.url)
        except Exception as e:
            raise RuntimeError(f"Could not access URL '{self.url}': {e}")

        # filtering by file extension
        csv_files = [
            f"{file['name'].split('/')[-1]}"
            for file in files
            if file['name'].endswith(self.extension)
        ]
        return csv_files

    def count_files(self):
        return len(self.list_files())