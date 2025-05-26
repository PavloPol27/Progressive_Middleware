from pydantic import BaseModel
from pathlib import Path


class ProgressiveMiddlewareConfig(BaseModel):
    """
    Configuration model for ProgressiveMiddleware.

    This class validates and stores configuration parameters
    required by the middleware system, such as the base URL
    of remote CSV data and the local cache directory name.

    Attributes:
        base_url (str): The base URL where remote CSV files are hosted.
        shuffle_cache (str): The name of the local directory used to cache
            shuffled data chunks. Defaults to 'shuffled_cache'.
    """
    base_url: str
    shuffle_cache: str = "shuffled_cache"

    @property
    def shuffle_cache_path(self) -> Path:
        """
        Returns the absolute path to the shuffled cache directory.

        This combines the script's directory with the `shuffle_cache` folder name.

        Returns:
            Path: Full path to the shuffled cache directory.
        """
        return Path(__file__).resolve().parent / self.shuffle_cache