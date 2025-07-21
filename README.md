
---

## Installation

This project uses [Poetry](https://python-poetry.org/) tool for dependency and environment management.

### 1. Install Poetry

**On Linux, macOS, Windows (WSL)**

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

After installation, make sure `poetry` is in your `PATH`. On Linux/macOS, add the following to your shell configuration file (e.g., `~/.bashrc`, `~/.zshrc`):

```bash
export PATH="$HOME/.local/bin:$PATH"
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc  # or ~/.zshrc
```

Then reload your shell:

```bash
source ~/.bashrc   # or source ~/.zshrc
```

Verify installation:

```bash
poetry --version
```

**On Windows (PowerShell):**

```powershell
(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -
```

> After installation, you may need to restart your terminal or add Poetry to your PATH:
> `C:\Users\<YourUsername>\AppData\Roaming\Python\Scripts`

### 2. Clone, change branch, and install dependencies

```bash
git clone https://gitlab.lisn.upsaclay.fr/fekete/progressive-middleware.git
cd progressive-middleware
git checkout multiple_files
poetry install
```

### 3. Run the code
You have to open two terminals for that.

In the first one, execute the following commands to run the application:

```bash
cd src/app
poetry run python main.py
```

The second terminal is responsible for making the request from the client side:

```bash
curl -X POST "http://127.0.0.1:8000/stream" \
    -H "Content-Type: application/json" \
    -d '{"url": "https://www.aviz.fr/nyc-taxi/green_tripdata*.csv.bz2", "seed": 42}' \
    --output streamed.arrow
``` 

