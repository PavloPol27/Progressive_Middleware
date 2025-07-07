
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

### 2. Clone and install dependencies

```bash
git clone https://gitlab.lisn.upsaclay.fr/fekete/progressive-middleware.git
cd progressive-middleware
poetry install
```

### 3. Run the code

```bash
cd src
poetry run python main.py
```

## Requirements

* Python >= 3.9
* Poetry >= 1.2

## Useful Poetry Commands

* `poetry add <package>` – Add a dependency
* `poetry update` – Update dependencies
* `poetry build` – Build the package

``m̀ermaid
sequenceDiagram
    Alice->>+John: Hello John, how are you?
    Alice->>+John: John, can you hear me?
    John-->>-Alice: Hi Alice, I can hear you!
    John-->>-Alice: I feel great!
```
