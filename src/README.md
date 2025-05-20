## Installation

This project uses [Poetry](https://python-poetry.org/) tool for dependency and environment management.

### 1. Install Poetry

**On Linux, macOS, Windows (WSL)**

```bash
curl -sSL https://install.python-poetry.org | python3 -
````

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
poetry run python src/main.py
```

## Requirements

* Python >=3.9
* Poetry >=1.2



## Useful Poetry Commands

* `poetry add <package>` – Add a dependency
* `poetry update` – Update dependencies
* `poetry build` – Build the package

