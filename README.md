
# Progressive Middleware

## Installation

This project uses [Hatch](https://hatch.pypa.io/) for Python packaging, dependency management, and script execution.

---

### 1. Install Hatch

**On all platforms (Linux/macOS/Windows):**

```bash
pip install hatch
```

---

### 2. Clone the repository

```bash
git clone https://gitlab.lisn.upsaclay.fr/fekete/progressive-middleware.git
cd progressive-middleware
```

---

### 3. Create the development environment and install dependencies

```bash
hatch shell
```

> This will create a virtual environment automatically and install all dependencies listed in `pyproject.toml`.

---

## Running the Application

### Production mode

Be sure that the virtual environment is activated. If not, use:

```bash
hatch shell
```

Then, the following command runs the custom startup logic defined in `main.py` using `uvicorn.Server`:

```bash
hatch run stream-middleware
```

---

### Development mode (with hot reload)

Runs the app using `uvicorn` with `--reload` for live updates when source code changes:

```bash
hatch run dev:dev-server
```

---

