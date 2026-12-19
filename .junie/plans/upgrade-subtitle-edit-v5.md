---
sessionId: session-261218-064350-vw7o
---

# Requirements

### Overview & Goals
Upgrade Subtitle-Edit from version 4.0.12 (Mono-based) to the latest major version 5.x (Native .NET/Avalonia). The primary goal is to modernize the subtitle processing pipeline and eliminate high-overhead dependencies like the Mono runtime and the dummy X server previously required for headless operation.

### Scope
- **In Scope**:
    - Replacing the Mono-based Subtitle-Edit installation with the native Linux x64 build.
    - Removing Mono, GTK2, and Xorg dummy server from the Docker image.
    - Porting custom subtitle formatting and OCR settings from XML to the new JSON format.
    - Updating the CLI wrapper and Python integration to use the `seconv` tool.
- **Out of Scope**:
    - Changing the OCR engine (retaining Tesseract).
    - Modifying the profanity filtering logic or other downstream subtitle processing.

# Technical Design

### Current Implementation
The project uses Subtitle-Edit 4.0.12, a .NET Framework application running under **Mono**. Because version 4.x has internal GUI dependencies even when running in command-line mode, the system maintains a **dummy X server** (Xorg) and sets `DISPLAY=:0`. A bash wrapper (`subtitle-edit`) translates calls to `mono SubtitleEdit.exe` with `/convert` flags.

### Key Decisions
- **Switch to `seconv`**: We will use the new dedicated headless CLI tool (`seconv`) introduced in version 5. This tool is purpose-built for automation and completely avoids Avalonia/GUI library overhead.
- **Manual Settings Port**: Since version 5 favors JSON for configuration and introduces new settings, we will manually port the production-verified rules from `SubtitleEdit-Settings.xml` to a new `SubtitleEdit-Settings.json` to ensure continuity in subtitle quality.
- **Remove Xorg/Mono**: These will be purged to reduce the Docker image size and complexity, as they are no longer required by the native v5 binary.

### Proposed Changes
- **Deployment**:
    - Update `Dockerfile` to fetch the `SubtitleEdit-Linux-x64.tar.gz` release.
    - Cleanup `apt` packages and `systemctl` services related to Mono and Xorg.
- **Integration**:
    - Update the `/usr/local/bin/subtitle-edit` wrapper script to call `seconv` with the equivalent v5 flags.
    - Update `SubtitleEditProcInvoker` in `dvrprocess/common/tools.py` to expect version `5.x`.
- **Configuration**:
    - Define a new `SubtitleEdit-Settings.json` with existing limits:
        - `SubtitleLineMaximumLength`: 43
        - `SubtitleMaximumCharactersPerSeconds`: 25
        - `SubtitleOptimalCharactersPerSeconds`: 15
        - `DialogStyle`: DashBothLinesWithSpace
        - `OcrEngine`: Tesseract

### Architecture Diagram
```mermaid
graph TD
    subgraph "Legacy (v4.0.12)"
        M[Mono Runtime]
        X[Xorg Dummy Server]
        W4[subtitle-edit wrapper]
        SE4[SubtitleEdit.exe]
        M --> SE4
        X -.-> SE4
        W4 --> M
    end

    subgraph "New (v5.x)"
        S5[seconv binary]
        W5[subtitle-edit wrapper]
        JSON[Settings.json]
        W5 --> S5
        S5 -.-> JSON
    end

    Python[Python Tools] --> W4
    Python --> W5
```

# Testing

### Validation Approach
Verification will focus on ensuring that OCR quality remains consistent and that the headless environment functions without GUI dependencies.

### Key Scenarios
- **OCR Accuracy**: Run `dvrprocess/test_subtitleedit.py` to verify that DVD (VobSub) and Blu-ray (PGS) fixtures are correctly converted to SRT with a high dictionary match percentage.
- **Headless Execution**: Confirm that `seconv` runs successfully in the Docker container without an active X server or `DISPLAY` environment variable.
- **Flag Compatibility**: Verify that common errors are fixed and lines are balanced according to the ported settings.

### Test Changes
- **`dvrprocess/test_subtitleedit.py`**: No changes needed to the test logic, as it interacts with the `subtitle-edit` wrapper which will be updated transparently.
- **Healthcheck**: Update `healthcheck.sh` to remove the `pgrep Xorg` check, ensuring it passes in the new slim environment.

# Delivery Steps

### ✓ Step 1: Upgrade Subtitle-Edit binary and remove legacy dependencies
Subtitle-Edit 5.x is installed in the Docker image, and all Mono/Xorg legacy dependencies are removed.

- Update `Dockerfile` to download and extract the native Linux `SubtitleEdit` and `seconv` binaries (v5.x).
- Remove `mono-runtime`, `mono-devel`, `xserver-xorg-video-dummy`, and `libgtk2.0-0` from the `apt-get install` list.
- Remove Xorg-related service configurations (`xorg-dummy.service`, `xorg-dummy.conf`) and environment variables (`DISPLAY=:0`).
- Update `healthcheck.sh` to remove the dependency on a running `Xorg` process.

### ✓ Step 2: Migrate settings and update CLI integration
The system uses the new `seconv` tool with ported configuration, and the Python integration is updated.

- Create `SubtitleEdit-Settings.json` by porting key values from `SubtitleEdit-Settings.xml` (e.g., `SubtitleLineMaximumLength: 43`, `SubtitleMaximumCharactersPerSeconds: 25`, and Tesseract OCR engine settings).
- Update the `subtitle-edit` wrapper script to invoke `seconv` with POSIX-style flags (`--input`, `--output-format subrip`, `--fix-common-errors`, etc.).
- Update `dvrprocess/common/tools.py` to target version `5.` and verify that progress parsing (regex matching `%`) still works with `seconv` output.
- Delete the legacy `SubtitleEdit-Settings.xml` and Xorg configuration files.