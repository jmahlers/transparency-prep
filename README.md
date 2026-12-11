# Transparency Prep

Prepare images for wafer transparency masks with the measured print correction.

## Download

Open the [latest release](https://github.com/jmahlers/transparency-prep/releases/latest)
and choose the file for your computer. Python is bundled with both downloads.

- **Windows (x64)** — Download and run `TransparencyPrep.exe`.
- **Mac (Apple silicon)** — Unzip `TransparencyPrep-mac.zip` and open
  `TransparencyPrep.app`. This build is not notarized by Apple.

Choose an image folder, adjust individual images using the color preview, and
select **Export**. Simple mode uses the measured Linearize curve. Advanced mode
shows the print settings.

## Build for Windows

From any computer, open [Build Windows exe](https://github.com/jmahlers/transparency-prep/actions/workflows/build-windows.yml)
in GitHub Actions. The workflow builds on Windows after pushes to `main`.
Repository maintainers can also run it manually. The executable is available
in the completed run's **TransparencyPrep-windows** artifact.
