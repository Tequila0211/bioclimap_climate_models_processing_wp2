"""
==============================================================================
Download Copernicus DEM at ~90m resolution (GLO-90)
==============================================================================
Source: OpenTopography — Copernicus DEM GLO-90
Resolution: ~90 meters (3 arc-seconds)
Provider: European Space Agency (ESA) / Copernicus

Requirements:
    - OpenTopography API key (free): https://opentopography.org/
    - Python packages: requests, rasterio, numpy, matplotlib, pyyaml

Usage:
    python download_copernicus_90m.py
==============================================================================
"""

import os
import sys
from pathlib import Path

import yaml
import numpy as np
import requests
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource




# ─────────────────────────────────────────────────────────────────────────────
# Configuration loader
# ─────────────────────────────────────────────────────────────────────────────
def load_config():
    """Load configuration from the YAML file in the same directory."""
    config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        print(f"ERROR: Configuration file not found: {config_path}")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Download DEM from OpenTopography REST API
# ─────────────────────────────────────────────────────────────────────────────
def download_copernicus_dem(bbox, api_key, output_path):
    """
    Download Copernicus GLO-90 DEM from OpenTopography REST API.

    Parameters
    ----------
    bbox : list
        [min_lon, min_lat, max_lon, max_lat]
    api_key : str
        OpenTopography API key.
    output_path : str or Path
        Path where the downloaded GeoTIFF will be saved temporarily.

    Returns
    -------
    str
        Path to the downloaded GeoTIFF file.
    """
    base_url = "https://portal.opentopography.org/API/globaldem"

    params = {
        "demtype": "COP90",        # Copernicus GLO-90
        "south": bbox[1],
        "north": bbox[3],
        "west": bbox[0],
        "east": bbox[2],
        "outputFormat": "GTiff",
        "API_Key": api_key,
    }

    print(f"  API endpoint: {base_url}")
    print(f"  Dataset: Copernicus GLO-90 (~90 m)")
    print(f"  Bounding box: W={bbox[0]}, S={bbox[1]}, E={bbox[2]}, N={bbox[3]}")
    print(f"  Requesting data from OpenTopography...")

    response = requests.get(base_url, params=params, stream=True, timeout=300)

    if response.status_code != 200:
        print(f"\n  ERROR: API returned status {response.status_code}")
        print(f"  Response: {response.text[:500]}")
        sys.exit(1)

    # Check that we got a valid GeoTIFF (not an error page)
    content_type = response.headers.get("Content-Type", "")
    if "html" in content_type.lower() or "text" in content_type.lower():
        print(f"\n  ERROR: API returned an error page instead of raster data.")
        print(f"  Response: {response.text[:500]}")
        sys.exit(1)

    # Write to disk
    total_bytes = 0
    with open(output_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)

    print(f"  Downloaded: {total_bytes / 1024:.1f} KB")

    return str(output_path)


# ─────────────────────────────────────────────────────────────────────────────
# Read DEM raster
# ─────────────────────────────────────────────────────────────────────────────
def read_dem(filepath):
    """
    Read a DEM GeoTIFF and return its data and profile.

    Parameters
    ----------
    filepath : str
        Path to the GeoTIFF file.

    Returns
    -------
    tuple
        (data: np.ndarray, profile: dict)
    """
    with rasterio.open(filepath) as src:
        data = src.read()
        profile = src.profile.copy()
    return data, profile


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────
def visualize_dem(dem_data, profile, roi_name="ROI"):
    """
    Generate an elevation map and hillshade visualization.

    Parameters
    ----------
    dem_data : np.ndarray
        DEM raster data (bands, rows, cols).
    profile : dict
        Rasterio profile with transform info.
    roi_name : str
        Name of the region for the plot title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    data = dem_data[0].astype(float)

    # Mask nodata
    nodata = profile.get("nodata", None)
    if nodata is not None:
        data = np.ma.masked_equal(data, nodata)
    data = np.ma.masked_where(data <= -9999, data)

    transform = profile["transform"]
    extent = [
        transform.c,
        transform.c + transform.a * data.shape[1],
        transform.f + transform.e * data.shape[0],
        transform.f,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle(
        f"Copernicus DEM GLO-90 — ~90 m — {roi_name}",
        fontsize=16, fontweight="bold", y=0.98,
    )

    # ── Panel 1: Elevation ──
    im = axes[0].imshow(data, cmap="terrain", extent=extent, aspect="auto")
    axes[0].set_title("Elevation", fontsize=13)
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    cbar = plt.colorbar(im, ax=axes[0], shrink=0.8, pad=0.02)
    cbar.set_label("Elevation (m)")

    # ── Panel 2: Hillshade ──
    ls = LightSource(azdeg=315, altdeg=45)
    if np.ma.is_masked(data):
        filled = data.filled(np.nanmin(data))
    else:
        filled = data
    hillshade = ls.hillshade(filled, vert_exag=2)
    axes[1].imshow(hillshade, cmap="gray", extent=extent, aspect="auto")
    axes[1].set_title("Hillshade", fontsize=13)
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.5)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Main workflow
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  Copernicus DEM Download — ~90 m resolution (GLO-90)")
    print("  Source: OpenTopography / ESA Copernicus")
    print("=" * 70)

    # 1. Load configuration
    config = load_config()
    roi = config["roi"]
    bbox = [roi["min_lon"], roi["min_lat"], roi["max_lon"], roi["max_lat"]]
    roi_name = roi.get("name", "ROI")

    api_key = config["credentials"]["opentopography"]["api_key"]

    if api_key == "YOUR_OPENTOPOGRAPHY_API_KEY":
        print("\nERROR: Please set your OpenTopography API key in config.yaml")
        print("Register free at: https://opentopography.org/")
        print("Get your key from: My Account > Request API Key")
        sys.exit(1)

    out_cfg = config["output"]
    output_dir = Path(__file__).parent / out_cfg.get("directory", "output")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_filename = out_cfg.get("copernicus_filename", "copernicus_dem_90m.tif")
    output_path = output_dir / output_filename

    # Use a temporary path for download, final save only after approval
    temp_path = output_dir / "_temp_copernicus_dem.tif"

    # 2. Download DEM
    print("\n[1/3] Downloading Copernicus DEM GLO-90...")
    download_copernicus_dem(bbox, api_key, temp_path)

    # 3. Read and visualize
    print("\n[2/3] Reading raster and generating visualization...")
    dem_data, dem_profile = read_dem(str(temp_path))
    print(f"  Raster size: {dem_data.shape[2]} x {dem_data.shape[1]} pixels")
    print(f"  CRS: {dem_profile.get('crs', 'N/A')}")

    fig = visualize_dem(dem_data, dem_profile, roi_name)

    # 4. Approval gate
    print("\n[3/3] Review the visualization.")
    response = input("  Approve and save the DEM raster? (yes/no): ").strip().lower()

    if response in ("yes", "y", "si", "sí"):
        # Rename temp file to final output
        if output_path.exists():
            output_path.unlink()
        temp_path.rename(output_path)
        print(f"\n  ✓ DEM saved to: {output_path}")
    else:
        # Remove temp file
        if temp_path.exists():
            temp_path.unlink()
        print("\n  ✗ Process cancelled — DEM was NOT saved.")

    plt.close("all")
    print("\nDone.")


if __name__ == "__main__":
    main()
