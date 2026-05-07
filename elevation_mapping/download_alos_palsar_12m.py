"""
==============================================================================
Download ALOS PALSAR DEM at 12.5m resolution
==============================================================================
Source: Alaska Satellite Facility (ASF) - NASA
Product: ALOS PALSAR Radiometric Terrain Corrected (RTC) Hi-Res
Resolution: 12.5 meters

Requirements:
    - NASA Earthdata account (free): https://urs.earthdata.nasa.gov/
    - Python packages: asf_search, rasterio, numpy, matplotlib, shapely, pyyaml

Usage:
    python download_alos_palsar_12m.py
==============================================================================
"""

import os
import sys
import glob
import shutil
import zipfile
from pathlib import Path

import yaml
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.mask import mask
from rasterio.enums import Resampling
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from shapely.geometry import box

try:
    import asf_search as asf
except ImportError:
    print("ERROR: 'asf_search' package not installed.")
    print("Install it with: pip install asf_search")
    sys.exit(1)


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
# Search ALOS PALSAR products on ASF
# ─────────────────────────────────────────────────────────────────────────────
def search_alos_products(bbox):
    """
    Search for ALOS PALSAR RTC Hi-Res products covering the ROI.

    Parameters
    ----------
    bbox : list
        [min_lon, min_lat, max_lon, max_lat]

    Returns
    -------
    ASFSearchResults
        Search results from ASF.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    wkt_polygon = (
        f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, "
        f"{max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"
    )

    print(f"  Bounding box: {bbox}")
    print(f"  Searching ASF for ALOS PALSAR RTC_HI_RES products...")

    results = asf.search(
        platform=asf.PLATFORM.ALOS,
        processingLevel="RTC_HI_RES",
        intersectsWith=wkt_polygon,
        maxResults=100,
    )

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Download and extract DEM layers
# ─────────────────────────────────────────────────────────────────────────────
def download_and_extract_dems(results, download_dir, username, password):
    """
    Download ALOS PALSAR RTC products and extract only the DEM files.

    Parameters
    ----------
    results : ASFSearchResults
        Products to download.
    download_dir : str
        Temporary directory for downloads.
    username : str
        Earthdata username.
    password : str
        Earthdata password.

    Returns
    -------
    list[str]
        Paths to extracted DEM GeoTIFF files.
    """
    # Authenticate with Earthdata
    session = asf.ASFSession()
    session.auth_with_creds(username, password)

    dem_files = []
    total = len(results)

    for i, product in enumerate(results, 1):
        file_id = product.properties.get("fileID", "unknown")
        print(f"  [{i}/{total}] Downloading: {file_id}")

        try:
            product.download(path=download_dir, session=session)
        except Exception as e:
            print(f"    WARNING: Failed to download {file_id}: {e}")
            continue

        # Find and extract DEM files from downloaded zip archives
        for zip_path in glob.glob(os.path.join(download_dir, "*.zip")):
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    dem_entries = [
                        name for name in zf.namelist()
                        if name.lower().endswith("_dem.tif")
                    ]
                    for entry in dem_entries:
                        zf.extract(entry, download_dir)
                        extracted_path = os.path.join(download_dir, entry)
                        dem_files.append(extracted_path)
                        print(f"    Extracted DEM: {os.path.basename(entry)}")
            except zipfile.BadZipFile:
                print(f"    WARNING: Corrupt zip file: {zip_path}")
            finally:
                # Remove zip to save disk space
                if os.path.exists(zip_path):
                    os.remove(zip_path)

    return dem_files


# ─────────────────────────────────────────────────────────────────────────────
# Mosaic and clip DEM to ROI
# ─────────────────────────────────────────────────────────────────────────────
def mosaic_and_clip_dem(dem_files, bbox):
    """
    Mosaic multiple DEM tiles and clip to the region of interest.

    Parameters
    ----------
    dem_files : list[str]
        Paths to DEM GeoTIFF files.
    bbox : list
        [min_lon, min_lat, max_lon, max_lat]

    Returns
    -------
    tuple
        (clipped_data: np.ndarray, profile: dict)
    """
    if not dem_files:
        raise ValueError("No DEM files available for processing.")

    print(f"  Processing {len(dem_files)} DEM file(s)...")

    # Open all DEM sources
    src_datasets = [rasterio.open(f) for f in dem_files]

    try:
        if len(src_datasets) == 1:
            mosaic_data = src_datasets[0].read()
            mosaic_transform = src_datasets[0].transform
            profile = src_datasets[0].profile.copy()
        else:
            mosaic_data, mosaic_transform = merge(src_datasets)
            profile = src_datasets[0].profile.copy()
            profile.update({
                "height": mosaic_data.shape[1],
                "width": mosaic_data.shape[2],
                "transform": mosaic_transform,
            })
    finally:
        for src in src_datasets:
            src.close()

    # Clip to ROI bounding box
    min_lon, min_lat, max_lon, max_lat = bbox
    roi_geometry = [box(min_lon, min_lat, max_lon, max_lat).__geo_interface__]

    temp_mosaic_path = os.path.join(
        os.path.dirname(dem_files[0]), "_temp_mosaic.tif"
    )

    with rasterio.open(temp_mosaic_path, "w", **profile) as dst:
        dst.write(mosaic_data)

    with rasterio.open(temp_mosaic_path) as src:
        clipped_data, clipped_transform = mask(src, roi_geometry, crop=True)
        clipped_profile = src.profile.copy()
        clipped_profile.update({
            "height": clipped_data.shape[1],
            "width": clipped_data.shape[2],
            "transform": clipped_transform,
        })

    os.remove(temp_mosaic_path)

    return clipped_data, clipped_profile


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
    # Mask nodata values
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
        f"ALOS PALSAR DEM — 12.5 m — {roi_name}",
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
    print("  ALOS PALSAR DEM Download — 12.5 m resolution")
    print("  Source: Alaska Satellite Facility (ASF)")
    print("=" * 70)

    # 1. Load configuration
    config = load_config()
    roi = config["roi"]
    bbox = [roi["min_lon"], roi["min_lat"], roi["max_lon"], roi["max_lat"]]
    roi_name = roi.get("name", "ROI")

    creds = config["credentials"]["earthdata"]
    username = creds["username"]
    password = creds["password"]

    if username == "YOUR_EARTHDATA_USERNAME":
        print("\nERROR: Please set your NASA Earthdata credentials in config.yaml")
        print("Register free at: https://urs.earthdata.nasa.gov/")
        sys.exit(1)

    out_cfg = config["output"]
    output_dir = Path(__file__).parent / out_cfg.get("directory", "output")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_filename = out_cfg.get("alos_filename", "alos_palsar_dem_12m.tif")

    download_dir = output_dir / "alos_temp"
    download_dir.mkdir(parents=True, exist_ok=True)

    # 2. Search for ALOS PALSAR products
    print("\n[1/5] Searching for ALOS PALSAR products...")
    results = search_alos_products(bbox)
    print(f"  Found {len(results)} product(s).")

    if len(results) == 0:
        print("\n  No ALOS PALSAR RTC_HI_RES products found for this ROI.")
        print("  Try expanding the bounding box in config.yaml.")
        shutil.rmtree(download_dir, ignore_errors=True)
        sys.exit(1)

    # 3. Download and extract DEM layers
    print("\n[2/5] Downloading products and extracting DEMs...")
    dem_files = download_and_extract_dems(
        results, str(download_dir), username, password
    )

    if not dem_files:
        print("\n  ERROR: No DEM files could be extracted.")
        shutil.rmtree(download_dir, ignore_errors=True)
        sys.exit(1)

    print(f"  Extracted {len(dem_files)} DEM file(s).")

    # 4. Mosaic and clip
    print("\n[3/5] Mosaicking and clipping to ROI...")
    dem_data, dem_profile = mosaic_and_clip_dem(dem_files, bbox)
    print(f"  Output raster size: {dem_data.shape[2]} x {dem_data.shape[1]} pixels")

    # 5. Visualize
    print("\n[4/5] Generating visualization...")
    fig = visualize_dem(dem_data, dem_profile, roi_name)

    # 6. Approval gate
    print("\n[5/5] Review the visualization.")
    response = input("  Approve and save the DEM raster? (yes/no): ").strip().lower()

    if response in ("yes", "y", "si", "sí"):
        output_path = output_dir / output_filename
        with rasterio.open(str(output_path), "w", **dem_profile) as dst:
            dst.write(dem_data)
        print(f"\n  ✓ DEM saved to: {output_path}")
    else:
        print("\n  ✗ Process cancelled — DEM was NOT saved.")

    # Cleanup temporary files
    shutil.rmtree(download_dir, ignore_errors=True)
    plt.close("all")
    print("\nDone.")


if __name__ == "__main__":
    main()
