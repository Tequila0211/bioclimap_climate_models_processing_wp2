import os
import glob
import yaml
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Rectangle

def load_config(config_path="config.yaml"):
    """Loads and parses the YAML configuration file."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(script_dir, config_path)
    with open(full_path, 'r') as file:
        return yaml.safe_load(file)

def verify_and_plot():
    """
    Verifies the cropped NetCDF files by plotting the first timestep 
    of the first file and overlaying the target bounding box.
    """
    print("--- NetCDF Verification Script ---")
    config = load_config()
    output_dir = config['paths']['output_directory']
    target = config['target_region']
    
    # Find cropped files
    nc_files = glob.glob(os.path.join(output_dir, '*.nc'))
    if not nc_files:
        print(f"No cropped .nc files found in {output_dir}. Please run crop_nc_files.py first.")
        return
        
    first_file = nc_files[0]
    print(f"Verifying using file: {os.path.basename(first_file)}")
    
    # Open the dataset (load only what's needed)
    ds = xr.open_dataset(first_file)
    
    # Identify variables
    lat_2d_var = config['variable_names']['lat_2d']
    lon_2d_var = config['variable_names']['lon_2d']
    
    # We don't know the exact data variable name (like 'tas', 'pr'), 
    # so we find the first variable that has the same dimensions as the data
    # (i.e., depends on time, lat, lon)
    data_vars = [var for var in ds.data_vars if 'time' in ds[var].dims and ds[var].ndim >= 3]
    if not data_vars:
        print("Could not find a valid 3D+ data variable to plot.")
        return
        
    plot_var = data_vars[0]
    print(f"Plotting variable: {plot_var}")
    
    # Select the first time step
    ds_first_timestep = ds.isel(time=0)
    
    # Extract coordinates and data for plotting
    lat = ds_first_timestep[lat_2d_var].values
    lon = ds_first_timestep[lon_2d_var].values
    data = ds_first_timestep[plot_var].values
    
    # If the data is 2D (time, lat, lon), we are good. 
    # If it has height/level (time, height, lat, lon), select the first level.
    if data.ndim == 3: # e.g. (height, lat, lon) after time is sliced
        data = data[0, :, :]
        print("Data had an extra dimension (e.g., height/level). Selecting the first index.")

    # --- Plotting ---
    fig = plt.figure(figsize=(10, 8))
    
    # Use PlateCarree projection (standard lat/lon) for the map
    ax = plt.axes(projection=ccrs.PlateCarree())
    
    # Add map features
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5)
    ax.add_feature(cfeature.OCEAN, facecolor='lightcyan', alpha=0.3)
    
    # Plot the gridded data. 
    # pcolormesh is used because it handles irregular grids (like rotated CORDEX) well.
    try:
        mesh = ax.pcolormesh(lon, lat, data, transform=ccrs.PlateCarree(), cmap='viridis', shading='auto')
        plt.colorbar(mesh, ax=ax, orientation='horizontal', pad=0.05, label=f"{plot_var} values")
    except Exception as e:
        print(f"Warning: Could not plot using pcolormesh (might be due to coordinate shapes). Error: {e}")
        # Fallback for strict 1D coordinates
        ds_first_timestep[plot_var].plot(ax=ax, transform=ccrs.PlateCarree(), cmap='viridis', add_colorbar=True)
    
    # Draw the target bounding box from the config
    # This proves that the cropped area encompasses our target area
    rect = Rectangle(
        (target['lon_min'], target['lat_min']), 
        target['lon_max'] - target['lon_min'], 
        target['lat_max'] - target['lat_min'],
        linewidth=2, edgecolor='red', facecolor='none', 
        transform=ccrs.PlateCarree(),
        label='Target YAML Region'
    )
    ax.add_patch(rect)
    
    # Add a title with the date
    time_str = str(ds_first_timestep.time.values)[:16] # e.g., '2020-01-01T00:00'
    plt.title(f"Verification Plot: {os.path.basename(first_file)}\nFirst Timestep: {time_str}")
    plt.legend(loc='upper right')
    
    # Save the plot
    plot_path = os.path.join(output_dir, "verification_plot.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nSuccess! Verification plot saved to: {plot_path}")
    print("Please review this image to ensure the spatial extent is correct.")
    
    ds.close()

if __name__ == "__main__":
    verify_and_plot()
