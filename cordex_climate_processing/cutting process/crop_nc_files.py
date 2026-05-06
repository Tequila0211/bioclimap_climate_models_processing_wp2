import os
import yaml
import glob
import xarray as xr
import dask
import time

def load_config(config_path="config.yaml"):
    """
    Loads and parses the YAML configuration file.
    
    Args:
        config_path (str): Path to the config.yaml file.
        
    Returns:
        dict: Parsed configuration dictionary.
    """
    # Ensure it looks for config.yaml in the same folder as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(script_dir, config_path)
    
    with open(full_path, 'r') as file:
        return yaml.safe_load(file)

def get_crop_boundaries_rotated(ds, config):
    """
    Finds the rotated latitude/longitude bounding indices that encompass 
    a target standard Lat/Lon bounding box.
    
    Args:
        ds (xarray.Dataset): The opened dataset.
        config (dict): The configuration dictionary.
        
    Returns:
        dict: A dictionary of slices for the rotated dimensions.
    """
    # Extract variable names and bounds from config
    lat_2d_var = config['variable_names']['lat_2d']
    lon_2d_var = config['variable_names']['lon_2d']
    rlat_var = config['variable_names']['rotated_lat']
    rlon_var = config['variable_names']['rotated_lon']
    
    target = config['target_region']
    lat_min, lat_max = target['lat_min'], target['lat_max']
    lon_min, lon_max = target['lon_min'], target['lon_max']

    print(f"  Calculating valid rotated coordinates for standard box: "
          f"Lat[{lat_min}:{lat_max}], Lon[{lon_min}:{lon_max}]")

    # Create a 2D boolean mask where coordinates fall within the target Lat/Lon box
    mask = (
        (ds[lat_2d_var] >= lat_min) & (ds[lat_2d_var] <= lat_max) &
        (ds[lon_2d_var] >= lon_min) & (ds[lon_2d_var] <= lon_max)
    )

    # Find which rlat and rlon rows/columns contain at least one point in our box
    # compute() evaluates the dask graph for the mask (this is relatively cheap)
    valid_rlat = mask.any(dim=rlon_var).compute()
    valid_rlon = mask.any(dim=rlat_var).compute()

    # Get the start and end indices
    # We find where the valid boolean arrays are True
    if not valid_rlat.any() or not valid_rlon.any():
        raise ValueError("Target Lat/Lon region is completely outside the dataset's domain.")

    # Convert boolean arrays to indices to find min and max bounds
    rlat_indices = valid_rlat.values.nonzero()[0]
    rlon_indices = valid_rlon.values.nonzero()[0]
    
    # We want a slice from the first True to the last True index
    # Note: we use slice(start, end + 1) because Python slices are exclusive at the end,
    # but xarray .isel slices act on the dimension directly.
    return {
        rlat_var: slice(rlat_indices.min(), rlat_indices.max() + 1),
        rlon_var: slice(rlon_indices.min(), rlon_indices.max() + 1)
    }

def get_crop_boundaries_standard(ds, config):
    """
    Finds the latitude/longitude slices for standard 1D coordinates.
    
    Args:
        ds (xarray.Dataset): The opened dataset.
        config (dict): The configuration dictionary.
        
    Returns:
        dict: A dictionary of slices for the standard dimensions.
    """
    lat_var = config['variable_names']['lat_2d']
    lon_var = config['variable_names']['lon_2d']
    target = config['target_region']
    
    # Check if latitudes are ascending or descending to slice correctly
    lat_vals = ds[lat_var].values
    if lat_vals[0] > lat_vals[-1]:
        lat_slice = slice(target['lat_max'], target['lat_min'])
    else:
        lat_slice = slice(target['lat_min'], target['lat_max'])
        
    lon_vals = ds[lon_var].values
    if lon_vals[0] > lon_vals[-1]:
        lon_slice = slice(target['lon_max'], target['lon_min'])
    else:
        lon_slice = slice(target['lon_min'], target['lon_max'])
        
    return {lat_var: lat_slice, lon_var: lon_slice}

def process_file(input_path, output_dir, config):
    """
    Opens, crops, and saves a NetCDF file efficiently using Dask.
    
    Args:
        input_path (str): Path to the input .nc file.
        output_dir (str): Directory to save the cropped file.
        config (dict): Configuration dictionary.
    """
    filename = os.path.basename(input_path)
    name, ext = os.path.splitext(filename)
    region_name = config.get('region_name', '')
    
    if region_name:
        new_filename = f"{name}_{region_name}{ext}"
    else:
        new_filename = filename
        
    output_path = os.path.join(output_dir, new_filename)
    
    print(f"\nProcessing {filename}...")
    start_time = time.time()
    
    # Open dataset with dask chunks. 
    # 'time': 100 is usually a good balance, but 'auto' lets dask decide.
    # We chunk to avoid loading the whole hourly file into memory.
    ds = xr.open_dataset(input_path, chunks={'time': 'auto'})
    
    # Get crop slices
    if config['dataset_info']['is_rotated_pole']:
        crop_kwargs = get_crop_boundaries_rotated(ds, config)
        # Use .isel for index-based slicing (rotated pole)
        ds_cropped = ds.isel(**crop_kwargs)
    else:
        crop_kwargs = get_crop_boundaries_standard(ds, config)
        # Use .sel for value-based slicing (standard pole)
        ds_cropped = ds.sel(**crop_kwargs)
        
    print(f"  Cropped shape: {dict(ds_cropped.sizes)}")
    
    # Save the file. The actual computation happens here, streamed by Dask.
    print(f"  Writing to {output_path}...")
    ds_cropped.to_netcdf(output_path, compute=True)
    
    # Close datasets
    ds.close()
    ds_cropped.close()
    
    elapsed = time.time() - start_time
    print(f"  Completed in {elapsed:.2f} seconds.")

def main():
    """Main function to orchestrate the cropping process."""
    print("--- NetCDF Cropping Script ---")
    config = load_config()
    
    input_dir = config['paths']['input_directory']
    output_dir = config['paths']['output_directory']
    
    # Create directories if they don't exist
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all .nc files
    nc_files = glob.glob(os.path.join(input_dir, '*.nc'))
    if not nc_files:
        print(f"No .nc files found in {input_dir}. Please place your files there.")
        return
        
    print(f"Found {len(nc_files)} files to process.")
    
    for file_path in nc_files:
        try:
            process_file(file_path, output_dir, config)
        except Exception as e:
            print(f"  ERROR processing {file_path}: {e}")

if __name__ == "__main__":
    main()
