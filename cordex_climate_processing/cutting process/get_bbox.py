import sys
import xarray as xr

def get_bbox(filepath):
    """
    Opens a NetCDF file and prints its Latitude and Longitude bounding box.
    """
    try:
        print(f"Opening file: {filepath} ...")
        # Use dask chunks just in case the file is massive, though reading coords is usually fast
        ds = xr.open_dataset(filepath, chunks='auto')
    except Exception as e:
        print(f"Error opening file. Make sure the path is correct.\nDetails: {e}")
        return
        
    # Common names for latitude and longitude in NetCDF files (like ERA5-Land)
    lat_names = ['lat', 'latitude', 'y']
    lon_names = ['lon', 'longitude', 'x']
    
    # Identify which variable names the file is using
    lat_var = next((name for name in lat_names if name in ds.coords), None)
    lon_var = next((name for name in lon_names if name in ds.coords), None)
    
    if not lat_var or not lon_var:
        print(f"Could not find standard latitude/longitude coordinate names.")
        print(f"Available coordinates are: {list(ds.coords.keys())}")
        return
        
    # Calculate min and max
    lat_min = float(ds[lat_var].min())
    lat_max = float(ds[lat_var].max())
    lon_min = float(ds[lon_var].min())
    lon_max = float(ds[lon_var].max())
    
    print("\n" + "="*40)
    print("        BOUNDING BOX DETECTADO")
    print("="*40)
    print(f"Latitud  (Y): Min {lat_min:.4f}  Max {lat_max:.4f}")
    print(f"Longitud (X): Min {lon_min:.4f}  Max {lon_max:.4f}")
    
    print("\n" + "-"*40)
    print(" Puedes copiar y pegar esto en tu config.yaml:")
    print("-"*40)
    print("target_region:")
    print(f"  lat_min: {lat_min:.4f}")
    print(f"  lat_max: {lat_max:.4f}")
    print(f"  lon_min: {lon_min:.4f}")
    print(f"  lon_max: {lon_max:.4f}")
    print("="*40 + "\n")
    
    ds.close()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        print("Script para obtener coordenadas de un archivo NetCDF (.nc)")
        file_path = input("Pega aquí la ruta completa de tu archivo ERA5-Land .nc:\n> ")
        # Clean up quotes if the user pasted them
        file_path = file_path.strip().strip('"').strip("'")
        
    if file_path:
        get_bbox(file_path)
    else:
        print("No se proporcionó ninguna ruta.")
