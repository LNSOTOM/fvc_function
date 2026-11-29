#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read band names, wavelengths, and resolution from ENVI .hdr files
"""

import re
import numpy as np
from pathlib import Path


def parse_envi_header(hdr_path):
    """
    Parse ENVI header file to extract metadata.
    
    Args:
        hdr_path: Path to .hdr file
    
    Returns:
        Dictionary with band_names, wavelengths, resolution, etc.
    """
    hdr_path = Path(hdr_path)
    
    # If directory provided, look for .hdr files
    if hdr_path.is_dir():
        hdr_files = list(hdr_path.glob('*.hdr'))
        if not hdr_files:
            raise FileNotFoundError(f"No .hdr files found in {hdr_path}")
        hdr_path = hdr_files[0]
        print(f"📂 Found header file: {hdr_path.name}")
    
    if not hdr_path.exists():
        raise FileNotFoundError(f"Header file not found: {hdr_path}")
    
    # Read header file
    with open(hdr_path, 'r') as f:
        content = f.read()
    
    metadata = {}
    
    # Extract samples (width)
    samples_match = re.search(r'samples\s*=\s*(\d+)', content, re.IGNORECASE)
    if samples_match:
        metadata['samples'] = int(samples_match.group(1))
    
    # Extract lines (height)
    lines_match = re.search(r'lines\s*=\s*(\d+)', content, re.IGNORECASE)
    if lines_match:
        metadata['lines'] = int(lines_match.group(1))
    
    # Extract bands
    bands_match = re.search(r'bands\s*=\s*(\d+)', content, re.IGNORECASE)
    if bands_match:
        metadata['bands'] = int(bands_match.group(1))
    
    # Extract data type
    dtype_match = re.search(r'data type\s*=\s*(\d+)', content, re.IGNORECASE)
    if dtype_match:
        metadata['data_type'] = int(dtype_match.group(1))
    
    # Extract data ignore value (NoData)
    data_ignore_match = re.search(r'data ignore value\s*=\s*([+-]?\d+\.?\d*)', content, re.IGNORECASE)
    if data_ignore_match:
        metadata['data_ignore_value'] = float(data_ignore_match.group(1))
    
    # Extract map info (contains resolution)
    map_info_match = re.search(r'map info\s*=\s*\{([^}]+)\}', content, re.IGNORECASE)
    if map_info_match:
        map_info = map_info_match.group(1).split(',')
        metadata['map_info'] = [item.strip() for item in map_info]
        
        # Extract pixel size (resolution)
        if len(map_info) >= 6:
            try:
                metadata['pixel_size_x'] = float(map_info[5].strip())
                metadata['pixel_size_y'] = float(map_info[6].strip())
                metadata['resolution'] = metadata['pixel_size_x']  # Assuming square pixels
            except (IndexError, ValueError):
                pass
    
    # Extract wavelengths
    wavelength_match = re.search(r'wavelength\s*=\s*\{([^}]+)\}', content, re.IGNORECASE | re.DOTALL)
    if wavelength_match:
        wavelength_str = wavelength_match.group(1)
        wavelengths = [float(w.strip()) for w in wavelength_str.replace('\n', '').split(',') if w.strip()]
        metadata['wavelengths'] = wavelengths
    
    # Extract band names
    band_names_match = re.search(r'band names\s*=\s*\{([^}]+)\}', content, re.IGNORECASE | re.DOTALL)
    if band_names_match:
        band_names_str = band_names_match.group(1)
        # Remove any extra whitespace and newlines
        band_names = [name.strip() for name in band_names_str.replace('\n', '').split(',') if name.strip()]
        metadata['band_names'] = band_names
    
    # Extract wavelength units
    wavelength_units_match = re.search(r'wavelength units\s*=\s*([^\n]+)', content, re.IGNORECASE)
    if wavelength_units_match:
        metadata['wavelength_units'] = wavelength_units_match.group(1).strip()
    
    # Extract coordinate system
    coord_sys_match = re.search(r'coordinate system string\s*=\s*\{([^}]+)\}', content, re.IGNORECASE | re.DOTALL)
    if coord_sys_match:
        metadata['coordinate_system'] = coord_sys_match.group(1).strip()
    
    return metadata


def print_metadata(metadata):
    """Print metadata in a formatted way."""
    print("\n" + "="*70)
    print("ENVI HEADER METADATA")
    print("="*70)
    
    # Image dimensions
    if 'samples' in metadata and 'lines' in metadata and 'bands' in metadata:
        print(f"\n📐 Image Dimensions:")
        print(f"   Width (samples):  {metadata['samples']} pixels")
        print(f"   Height (lines):   {metadata['lines']} pixels")
        print(f"   Bands:            {metadata['bands']}")
    
    # Resolution
    if 'resolution' in metadata:
        print(f"\n📏 Spatial Resolution:")
        print(f"   Pixel size:       {metadata['resolution']} m")
    elif 'pixel_size_x' in metadata:
        print(f"\n📏 Spatial Resolution:")
        print(f"   Pixel size X:     {metadata['pixel_size_x']} m")
        print(f"   Pixel size Y:     {metadata['pixel_size_y']} m")
    
    # Wavelengths
    if 'wavelengths' in metadata:
        wavelengths = metadata['wavelengths']
        units = metadata.get('wavelength_units', 'nm')
        print(f"\n🌈 Wavelengths ({len(wavelengths)} bands, units: {units}):")
        
        # Print first 10 and last 10 if more than 20 bands
        if len(wavelengths) <= 20:
            for i, wl in enumerate(wavelengths):
                print(f"   Band {i:3d}: {wl:8.2f} {units}")
        else:
            for i in range(10):
                print(f"   Band {i:3d}: {wavelengths[i]:8.2f} {units}")
            print(f"   ... ({len(wavelengths) - 20} bands omitted)")
            for i in range(len(wavelengths) - 10, len(wavelengths)):
                print(f"   Band {i:3d}: {wavelengths[i]:8.2f} {units}")
        
        print(f"\n   Range: {min(wavelengths):.2f} - {max(wavelengths):.2f} {units}")
    
    # Band names
    if 'band_names' in metadata:
        band_names = metadata['band_names']
        print(f"\n📝 Band Names ({len(band_names)} bands):")
        
        # Print first 10 and last 10 if more than 20 bands
        if len(band_names) <= 20:
            for i, name in enumerate(band_names):
                print(f"   Band {i:3d}: {name}")
        else:
            for i in range(10):
                print(f"   Band {i:3d}: {band_names[i]}")
            print(f"   ... ({len(band_names) - 20} bands omitted)")
            for i in range(len(band_names) - 10, len(band_names)):
                print(f"   Band {i:3d}: {band_names[i]}")
    
    # Data type
    data_type_map = {
        1: 'Byte (8-bit unsigned)',
        2: 'Integer (16-bit signed)',
        3: 'Long (32-bit signed)',
        4: 'Float (32-bit)',
        5: 'Double (64-bit)',
        12: 'Unsigned Integer (16-bit)',
        13: 'Unsigned Long (32-bit)',
        14: 'Long64 (64-bit signed)',
        15: 'Unsigned Long64 (64-bit unsigned)'
    }
    
    if 'data_type' in metadata:
        dtype = metadata['data_type']
        dtype_name = data_type_map.get(dtype, f'Unknown ({dtype})')
        print(f"\n💾 Data Type: {dtype_name}")
    
    # NoData value
    if 'data_ignore_value' in metadata:
        print(f"\n🚫 NoData Value: {metadata['data_ignore_value']}")
    
    print("="*70 + "\n")


def export_to_python_config(metadata, output_file='band_config.py'):
    """
    Export metadata to a Python configuration file.
    
    Args:
        metadata: Dictionary from parse_envi_header
        output_file: Output Python file path
    """
    with open(output_file, 'w') as f:
        f.write("#!/usr/bin/env python3\n")
        f.write("# -*- coding: utf-8 -*-\n")
        f.write('"""\n')
        f.write('Band configuration extracted from ENVI header\n')
        f.write('Auto-generated file\n')
        f.write('"""\n\n')
        
        if 'band_names' in metadata:
            f.write("BAND_NAMES = [\n")
            for name in metadata['band_names']:
                f.write(f"    '{name}',\n")
            f.write("]\n\n")
        
        if 'wavelengths' in metadata:
            f.write("WAVELENGTHS = [\n")
            for wl in metadata['wavelengths']:
                f.write(f"    {wl},\n")
            f.write("]\n\n")
        
        if 'wavelength_units' in metadata:
            f.write(f"WAVELENGTH_UNITS = '{metadata['wavelength_units']}'\n\n")
        
        if 'resolution' in metadata:
            f.write(f"SPATIAL_RESOLUTION = {metadata['resolution']}  # meters\n\n")
        
        if 'samples' in metadata and 'lines' in metadata:
            f.write(f"IMAGE_WIDTH = {metadata['samples']}\n")
            f.write(f"IMAGE_HEIGHT = {metadata['lines']}\n")
        
        if 'bands' in metadata:
            f.write(f"NUM_BANDS = {metadata['bands']}\n")
        
        if 'data_ignore_value' in metadata:
            f.write(f"NODATA_VALUE = {metadata['data_ignore_value']}\n")
    
    print(f"💾 Configuration exported to: {output_file}")


if __name__ == "__main__":
    import sys
    
    # Default path
    hdr_path = "/data/calperumResearch/site1_1_DD0001/imagery/hyspec/FX10"
    
    # Allow command line argument (but ignore Jupyter kernel arguments)
    if len(sys.argv) > 1 and not sys.argv[1].startswith('--f='):
        hdr_path = sys.argv[1]
    
    print(f"📂 Reading ENVI header from: {hdr_path}")
    
    try:
        # Parse header
        metadata = parse_envi_header(hdr_path)
        
        # Print formatted outpu
        print_metadata(metadata)
        
        # Export to Python config file
        export_to_python_config(metadata, 'envi_band_config.py')
        
        # Also save as NumPy arrays for easy loading
        if 'wavelengths' in metadata:
            np.savez('envi_metadata.npz',
                    wavelengths=np.array(metadata['wavelengths']),
                    band_names=np.array(metadata.get('band_names', [])),
                    resolution=metadata.get('resolution', 0))
            print(f"💾 NumPy arrays saved to: envi_metadata.npz")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("\nUsage:")
        print(f"  python {sys.argv[0]} <path_to_hdr_file_or_directory>")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error parsing header: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
