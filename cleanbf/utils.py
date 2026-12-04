import numpy as np
import scipy.signal
import matplotlib.pyplot as plt
import pandas as pd # needed for reading coords df as inv
import obspy

eps = 1e-12

def get_coordinates(x, y = None):
    """
    Finds sensor coordinates from various inputs
    
    Parameters:
    -----------
    x: either an array of x coordinates, obspy.Stream with trace.stats['coords'], or obspy.Inventory
    y: either an array of y coordinates (if x is an array of x coordinates), or None

    Returns:
    --------
    pandas.DataFrame with x, y, z, network, station, location fields. x and y are in km, z is in m.
    """
    if type(x) is obspy.Stream:
        try:
            ## Stream coordinates can either be lon/lat/z or x/y/z. x and y are km, z is m.
            ## This line will work if x has lon/lat/z coordinates, and will raise an exception
            ## if x has x/y/z coordinates.
            geometry = obspy.signal.array_analysis.get_geometry(x, coordsys = 'lonlat',
                                                              return_center = True)
            coords = {'x':geometry[:-1,0],
                      'y':geometry[:-1,1],
                      'z':geometry[:-1,2] + geometry[-1,2]} # last row in 'geometry' is coordinates of reference point
            # https://docs.obspy.org/packages/autogen/obspy.signal.array_analysis.get_geometry.html
        except:
            ## If we're here, then x is a stream with x/y/z coordinates. Extract them directly.
            ## We don't want to use get_geometry because it will pick a new center and shift the
            ## coordinates accordingly.
            coords = {'x': np.array([tr.stats.coordinates['x'] for tr in x]),
                      'y': np.array([tr.stats.coordinates['y'] for tr in x]),
                      'z': np.array([tr.stats.coordinates['elevation'] for tr in x])}

        coords['network'] = [tr.stats.network for tr in x]
        coords['station'] = [tr.stats.station for tr in x]
        coords['location'] = [tr.stats.location for tr in x]
    elif type(x) is obspy.Inventory:
        contents = x.get_contents()['channels']
        lats = [x.get_coordinates(s)['latitude'] for s in contents]
        lons = [x.get_coordinates(s)['longitude'] for s in contents]
        zz = [x.get_coordinates(s)['elevation'] for s in contents]
        xx = np.zeros(len(lats))
        yy = np.zeros(len(lats))
        for i, (lat, lon) in enumerate(zip(lats, lons)):
            xx[i], yy[i] = obspy.signal.util.util_geo_km(np.mean(lons), np.mean(lats), lon, lat)
        coords = {'x': xx, 'y': yy, 'z': zz,
                  'network': [string.split('.')[0] for string in contents],
                  'station': [string.split('.')[1] for string in contents],
                  'location': [string.split('.')[2] for string in contents]}
    else:
        coords = {'x':x,
                  'y':y,
                  'z':None,
                  'network':None,
                  'station':None,
                  'location':None}
    return pd.DataFrame(coords)

def _az_dist(a, b):
    """
    Find angular distance between two azimuths. Result is always between -180 and 180.
    """
    return ((a - b + 180) % 360) - 180

def _polar_transform(spec, sx_list, sy_list, az_start = 0, backazimuth = False):
    """
    Sums a spectrum over (sx, sy) cells into (azimuth, horizontal slowness) bins: 10-degree azimuth bins and the
    non-negative values of sx_list as slowness bins. Each cell goes to its nearest azimuth and slowness. spec's last
    two dimensions are [sx, sy]; any dimensions before them (e.g., frequency, or time and frequency) are kept.
    Returns (polar_spec [..., azimuth, slowness], az_list, r_list).
    """
    sx_list = np.asarray(sx_list)
    sy_list = np.asarray(sy_list)
    az_list = np.arange(36) * 10
    az_list = ((az_list - az_start) % 360) + az_start

    r_list = np.concatenate([sx_list[sx_list >= 0], [sx_list.max() + eps]])
    ## which polar bin each (sx, sy) cell goes to (argmin takes the first of any ties, as the old cell-by-cell loop did)
    sx, sy = np.meshgrid(sx_list, sy_list, indexing = 'ij')
    if backazimuth:
        az = np.arctan2(-sx, -sy) * 180/np.pi
    else:
        az = np.arctan2(sx, sy) * 180/np.pi
    r = np.sqrt(sx**2 + sy**2)
    m = np.argmin(np.abs(_az_dist(az[:, :, None], az_list)), axis = 2)
    n = np.argmin(np.abs(r_list - r[:, :, None]), axis = 2)
    target = (m * len(r_list) + n).ravel() # flattened (azimuth, slowness) bin of each flattened cell
    ## sum the cells of each bin: sort cells by bin, then add up each run of cells with np.add.reduceat
    lead_shape = spec.shape[:-2]
    flat = np.asarray(spec).reshape(lead_shape + (len(sx_list) * len(sy_list),))
    order = np.argsort(target, kind = 'stable')
    bins, starts = np.unique(target[order], return_index = True)
    polar_spec = np.zeros(lead_shape + (len(az_list) * len(r_list),))
    polar_spec[..., bins] = np.add.reduceat(flat[..., order], starts, axis = -1)
    polar_spec = polar_spec.reshape(lead_shape + (len(az_list), len(r_list)))
    # drop the last r (unphysical excessive slowness)
    r_list = r_list[:-1]
    polar_spec = polar_spec[..., :-1]
    return (polar_spec, az_list, r_list)
