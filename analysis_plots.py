import numpy as np
import matplotlib.pyplot as plt
from astropy import units as u
import pandas as pd
from astropy.wcs import WCS
from astropy.io import fits
from astropy.nddata import Cutout2D, NoOverlapError
from scipy.stats import gaussian_kde, zscore
from scipy.interpolate import griddata
from astropy.coordinates import SkyCoord, Galactic, LSR
from astropy.wcs.utils import proj_plane_pixel_scales
from matplotlib import gridspec
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from astropy import wcs
from reproject import reproject_interp
from astropy.wcs import WCSSUB_CELESTIAL
from sklearn.linear_model import LinearRegression
import matplotlib.colors as mcolors

# Sample DataFrames
# Assuming 'CNM' and 'EBV_origin' are already defined with 'Ra', 'Dec', 'Ra1', 'Dec1'
# CNM = pd.DataFrame({'Ra': [10, 20], 'Dec': [30, 40]})
# EBV_origin = pd.DataFrame({'Ra1': [10.1, 20.1], 'Dec1': [30.1, 40.1], 'Additional_Info': ['info1', 'info2']})


def add_EBV(CNM, EBV_origin):
    # Convert CNM RA and Dec to SkyCoord object
    r = CNM['ra'].to_numpy().astype(float)
    d = CNM['dec'].to_numpy().astype(float)
    cnm_coords = SkyCoord(ra=r * u.degree, dec=d * u.degree)

    # Convert EBV_origin RA1 and Dec1 to SkyCoord object
    ebv_coords = SkyCoord(ra=EBV_origin['RA'].values * u.degree, dec=EBV_origin['DEC'].values * u.degree)

    # Calculate the matrix of separations between each pair of CNM and EBV_origin points
    separation_matrix = cnm_coords[:, np.newaxis].separation(ebv_coords).arcminute

    # Initialize new columns in CNM DataFrame
    CNM['ra_ebv'] = np.nan
    CNM['dec_ebv'] = np.nan
    CNM['distance_arcmin'] = np.nan

    # Iterating through each CNM point to find matches within 1 arcmin
    for i in range(len(cnm_coords)):
        close_indices = np.where(separation_matrix[i] < 10)[0]
        if close_indices.size > 0:
            # Calculating mean RA and Dec from EBV_origin based on close matches
            mean_RA = EBV_origin.iloc[close_indices]['RA'].mean()
            mean_DEC = EBV_origin.iloc[close_indices]['DEC'].mean()
            mean_distance = separation_matrix[i][close_indices].mean()

            # Storing results in CNM
            CNM.at[i, 'ra_ebv'] = mean_RA
            CNM.at[i, 'dec_ebv'] = mean_DEC
            CNM.at[i, 'distance_arcmin'] = mean_distance

    # Optionally, merge additional data from EBV_origin if needed
    # Example: merging a specific column like 'EBV_value' based on closest mean values
    # This step would require further details on what needs to be merged and how.

    return CNM




def cdf(_data, bins=30,log=False,xmin=-1e20,xmax=1e20,pdf=False,num_pdf=False):
    
    if log:
        data=np.log10(_data)
        data = data[~np.isnan(data)] 
    else:
        data = _data[~np.isnan(_data)] 
    
    hist, bin_edges = np.histogram(data, bins=bins, density=not num_pdf,range=(xmin, xmax))
    
    gap = (bin_edges[1] - bin_edges[0]) / 2
    adjusted_bin_edges = np.insert(bin_edges[:-1] + gap, 0, bin_edges[0] + gap)

    if pdf or num_pdf:
        return adjusted_bin_edges[1:], hist  # Skip the artificially inserted first bin
    else:
        cdf = np.cumsum(hist * np.diff(bin_edges))
        cdf = np.insert(cdf, 0, 0)
        return adjusted_bin_edges, cdf
    
    # Adjust the bin_edges to include the start of the first bin
    #gap = (bin_edges[1] - bin_edges[0]) / 2
    #adjusted_bin_edges = np.insert(bin_edges[:-1]+gap, 0, bin_edges[0]+gap)

    #return adjusted_bin_edges, cdf
    

def bootstrap_cdf(x, x_err=None, trials=100, bins=30, log=False,
                   xmin=None, xmax=None, pdf=False, num_pdf=False,
                   use_errors=True, seed=None, cap_factor=50.0):
    """
    Real bootstrap (resample-with-replacement) for CDF/PDF.
    Optionally includes measurement errors via Monte Carlo perturbation.

    Returns:
      xgrid, y_med, y_lo, y_hi
    """
    rng = np.random.default_rng(seed)

    x = np.asarray(x, float)
    if x_err is not None:
        x_err = np.asarray(x_err, float)

    # basic cleaning
    good = np.isfinite(x)
    if x_err is not None:
        good &= np.isfinite(x_err)
    x = x[good]
    if x_err is not None:
        x_err = x_err[good]

    if log:
        # keep only positive values for log
        pos = x > 0
        x = x[pos]
        if x_err is not None:
            x_err = x_err[pos]

    n = len(x)
    if n == 0:
        raise ValueError("No valid data points to bootstrap.")

    # set range once (important: fixed across trials)
    if xmin is None or xmax is None:
        if log:
            lx = np.log10(x)
            xmin = np.nanmin(lx) if xmin is None else xmin
            xmax = np.nanmax(lx) if xmax is None else xmax
        else:
            xmin = np.nanmin(x) if xmin is None else xmin
            xmax = np.nanmax(x) if xmax is None else xmax

    # run trials
    all_y = []
    xgrid_ref = None

    for _ in range(trials):
        # ----- REAL bootstrap: resample objects with replacement -----
        idx = rng.integers(0, n, size=n)
        xb = x[idx]

        # ----- optional: include measurement uncertainty -----
        if (x_err is not None) and use_errors:
            eb = x_err[idx]
            # cap huge errors safely (no in-place modification)
            eb = np.minimum(eb, cap_factor * np.abs(xb))

            if log:
                # perturb in log10 space (recommended)
                logx = np.log10(xb)
                sig_logx = eb / (xb * np.log(10))  # approx
                logx_samp = logx + rng.normal(0.0, sig_logx)
                x_sample = 10**logx_samp
            else:
                x_sample = rng.normal(loc=xb, scale=eb)
        else:
            x_sample = xb

        # compute CDF or PDF on fixed grid
        xgrid, yvals = cdf(x_sample, bins=bins, log=log,
                           xmin=xmin, xmax=xmax, pdf=pdf, num_pdf=num_pdf)

        if xgrid_ref is None:
            xgrid_ref = xgrid
        else:
            # safety check: grids must match
            if len(xgrid) != len(xgrid_ref) or np.any(xgrid != xgrid_ref):
                raise RuntimeError("CDF/PDF x-grid changed across trials. Check cdf() binning/range.")

        all_y.append(yvals)

    all_y = np.asarray(all_y)

    # percentiles (choose what you want)
    y_med = np.percentile(all_y, 50.0, axis=0)
    y_lo  = np.percentile(all_y, 0, axis=0)  # ~68% CI
    y_hi  = np.percentile(all_y, 100, axis=0)  # ~68% CI

    return xgrid_ref, y_med, y_lo, y_hi,all_y


def monte_cdf(x, x_err, trials=500,bins=40,log=False,xmin=-1e20,xmax=1e20,pdf=False,num_pdf=False):
    """Perform bootstrap resampling on data with errors and compute multiple CDFs."""
    x = np.asarray(x)
    x_err = np.asarray(x_err)
    #x = x[~np.isnan(x)]
    #x_err = x_err[~np.isnan(x_err)]

    resampled_cdfs = []
    all_x,all_y=[],[]
    for _ in range(trials):
        mask = x_err > 50 * x
        print(f"{mask.sum()} very large error values detected") if mask.any() else None
        x_err[mask] = 50 * x[mask]
        x_sample = np.random.normal(loc=x, scale=x_err)
        #x_sample = np.clip(x_sample, xmin, xmax)
        x_sample = x_sample[~np.isnan(x_sample)]
        x_sorted, y_vals=cdf(x_sample,bins=bins,log=log,xmin=xmin,xmax=xmax,pdf=pdf,num_pdf=num_pdf)
        #x_sorted = np.sort(x_sample)
        #y_vals = np.linspace(0, 1, len(x_sorted))
        resampled_cdfs.append((x_sorted, y_vals))
        all_x.append(x_sorted)
        all_y.append(y_vals)
    all_x,all_y=np.array(all_x),np.array(all_y)
    mean_x=np.mean(all_x,axis=0)
    mean_y=np.mean(all_y,axis=0)
    return resampled_cdfs,mean_x,mean_y



def dis_close_shell(ra_list, dec_list,r_shell,d_shell):
    """
    Calculate the angular distance matrix for lists of RA and Dec.

    Parameters:
    ra_list : list or array of Right Ascension in degrees
    dec_list : list or array of Declination in degrees

    Returns:
    dist_matrix : A 2D numpy array containing angular distances in degrees
                  between each pair of coordinates.
    """
    # Create an array of SkyCoord objects from the RA and Dec lists
    coords1 = SkyCoord(ra=ra_list*u.degree, dec=dec_list*u.degree, frame='icrs')
    coords2 = SkyCoord(ra=r_shell*u.degree, dec=d_shell*u.degree, frame='icrs')
    
    # Initialize a matrix to hold the distances
    dist_matrix =[]
    for i in range(len(ra_list)):
        dm=100000
        for j in range(len(r_shell)):
            _d=coords1[i].separation(coords2[j]).degree
            if _d<dm:
                dm=_d
        dist_matrix.append(dm)

    return np.array(dist_matrix)*60



def plot_binned_data(x, y, num_bins=10, c='magenta',ax=None,scatter_props=None,range1=None,logx=False,label_point=False):
    """
    Bins the x data and calculates mean and standard deviation of corresponding y values per bin.
    Plots the mean y value per bin with error bars representing the standard deviation.

    Parameters:
    x (array-like): The x data.
    y (array-like): The y data corresponding to x data.
    num_bins (int): Number of bins to divide the x data into.

    Returns:
    None
    """
    # Create bins for the x data
    if range1==None:
        bins = np.linspace(min(x), max(x), num_bins+1)
        if logx:
            bins = np.logspace(np.log10(min(x)), np.log10(max(x)), num_bins+1)
    else:
        bins = np.linspace(range1[0], range1[1], num_bins+1)
        if logx:
            bins = np.logspace(np.log10(range1[0]), np.log10(range1[1]), num_bins+1)
    bin_indices = np.digitize(x, bins) - 1  # Bin indices for each x
    print(bins)

    x_bin_centers = []
    y_bin_means = []
    y_bin_stds = []

    # Calculate mean and std of y values in each bin
    for i in range(num_bins):
        indices = bin_indices == i
        if np.sum(indices) >= 4:  # Check if the bin contains at least 3 samples
            y_bin_means.append(np.nanmean(y[indices]))
            y_bin_stds.append(np.nanstd(y[indices]))
            x_bin_centers.append((bins[i] + bins[i+1]) / 2)

    # Convert lists to numpy arrays for plotting
    x_bin_centers = np.array(x_bin_centers)
    y_bin_means = np.array(y_bin_means)
    y_bin_stds = np.array(y_bin_stds)
    print(y_bin_means,y_bin_stds)
    
    if label_point:

        for i in range(len(y_bin_means)):
            plt.text(
                x_bin_centers[i]+0.01, y_bin_means[i]+0.01, '%.2f'%(y_bin_means[i]),
                fontsize=5, color=c,
                ha='left', va='bottom',
            )


    # Plotting the results
    if ax==None:
        plt.errorbar(x_bin_centers, y_bin_means, yerr=y_bin_stds, fmt='o-', ecolor=c, capsize=2, markersize=2,color=c,linewidth=1
                     ,alpha=0.7)
    else:
        ax.errorbar(x_bin_centers, y_bin_means, yerr=y_bin_stds, **scatter_props)
                 #   fmt='o-', ecolor=c, capsize=2, markersize=2,color=c,linewidth=1)


# Function to calculate mean and std dev within a radius in arcseconds
def add_mask_mean(ra, dec, radius_arcsec, filename, dataloc=0):
    with fits.open(filename) as hdul:
        image_data = hdul[dataloc].data
        wcs_3d = WCS(hdul[0].header)

        # Drop spectral axis manually and get 2D WCS
        if image_data.ndim == 3:
            image_data = image_data[0, :, :]  # Drop spectral axis
            wcs = wcs_3d.celestial  # 2D celestial WCS
        else:
            wcs = wcs_3d

    # Convert coordinates
    sky_coord = SkyCoord(ra=float(ra), dec=float(dec), unit='deg')
    x, y = wcs.world_to_pixel(sky_coord)

    # Check bounds
    if not (0 <= x < image_data.shape[1] and 0 <= y < image_data.shape[0]):
        #return np.nan, np.nan
        return 0, 0

    try:
        pixel_scale_deg = proj_plane_pixel_scales(wcs)[0]
        size_pix = (radius_arcsec / 3600) / pixel_scale_deg * 2  # diameter

        cutout = Cutout2D(image_data, (x, y), size_pix, wcs=wcs, mode='partial', fill_value=np.nan)
        values = cutout.data

        if np.isnan(values).all():
            #return np.nan, np.nan
            return 0,0
        return np.nanmean(values), np.nanstd(values)

    except Exception:
        #return np.nan, np.nan
        return 0, 0


def find_moment1(Ra,Dec,file_name,R_out=4,R_in=0):
    mom=[]
    
    fit = fits.open(file_name)
    a=WCS(fit[0].header)
    data=fit[1].data
        
    for i in range(len(Ra)):
        ra=Ra[i]
        dec=Dec[i]
        pix=a.all_world2pix([[ra,dec]], 1)
        #pix=a.all_world2pix([[ra,dec,190000]], 1)
        p1_=round(pix[0,1])
        p2_=round(pix[0,0])
        
        indices = np.indices(data.shape)
        distances = np.sqrt((indices[0] - p1_)**2 + (indices[1] - p2_)**2)
        outer_mask = distances <= R_out
        inner_mask = distances < R_in
        ring_mask = np.logical_xor(outer_mask, inner_mask)
        p=np.where(ring_mask)
        ye=data[ring_mask]
        ye=np.nanmean(ye)
        mom.append(ye)
    return np.array(mom)









def plot_density_contours(x, y, ax=None, threshold=0.5, c='r', log=False, levels=4):
    x = np.asarray(x)
    y = np.asarray(y)

    # Mask invalid (log10 requires positive)
    if log:
        mask = (x > 0) & (y > 0)
        x = np.log10(x[mask])
        y = np.log10(y[mask])
    else:
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]

    # KDE
    xy = np.vstack([x, y])
    kde = gaussian_kde(xy, bw_method=threshold)

    # Define grid
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    grid_coords = np.vstack([xx.ravel(), yy.ravel()])
    zz = kde(grid_coords).reshape(xx.shape)

    # Plot
    if ax is None:
        fig, ax = plt.subplots()

    # If log, back-transform axes to linear for overlay
   # print(np.min(xx),np.min(zz))
    if log:
        xx = 10 ** xx
        yy = 10 ** yy

    ax.contour(xx, yy, zz, levels=levels, linewidths=1.2, colors=c,alpha=0.9)


def plot_cdf_with_bins(x, y,yerr, bin_edges,log=True,pdf=False,num_pdf=False):
    """
    Plots the CDF for the y-values within manually assigned bins of x.

    Parameters:
    x (array-like): 1D array of x-values.
    y (array-like): 1D array of y-values.
    bin_edges (list): List of bin edges for dividing x-values.
    """
    
    # Ensure the bin edges are sorted
    bin_edges = np.sort(bin_edges)
    line_styles = ['-', '--', '-.', ':']
    color=['tab:blue','tab:orange','gray','purple','black']
    
    # Loop through each pair of bin edges to create CDFs for each bin
    for i in range(len(bin_edges) - 1):
        # Create a mask for the current bin
        mask = (x >= bin_edges[i]) & (x < bin_edges[i + 1])
        # Select y-values that fall into the current bin
        Ts = y[mask]
        Ts_err=yerr[mask]
        print(len(Ts))
        
        if log:
            x1, y_median, y_lo, y_hi,ally=bootstrap_cdf(Ts,Ts_err,log=log,xmin=np.min(np.log10(Ts)),xmax=np.max(np.log10(Ts)),
                                    trials=1000,bins=30,pdf=pdf,num_pdf=num_pdf)
        else:
            x1, y_median, y_lo, y_hi,ally=bootstrap_cdf(Ts,Ts_err,log=log,xmin=np.min(Ts),xmax=np.max(Ts),
                                    trials=1000,bins=30,pdf=pdf,num_pdf=num_pdf)
            
        # #if pdf or num_pdf:    
        # all_y = np.array([y_r for _, y_r in all])

        # # Calculate percentiles
        # y_median = np.percentile(all_y, 50.0, axis=0)
        # y_lo = np.percentile(all_y, 15.9, axis=0)
        # y_hi = np.percentile(all_y, 84.1, axis=0)
        if pdf or num_pdf:
            plt.fill_between(x1, y_lo, y_hi, step='pre', color=color[i], alpha=0.1)
        else:
            plt.fill_between(x1, y_lo, y_hi, step='pre', color=color[i], alpha=0.3)
        
        #else:
        #    for x_r, y_r in all:
        #        plt.step(x_r, y_r, color=color[i], alpha=0.01)
            
        if pdf or num_pdf:
            x1 = np.concatenate([[x1[0]], x1, [x1[-1]]])
            y_median = np.concatenate([[0], y_median, [0]])
        if i== len(bin_edges) - 2:
            plt.step(x1, y_median, label=f' >{bin_edges[i]:.2f}',linewidth=2,c=color[i])
        else:
            plt.step(x1, y_median, label=f'[{bin_edges[i]:.2f}, {bin_edges[i + 1]:.2f})',linewidth=2,c=color[i])
        
        
            

        # Sort the y-values and calculate the CDF
        #sorted_y = np.sort(bin_y)
        #cdf = np.arange(1, len(sorted_y) + 1) / float(len(sorted_y))

        # Plot the CDF for the current bin
        


def lighten_color(color, amount=0.5):
    """
    amount=0 → original color
    amount=1 → white
    """
    c = np.array(mcolors.to_rgb(color))
    return tuple(c + (1 - c) * amount)
        
def plot_cdf_pdf( y,yerr, log=True,pdf=False,num_pdf=False,c=None,lab=None):
    """
    Plots the CDF for the y-values within manually assigned bins of x.

    Parameters:
    x (array-like): 1D array of x-values.
    y (array-like): 1D array of y-values.
    bin_edges (list): List of bin edges for dividing x-values.
    """
    
    # Ensure the bin edges are sorted
    line_styles = ['-', '--', '-.', ':']
    color=c
    
    if log:
        xmin_all = min(np.nanmin(arr) for arr in y if len(arr) > 0)
        xmax_all = max(np.nanmax(arr) for arr in y if len(arr) > 0)
    else:
        xmin_all = min(np.nanmin(arr) for arr in y if len(arr) > 0)
        xmax_all = max(np.nanmax(arr) for arr in y if len(arr) > 0)
    
    # Loop through each pair of bin edges to create CDFs for each bin
    for i in range(len(y)):
        # Create a mask for the current bin
        # Select y-values that fall into the current bin
        Ts = y[i]
        Ts_err=yerr[i]
        Ts,Ts_err=np.array(Ts),np.array(Ts_err)
        mask = ~np.isnan(Ts)
        Ts=Ts[mask]
        

        
        if len(Ts_err)==0:
            
            if log:
                x1, y1 = cdf(Ts,log=True,xmin=np.nanmin(np.log10(Ts)),xmax=np.nanmax(np.log10(Ts)),bins=30,pdf=pdf,num_pdf=num_pdf)
            else:
                x1, y1 = cdf(Ts,log=False,xmin=np.nanmin(Ts),xmax=np.nanmax(Ts),bins=30,pdf=pdf,num_pdf=num_pdf)
            
            y_median=y1
            
        else:
            Ts_err = Ts_err[mask]
            if log:
                p = Ts > 0
                Ts, Ts_err = Ts[p], Ts_err[p]
                xmin = np.nanmin(np.log10(Ts))
                xmax = np.nanmax(np.log10(Ts))
            else:
                xmin = np.nanmin(Ts)
                xmax = np.nanmax(Ts)

            x1, y_median, y_lo, y_hi,ally = bootstrap_cdf(
                Ts, Ts_err,
                trials=100, bins=20, log=log,
                xmin=xmin, xmax=xmax,
                pdf=pdf, num_pdf=num_pdf,
                use_errors=False,   # set False if you want bootstrap-only
                seed=0
            )
            if pdf or num_pdf:
                gap= (x1[1] - x1[0])
                x1 = np.concatenate([[x1[0]]-gap, x1, [x1[-1]]+gap])
                y_lo = np.concatenate([[0], y_lo, [0]])
                y_hi = np.concatenate([[0], y_hi, [0]])
                plt.fill_between(x1, y_lo, y_hi, step='pre', color=color[i], alpha=0.3)
            else:
                light_color = lighten_color(color[i], amount=0.6)
                plt.plot(x1,ally.T,alpha=0.4,color=light_color,)
            #plt.step(x1, y_median, label=lab[i], linewidth=2, c=color[i])
        
        if pdf or num_pdf:
            #gap= (x1[1] - x1[0])
            #x1 = np.concatenate([[x1[0]]-gap, x1, [x1[-1]]+gap])
            y_median = np.concatenate([[0], y_median, [0]])
            print(x1,y_median)
            plt.step(x1, y_median, label=lab[i],linewidth=2,c=color[i],zorder=10000)
        else:
            plt.plot(x1, y_median, label=lab[i],linewidth=2,c=color[i],zorder=10000)
       



def helio_to_lsr(ra, dec, v_helio):
    sky = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame='icrs')
    gal = sky.transform_to(Galactic())
    
    # Standard solar motion (IAU): U=10.0, V=5.25, W=7.17 km/s
    lsr_velocity = (
        v_helio +
        9.0 * np.cos(gal.l.radian) * np.cos(gal.b.radian) +
        12.0 * np.sin(gal.l.radian) * np.cos(gal.b.radian) +
        7.0 * np.sin(gal.b.radian)
    )
    return lsr_velocity





def find_close_pairs(ra1, dec1, ra2, dec2, max_sep_arcsec=30, min_sep_arcsec=0):
    """
    Find index pairs between (ra1, dec1) and (ra2, dec2) where separation < max_sep_arcsec.

    Parameters:
        ra1, dec1 : arrays of coordinates in degrees (set 1)
        ra2, dec2 : arrays of coordinates in degrees (set 2)
        max_sep_arcsec : maximum allowed separation in arcseconds

    """
    c1 = SkyCoord(ra=ra1 * u.deg, dec=dec1 * u.deg)
    c2 = SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg)

    idx1_list = []
    idx2_list = []

    if np.isscalar(max_sep_arcsec):
        sep_matrix = c1[:, None].separation(c2[None, :])
        i_idx, j_idx = np.where((sep_matrix.arcsec < max_sep_arcsec) &
                                (sep_matrix.arcsec > min_sep_arcsec))
        idx1_list = i_idx
        idx2_list = j_idx

    else:
        max_sep_arcsec = np.asarray(max_sep_arcsec)
        assert len(max_sep_arcsec) == len(ra2), "Length of max_sep_arcsec must match ra2"

        min_sep_arcsec = np.broadcast_to(min_sep_arcsec, len(max_sep_arcsec))
        for j, (coord2, max_sep, min_sep) in enumerate(zip(c2, max_sep_arcsec, min_sep_arcsec)):
            sep = c1.separation(coord2)
            matched_i = np.where((sep.arcsec < max_sep) & (sep.arcsec > min_sep))[0]
            idx1_list.extend(matched_i)
            idx2_list.extend([j] * len(matched_i))

    return np.array(idx1_list), np.array(idx2_list)



def hms_to_deg(ra_hms, dec_dms):
    ra_degrees = []
    dec_degrees = []

    # Convert Right Ascension from hms to degrees
    for ra in ra_hms:
        h, m, s = map(float, ra.split(':'))
        degrees = (h + m / 60 + s / 3600) * 15
        ra_degrees.append(degrees)

    # Convert Declination from dms to degrees
    i=0
    for dec in dec_dms:
        d, m, s = map(float, dec.replace('-', '').split(':'))
        degrees = d + m / 60 + s / 3600
        # Handle negative declinations
        if dec.strip().startswith('-'):
            degrees = -degrees
        dec_degrees.append(degrees)
        
        i+=1

    return ra_degrees, dec_degrees



def plot_scatter_hist(x_LMC, y_LMC,x_BIG, y_BIG,err=[],c1='orange',c2='tab:blue',label1='All',label2='sources close to shell',
                      xlabel=r'Log($\mathbf{N_{HI,CNM}+N_{HI,WNM}(cm^{-2})}$)',ylabel=r'Log($\mathbf{f_{CNM}}$)',
                      hist=True,log=False,contour=False):
    
        # Setup figure with gridspec
    fig = plt.figure(figsize=(8, 7), dpi=300)
    if hist:
        gs = gridspec.GridSpec(4, 4, wspace=0.0, hspace=0.0)
        # Main scatter plot
        ax_main = plt.subplot(gs[1:, :-1])
        ax_xhist = plt.subplot(gs[0, :-1], sharex=ax_main)
        ax_yhist = plt.subplot(gs[1:, -1], sharey=ax_main)
    else:
        ax_main = plt.subplot()

    # Main scatt
    x_LMC_err,y_LMC_err,x_BIG_err,y_BIG_err=err
    x_LMC_err = 0 if len(x_LMC_err) == 0 else x_LMC_err
    y_LMC_err = 0 if len(y_LMC_err) == 0 else y_LMC_err
    x_BIG_err = 0 if len(x_BIG_err) == 0 else x_BIG_err
    y_BIG_err = 0 if len(y_BIG_err) == 0 else y_BIG_err
    ax_main.errorbar(x_LMC, y_LMC, xerr=x_LMC_err, yerr=y_LMC_err, ecolor=c1,
             elinewidth=1, capsize=0,c=c1,alpha=0.15,fmt='none')
    ax_main.errorbar(x_BIG, y_BIG, xerr=x_BIG_err, yerr=y_BIG_err, ecolor=c2,
                elinewidth=1, capsize=0,c=c2,alpha=0.15,fmt='none')
    #if len(err)>0:
    #    x_LMC_err=err[0]
    #    y_LMC_err=err[1]
        
        #ax_main.errorbar(x_LMC, y_LMC, xerr=x_LMC_err, yerr=y_LMC_err, ecolor=c1,
        #     elinewidth=1, capsize=0,c=c1,alpha=0.15,fmt='none')
        #if len(err)>2:
        #    x_BIG_err=err[2]
        #    y_BIG_err=err[3]
        #    ax_main.errorbar(x_BIG, y_BIG, xerr=x_BIG_err, yerr=y_BIG_err, ecolor=c2,
        #        elinewidth=1, capsize=0,c=c2,alpha=0.15,fmt='none')
    
    ax_main.scatter(x_LMC, y_LMC, s=14, c=c1, alpha=0.5, linewidth=0.5, label=label1)
    #anap.plot_density_contours(x_LMC, y_LMC, ax_main, c='orange')

    if len(x_BIG)>1:
        ax_main.scatter(x_BIG, y_BIG, s=25, c=c2, marker='^', alpha=0.2, linewidth=0.5, label=label2)
    #anap.plot_density_contours(x_BIG, y_BIG, ax_main, c='black')
    if contour:
        #if log:
            #plot_density_contours(np.log10(x_LMC), np.log10(y_LMC), ax_main, c=c1)
            #if len(x_BIG)>1:
            #    plot_density_contours(np.log10(x_BIG), np.log10(y_BIG), ax_main, c=c2)
        #else:
        plot_density_contours(x_LMC, y_LMC, ax_main, c=c1,log=log)
        if len(x_BIG)>1:
            plot_density_contours(x_BIG, y_BIG, ax_main, c=c2,log=log)
        
    ax_main.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax_main.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax_main.legend(prop={'size': 9, 'weight': 'bold'})
    
    if log:
        ax_main.set_xscale('log')
        ax_main.set_yscale('log')
    # Histograms
    
    if hist:
        if log:
            bins_x = np.logspace(np.log10(min(np.min(x_LMC), np.min(x_BIG))),
                                 np.log10(max(np.max(x_LMC), np.max(x_BIG))), 15)
            bins_y = np.logspace(np.log10(min(np.min(y_LMC), np.min(y_BIG))),
                                 np.log10(max(np.max(y_LMC), np.max(y_BIG))), 15)
            # Log scale for histograms
            

        else:
            bins_x = np.linspace(min(np.min(x_LMC), np.min(x_BIG)),
                                 max(np.max(x_LMC), np.max(x_BIG)), 15)
            bins_y = np.linspace(min(np.min(y_LMC), np.min(y_BIG)),
                                 max(np.max(y_LMC), np.max(y_BIG)), 15)

        ax_xhist.hist(x_LMC, bins=bins_x, color=c1, alpha=0.4, density=False, histtype='stepfilled', edgecolor=c1, linewidth=2)
        ax_xhist.hist(x_BIG, bins=bins_x, color=c2, alpha=0.4, density=False, histtype='stepfilled', edgecolor=c2, linewidth=2)
        ax_xhist.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        ax_yhist.axhline(np.median(y_LMC), color=c1, linestyle='--', linewidth=1.5)
        ax_yhist.axhline(np.median(y_BIG), color=c2, linestyle='--', linewidth=1.5)
        ax_xhist.set_ylabel('count', fontsize=10, fontweight='bold')
        ax_xhist.axvline(np.median(x_LMC), color=c1, linestyle='--', linewidth=1.5)
        ax_xhist.axvline(np.median(x_BIG), color=c2, linestyle='--', linewidth=1.5)
        #ax_xhist.set_xticks([])
        #ax_xhist.spines['right'].set_visible(False)
        #ax_xhist.spines['top'].set_visible(False)
        ax_xhist.spines['left'].set_linewidth(2)
        ax_xhist.spines['bottom'].set_linewidth(2)
        ax_xhist.spines['right'].set_linewidth(2)
        ax_xhist.spines['top'].set_linewidth(2)

        ax_yhist.hist(y_LMC, bins=bins_y, orientation='horizontal', color=c1, alpha=0.3, density=False, histtype='stepfilled', edgecolor=c1, linewidth=2)
        ax_yhist.hist(y_BIG, bins=bins_y, orientation='horizontal', color=c2, alpha=0.3, density=False, histtype='stepfilled', edgecolor=c2, linewidth=2)
        ax_yhist.xaxis.tick_top()
        ax_yhist.xaxis.set_label_position("top")
        ax_yhist.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
        ax_yhist.set_xlabel('count', fontsize=10, fontweight='bold')

        #ax_yhist.spines['top'].set_visible(False)
        #ax_yhist.spines['right'].set_visible(False)
        ax_yhist.spines['left'].set_linewidth(2)
        ax_yhist.spines['bottom'].set_linewidth(2)
        ax_yhist.spines['right'].set_linewidth(2)
        ax_yhist.spines['top'].set_linewidth(2)
        ax_xhist.set_xlim(ax_main.get_xlim())
        ax_yhist.set_ylim(ax_main.get_ylim())
        if log:
            ax_xhist.set_xscale('log')
            ax_yhist.set_yscale('log')
    # Bold ticks and frame
    ax_main.tick_params(axis='both', which='major', labelsize=10)
    for tick in ax_main.xaxis.get_major_ticks() + ax_main.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')

    for spine in ax_main.spines.values():
        spine.set_linewidth(2)


def plot_scatter_hist_all(x_LMC, y_LMC,xerr=[],yerr=[],col=[],lab=[],marker=[],size=[],fit=[],lab_fit=[],
                      xlabel=r'Log($\mathbf{N_{HI,CNM}+N_{HI,WNM}(cm^{-2})}$)',ylabel=r'Log($\mathbf{f_{CNM}}$)',
                      hist=True,log=False,contour=False,xlog=False,ylog=False,pdf=False,figsize0=(8, 7)
                      ,xrange=[-1,20]):
        # Setup figure with gridspec
    fig = plt.figure(figsize=figsize0, dpi=300)
    if hist:
        gs = gridspec.GridSpec(4, 4, wspace=0.1, hspace=0.1)
        # Main scatter plot
        ax_main = plt.subplot(gs[1:, :-1])
        ax_xhist = plt.subplot(gs[0, :-1], sharex=ax_main)
        ax_yhist = plt.subplot(gs[1:, -1], sharey=ax_main)
    else:
        ax_main = plt.subplot()

    # Main scatt
    
    for i in range(len(xerr)):
        if len(xerr[i])==0:
            xerr[i] =np.zeros_like(x_LMC[i])
    for i in range(len(yerr)):
        if len(yerr)==0:
            yerr[i] =np.zeros_like(y_LMC[i])
    #    xerr[i] = 0 if len(xerr[i]) == 0 else xerr
    #for i in range(len(yerr)):
    #    yerr[i] = 0 if len(yerr[i]) == 0 else yerr

    #if hist:
    if pdf:
        lab_hist='PDF'
    else:
        lab_hist='Counts'

                
    for i in range(len(x_LMC)):
        if np.mean(xerr[i])==0:
            xe_=None
        else:
            xe_=xerr[i]
        ax_main.errorbar(x_LMC[i], y_LMC[i], xerr=xe_, yerr=yerr[i], ecolor=col[i],marker=marker[i],
             elinewidth=0.5, capsize=0,c=col[i],alpha=0.2,fmt='none')
        ax_main.scatter(x_LMC[i], y_LMC[i], s=size[i], c=col[i], alpha=0.45, linewidth=0.5, label=lab[i],marker=marker[i],)
        #print(len(fit[i]))
        if len(fit[i])>0:
            x_fit=fit[i][0]
            y_fit=fit[i][1]
            ax_main.plot(x_fit, y_fit, color=col[i],  label=lab_fit[i])
        
        x_min = min((xi + xrange[0]*ei).min() for xi, ei in zip(x_LMC, xerr))
        x_max = max((xi + xrange[1]*ei).max() for xi, ei in zip(x_LMC, xerr))

            
        ax_main.set_xlim(x_min, x_max)

        print(ax_main.get_xlim())

        if contour: 
            plot_density_contours(x_LMC[i], y_LMC[i], ax_main, c=col[i],log=log)

        
        if hist:
            if xlog:
                bins_x = np.logspace(np.log10(min(np.concatenate(x_LMC))),np.log10(max(np.concatenate(x_LMC))), 15)
            else:
                bins_x = np.linspace(min(np.concatenate(x_LMC)),max(np.concatenate(x_LMC)), 15)
            if ylog:
                bins_y = np.logspace(np.log10(min(np.concatenate(y_LMC))),np.log10(max(np.concatenate(y_LMC))), 15)
            else:
                bins_y = np.linspace(min(np.concatenate(y_LMC)),max(np.concatenate(y_LMC)), 15)
           # print(bins_x,bins_y)
            # his=np.log10(x_LMC[i]) if xlog else x_LMC[i]
            # ax_xhist.hist(his,bins=15, color=col[i], alpha=0.6, density=pdf, histtype='step', edgecolor=col[i], linewidth=2)
           
            ax_xhist.hist(x_LMC[i], bins=bins_x, color=col[i], alpha=0.6, density=pdf, histtype='step', edgecolor=col[i], linewidth=2)
            ax_xhist.axvline(np.median(x_LMC[i]), color=col[i], linestyle='--', linewidth=1.5)
            ax_xhist.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False,)
            ax_xhist.set_ylabel(lab_hist, fontsize=10, fontweight='bold')
            for label in ax_xhist.get_xticklabels() + ax_xhist.get_yticklabels():
                label.set_fontweight('bold')
                label.set_fontsize(10)
            ax_xhist.spines['left'].set_linewidth(2)
            ax_xhist.spines['bottom'].set_linewidth(2)
            ax_xhist.spines['right'].set_linewidth(2)
            ax_xhist.spines['top'].set_linewidth(2)
            #if ylog:
            #his=np.log10(y_LMC[i]) if ylog else y_LMC[i]
            #ax_yhist.hist(his,bins=15,orientation='horizontal', color=col[i], alpha=0.6, density=pdf, histtype='step', edgecolor=col[i], linewidth=2)
            ax_yhist.hist(y_LMC[i], bins=bins_y, orientation='horizontal', color=col[i], alpha=0.6, density=pdf, histtype='step', edgecolor=col[i], linewidth=2)
            ax_yhist.axhline(np.median(y_LMC[i]), color=col[i], linestyle='--', linewidth=1.5)
           # ax_yhist.xaxis.tick_top()
           # ax_yhist.xaxis.set_label_position("top")
            ax_yhist.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
            ax_yhist.set_xlabel(lab_hist, fontsize=10, fontweight='bold')
            for label in ax_yhist.get_xticklabels() + ax_yhist.get_yticklabels():
                label.set_fontweight('bold')
                label.set_fontsize(10)
            ax_yhist.spines['left'].set_linewidth(2)
            ax_yhist.spines['bottom'].set_linewidth(2)
            ax_yhist.spines['right'].set_linewidth(2)
            ax_yhist.spines['top'].set_linewidth(2)
            
            #print(ax_main.get_ylim())
            #ax_xhist.set_xlim((np.log10(ax_main.get_xlim())[0],np.log10(ax_main.get_xlim())[1]))
            #ax_yhist.set_ylim((np.log10(ax_main.get_ylim())[0],np.log10(ax_main.get_ylim())[1]))
            ax_xhist.set_xlim(ax_main.get_xlim())
            ax_yhist.set_ylim(ax_main.get_ylim())
            if xlog:
                ax_xhist.set_xscale('log')
            if ylog:
                ax_yhist.set_yscale('log')

            
    # Bold ticks and frame
    
    ax_main.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax_main.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax_main.legend(prop={'size': 10, 'weight': 'bold'})
    
    if xlog:
        ax_main.set_xscale('log')
    if ylog:
        ax_main.set_yscale('log')
    ax_main.tick_params(axis='both', which='major', labelsize=10)
    for tick in ax_main.xaxis.get_major_ticks() + ax_main.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')

    for spine in ax_main.spines.values():
        spine.set_linewidth(2)
        


def fraction_hist(Ts, NHI, bins=30, Ts_range=(1, 3000), ax=None, label='LMC', color='black'):
    """
    Plot fractional distribution of HI column density as a function of spin temperature (Ts).

    Parameters:
        Ts (array): Spin temperatures (K).
        NHI (array): Corresponding HI column densities (cm^-2).
        bins (int): Number of bins (log-spaced).
        Ts_range (tuple): Min and max Ts for binning.
        ax (matplotlib.axes): Optional existing axis to plot on.
        label (str): Label for legend.
        color (str): Color for the line and fill.

    Returns:
        bin_centers, fraction : x and y values plotted.
    """
    Ts = np.asarray(Ts)
    NHI = np.asarray(NHI)
    
    # Clean input: exclude NaNs and non-positive values
    mask = (~np.isnan(Ts)) & (~np.isnan(NHI)) & (Ts > 0) & (NHI > 0)
    Ts = Ts[mask]
    NHI = NHI[mask]
    
    # Log-spaced bins
    log_bins = np.logspace(np.log10(Ts_range[0]), np.log10(Ts_range[1]), bins + 1)
    bin_centers = np.sqrt(log_bins[:-1] * log_bins[1:])
    
    # Bin the NHI values by Ts
    bin_idx = np.digitize(Ts, log_bins) - 1
    NHI_bin = np.zeros(bins)
    for i in range(len(Ts)):
        if 0 <= bin_idx[i] < bins:
            NHI_bin[bin_idx[i]] += NHI[i]
    
    # Normalize to get fractional contribution
    total = np.sum(NHI_bin)
    #fraction = NHI_bin / total if total > 0 else np.zeros_like(NHI_bin)
    bin_widths = np.diff(log_bins)
    fraction = NHI_bin / bin_widths / total  # dN(HI)/dTs
    
    # Plotting
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    
    ax.step(bin_centers, fraction, where='mid', label=label, color=color, lw=2)
    ax.fill_between(bin_centers, fraction, step='mid', color=color, alpha=0.1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\mathbf{T_s}$ [K]', fontsize=12,fontweight='bold')
    ax.set_ylabel(r'Gas Fraction $\mathbf{dN(HI)/dT_s}$', fontsize=12,fontweight='bold')
    ax.legend()
    ax.tick_params(labelsize=10)
    #ax.set_ylim(1e-4, 1)  # reasonable default for HI fractions
    # Bold ticks and frame
    ax.tick_params(axis='both', which='major', labelsize=10)
    for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')

    for spine in ax.spines.values():
        spine.set_linewidth(2)
    
    return bin_centers, fraction
        
        
def fraction_hist_bootstrap(Ts, Ts_err, NHI, NHI_err, bins=30, Ts_range=(10, 3000), trials=1000, ax=None, label='LMC', color='black'):
    Ts = np.asarray(Ts)
    Ts_err = np.asarray(Ts_err)
    NHI = np.asarray(NHI)
    NHI_err = np.asarray(NHI_err)

    # Initial clean: enforce Ts > 10
    mask = (
        (~np.isnan(Ts)) & (~np.isnan(NHI)) & 
        (~np.isnan(Ts_err)) & (~np.isnan(NHI_err)) & 
        (Ts >= 0) & (NHI > 0)
    )
    Ts, Ts_err, NHI, NHI_err = Ts[mask], Ts_err[mask], NHI[mask], NHI_err[mask]

    log_bins = np.logspace(np.log10(Ts_range[0]), np.log10(Ts_range[1]), bins + 1)
    bin_centers = np.sqrt(log_bins[:-1] * log_bins[1:])
    all_fractions = []

    for _ in range(trials):
        Ts_samp = np.random.normal(Ts, Ts_err)
        NHI_samp = np.random.normal(NHI, NHI_err)

        m = (Ts_samp >= 0) & (NHI_samp > 0)
        Ts_s, NHI_s = Ts_samp[m], NHI_samp[m]

        bin_idx = np.digitize(Ts_s, log_bins) - 1
        NHI_bin = np.zeros(bins)
        for i in range(len(Ts_s)):
            if 0 <= bin_idx[i] < bins:
                NHI_bin[bin_idx[i]] += NHI_s[i]
        total = np.sum(NHI_bin)
        frac = NHI_bin / total if total > 0 else np.zeros_like(NHI_bin)
        all_fractions.append(frac)

    all_fractions = np.array(all_fractions)
    frac_med = np.median(all_fractions, axis=0)
    frac_lo = np.percentile(all_fractions, 15.9, axis=0)
    frac_hi = np.percentile(all_fractions, 84.1, axis=0)
    
    bin_centers2 = np.concatenate([[bin_centers[0]], bin_centers, [bin_centers[-1]]])
    frac_med = np.concatenate([[0], frac_med, [0]])

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4), dpi=150)

    ax.step(bin_centers2, frac_med, where='mid', label=label, color=color, lw=2)
    ax.fill_between(bin_centers, frac_lo, frac_hi, step='mid', color=color, alpha=0.3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\mathbf{T_s}$ [K]', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'Gas Fraction $\mathbf{dN(HI)/dT_s}$', fontsize=12, fontweight='bold')
    ax.set_ylim(1e-4, 1)
    ax.legend()
    ax.tick_params(labelsize=10)
    for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    return bin_centers, frac_med, frac_lo, frac_hi




def bootstrap_linear_fit(x, x_err, y, y_err, n_trials=1000, num_points=100):
    """
    Bootstrap linear fit with Gaussian error perturbations.

    Parameters:
    - x, x_err: input x and its 1-sigma error
    - y, y_err: input y and its 1-sigma error
    - n_trials: number of bootstrap trials
    - num_points: number of x-points for fit line

    Returns:
    - x_fit: x axis values (linspace)
    - y_med: median y values from fits
    - y_lower: 16th percentile y values (lower bound)
    - y_upper: 84th percentile y values (upper bound)
    """
    # Define x values to evaluate the fit
    x_fit = np.linspace(np.nanmin(x), np.nanmax(x), num_points)
    y_fits = np.zeros((n_trials, num_points))

    for i in range(n_trials):
        # Randomly perturb x and y with Gaussian errors
        x_sample = x + np.random.normal(0, x_err)
        y_sample = y + np.random.normal(0, y_err)

        # Linear fit
        try:
            coeff = np.polyfit(x_sample, y_sample, deg=1)
            y_fit = np.polyval(coeff, x_fit)
        except np.linalg.LinAlgError:
            y_fit = np.full_like(x_fit, np.nan)

        y_fits[i] = y_fit

    # Compute percentiles
    y_med = np.nanmedian(y_fits, axis=0)
    y_lower = np.nanpercentile(y_fits, 16, axis=0)
    y_upper = np.nanpercentile(y_fits, 84, axis=0)

    return x_fit, y_med, y_lower, y_upper





def setup_subplot(ax, wcs_cut, data, cmap, vmin, vmax, xlabel, ylabel, clabel,scatter_data=None, scatter_props=None,
                 contour=[2e21]):
    """
    Set up the subplot with image, grid, and scatter if needed.
    """
    ax.set_xlabel(xlabel, fontsize=6,labelpad=1)
    ax.set_ylabel(ylabel, fontsize=6,labelpad=0)
    lon = ax.coords[0]
    lat = ax.coords[1]
    lon.set_ticks(spacing=7 * u.deg, color='white')
    lat.set_ticks(spacing=2 * u.deg, color='white')
    ax.coords.grid(linewidth=0.2, linestyle='solid')
    ax.tick_params(axis='y', which='major', labelsize=6, pad=-2)
    ax.tick_params(axis='x', which='major', labelsize=6, pad=-1)
    
    sc = plt.scatter(**scatter_data, **scatter_props)
    if len(contour)>0:
        y=np.nan_to_num(data,nan=0)
        sigma = [3,3]
        y = sp.ndimage.filters.gaussian_filter(y, sigma, mode='constant')
        contour_levels = contour
        ax.contour(y, levels=contour_levels, colors='tab:blue', transform=ax.get_transform(wcs_cut),
                    linewidths=0.4,alpha=0.5)
    img = plt.imshow(data, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
    
    if shell:
        SGS_wcs= wcs.WCS(SGS_fit[0].header)
        SGS_wcs = SGS_wcs.sub([WCSSUB_CELESTIAL])
        # Reproject SGS_mask to match NHI WCS and shape
        SGS_reprojected, _ = reproject_interp((SGS_mask, SGS_wcs), lmc_wcs, shape_out=data.shape)
        y=SGS_reprojected
        y=np.nan_to_num(y,nan=0)
        contour_levels = [1]
        ax.contour(y, colors='blue', linewidths=0.4,alpha=0.08)
        for m in range(len(Ra_shell_g)):
            circle = SphericalCircle((Ra_shell_g[m]*u.deg, Dec_shell_g[m]*u.deg), radius_shell_LMC_pc[m]*u.deg,
                                    edgecolor='blue', 
                            facecolor='none', 
                                transform=ax.get_transform('world'),lw=.4,alpha=0.4)
            ax.add_patch(circle)

    # Create a colorbar above the subplot
    cax = ax.figure.add_axes([ax.get_position().x0, ax.get_position().y1 + 0.005, 
                              ax.get_position().width, 0.02])  # Custom position
    cbar = plt.colorbar(img, cax=cax, orientation="horizontal")

    # Add a label to the colorbar
    cbar.set_label(clabel, fontsize=8)
    cbar.ax.xaxis.set_ticks_position('top')
    cbar.ax.xaxis.set_label_position('top')

    if scatter_data:
       
        return sc
    return None

def add_colorbar(ax, sc, ticks, title, color='black'):
    """
    Add a horizontal colorbar to the current axis.
    """
    axins1 = inset_axes(ax, width="30%", height="4%", loc=4, borderpad=1)
    cb = plt.colorbar(sc, cax=axins1, orientation="horizontal", ticks=ticks)
    cb.ax.tick_params(colors=color, labelsize=6, size=0, color=color, width=1.5)  # width makes the tick lines bold
    for label in cb.ax.get_xticklabels():
        label.set_fontweight('bold')  # Set tick labels to bold
        
    #cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, size=0, color=color)
    cb.ax.set_title(title, fontsize=9, loc='center', color=color,fontweight='bold',pad=1.5)
    cb.outline.set_visible(True)  # Make sure the outline is visible
    cb.outline.set_edgecolor('black')  # Set the edge color to black
    cb.outline.set_linewidth(0.4)  # Set the width of the black boundary

def add_size_legend(ax, size_labels, title, color, ncol=3, p=1):
    """
    Add a size legend to the axis.
    """
    if p==1:
        #size_labels = [f'{(v-1)/50:.2f}'for v in size_values]
        size_values = [v*50+1 for v in size_labels]
    elif p==3:
        #size_labels = [f'{(v-1)/3:.2f}' for v in size_values]
        size_values = [v*3+1 for v in size_labels]
    else:
        #size_labels = [f'{(v-1)/2}' for v in size_values]
        size_values = [v*2+1 for v in size_labels]

    handles = [Line2D([0], [0], marker='o', color='w', linestyle='None', label=label,
                      markersize=np.sqrt(size), markerfacecolor='None',
                      alpha=1, markeredgewidth=0.6, markeredgecolor='black')
               for size, label in zip(size_values, size_labels)]
    
    legend = ax.legend(handles=handles, title=title, loc='upper right', fontsize=6, title_fontsize=7,
                       frameon=True, labelspacing=0.5, handletextpad=0.5, borderpad=0)
    plt.setp(legend.get_texts(), color=color)
    plt.setp(legend.get_title(), color=color)
    
    

def bootstrap_mean_median(values, errors, n_boot=1000, random_state=None):
    """
    Bootstrap mean and median with measurement uncertainties.

    Parameters
    ----------
    values : array-like
        Measured values
    errors : array-like
        1-sigma uncertainties for each value
    n_boot : int
        Number of bootstrap iterations
    random_state : int or None
        Random seed

    Returns
    -------
    mean_boot : ndarray
        Bootstrap mean distribution
    median_boot : ndarray
        Bootstrap median distribution
    """
    rng = np.random.default_rng(random_state)

    values = np.asarray(values)
    errors = np.asarray(errors)
    n = len(values)

    mean_boot = np.empty(n_boot)
    median_boot = np.empty(n_boot)

    for i in range(n_boot):
        # 1. Perturb data by uncertainties
        perturbed = rng.normal(values, errors)

        # 2. Resample with replacement
        sample = rng.choice(perturbed, size=n, replace=True)

        # 3. Compute statistics
        mean_boot[i] = np.mean(sample)
        median_boot[i] = np.median(sample)

    return mean_boot, median_boot





def r2_log_relation(x, y):
    """
    Compute R^2 for log10(y) vs log10(x).
    x, y must be positive arrays.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    m = (x > 0) & (y > 0)
    lx = np.log10(x[m]).reshape(-1, 1)
    ly = np.log10(y[m])

    model = LinearRegression().fit(lx, ly)
    r2 = model.score(lx, ly)  # R^2

    return r2, model.coef_[0], model.intercept_

