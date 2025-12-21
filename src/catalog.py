from astroquery.gaia import Gaia

def query_gaia(RA0, DEC0, FOV_X, FOV_Y, mag_lim=10):
    """
    Query Gaia DR3 catalog for given pointing and FoV.
    """
    ra_min = (RA0 - FOV_X / 2) % 360
    ra_max = (RA0 + FOV_X / 2) % 360
    dec_min = DEC0 - FOV_Y / 2
    dec_max = DEC0 + FOV_Y / 2

    query = f"""
    SELECT ra, dec, phot_g_mean_mag
    FROM gaiadr3.gaia_source
    WHERE ra BETWEEN {ra_min} AND {ra_max}
      AND dec BETWEEN {dec_min} AND {dec_max}
      AND phot_g_mean_mag < {mag_lim}
    """

    job = Gaia.launch_job(query)
    return job.get_results().to_pandas()
