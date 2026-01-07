from datetime import date
import numpy as np
from numpy.core import datetime64
import pandas as pd
import scipy.ndimage as ndimage
import xarray as xr
# logs
import logging

logger = logging.getLogger(__name__)
# logger.setLevel(logging.DEBUG)
logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)

# parallel computing
try:
    import dask
except:
    logger.warning(
        "Dask is not installed in your python environment. Xarray Dataset parallel computing will not work.")


class Contrack(object):
    num_of_contrack = 0  # number of instances initiated
    _feb29 = 60

    def __init__(self, filename="", ds=None, date_start=[1959, 1, 1], date_end=[2021, 12, 31], **kwargs):
        """The constructor for contrack class. Initialize a contrack instance.

        If filename is given, try to load it directly.
        Arguments to the load function can be passed as key=value argument.
        Parameters
        ----------
            filename : string
                Datapath + filename.nc
            ds : dataset
                xarray dataset
        """
        self.date_start = date_start
        self.date_end = date_end
        if not filename:
            if ds is None:
                self.ds = None
            else:
                self.ds = ds
            return

        try:
            self.ds = None
            self.read(filename, **kwargs)
        except (OSError, IOError, RuntimeError):
            try:
                self.read(filename, **kwargs)
            except Exception:
                raise IOError("Unkown fileformat. Known formats are netcdf.")

        Contrack.num_of_contrack += 1

    def __repr__(self):
        try:
            string = "\
            Xarray dataset with {} time steps. \n\
            Available fields: {}".format(
                self.ntime, ", ".join(self.variables)
            )
        except AttributeError:
            # Assume it's an empty Blocking()
            string = "\
            Empty contrack container.\n\
            Hint: use read() to load data."
        return string

    def __str__(self):
        return 'Class {}: \n{}'.format(self.__class__.__name__, self.ds)

    def __len__(self):
        return len(self.ds)

    def __getattr__(self, attr):
        if attr in self.__dict__:
            return getattr(self, attr)
        return getattr(self.ds, attr)

    def __getitem__(self, key):
        return self.ds[key]

    @property
    def ntime(self):
        """Return the number of time steps"""
        if len(self.ds.dims) != 3:
            logger.warning(
                "\nBe careful with the dimensions, "
                "you want dims = 3 and shape:\n"
                "(latitude, longitude, time)"
            )
            return self.ds.dims[self._get_name_time()]
        return self.ds.dims[self._get_name_time()]

    @property
    def nlatitude(self):
        """Return the number of latitude"""
        return self.ds.dims[self._get_name_latitude()]

    @property
    def nlongitude(self):
        """Return the number of longitude"""
        return self.ds.dims[self._get_name_longitude()]

    @property
    def variables(self):
        """Return the names of the variables"""
        return list(self.ds.data_vars)

    @property
    def dimensions(self):
        """Return the names of the dimensions"""
        return list(self.ds.dims)

    @property
    def grid(self):
        """Return the number of longitude and latitude grid"""
        if len(self.ds.dims) != 3:
            logger.warning(
                "\nBe careful with the dimensions, "
                "you want dims = 3 and shape:\n"
                "(latitude, longitude, time)"
            )
            return None
        string = "\
        latitude: {} \n\
        longitude: {}".format(
            self.ds.dims[self._get_name_latitude(
            )], self.ds.dims[self._get_name_longitude()]
        )
        print(string)

    @property
    def dataset(self):
        """Return the dataset"""
        return self.ds

    # ----------------------------------------------------------------------------
    # Read / Import / Save data

    def read(self, filename, **kwargs):
        """
        Reads a file into a xarray dataset.

        Parameters
        ----------
            filename : string
                Valid path + filename
        """
        if self.ds is None:
            self.ds = xr.open_dataset(filename, **kwargs)
            logger.debug('read: {}'.format(self.__str__))
        else:
            errmsg = 'contrack() is already set!'
            raise ValueError(errmsg)

    def read_xarray(self, ds):
        """
        Read an existing xarray data set.

        Parameter:
        ----------
            ds: data set
                Valid xarray data set.
        """
        if self.ds is None:
            if not isinstance(ds, xr.core.dataset.Dataset):
                errmsg = 'ds has to be a xarray data set!'
                raise ValueError(errmsg)
            self.ds = ds
            logger.debug('read_xarray: {}'.format(self.__str__))
        else:
            errmsg = 'contrack() is already set!'
            raise ValueError(errmsg)

    # ---------------------------------------------------------------------------
    # calculation

    def _timevector(self):
        '''
        Generated daily time vector, along with year, month, day, day-of-year,
        and full date information, given start and and date. Format is a 3-element
        list so that a start date of 3 May 2005 is specified date_start = [2005,5,3]
        Note that day-of year (doy) is [0 to 59, 61 to 366] for non-leap years and [0 to 366]
        for leap years.
        returns: t, dates, T, year, month, day, doy
        '''
        # Time vector
        self._t = np.arange(date(self.date_start[0], self.date_start[1], self.date_start[2]).toordinal(),
                            date(self.date_end[0], self.date_end[1], self.date_end[2]).toordinal() + 1)
        self._T = len(self._t)
        # Date list
        self._dates = [date.fromordinal(tt.astype(int)) for tt in self._t]
        # Vectors for year, month, day-of-month
        self._year = np.zeros(self._T)
        self._month = np.zeros(self._T)
        self._day = np.zeros(self._T)
        for tt in range(self._T):
            self._year[tt] = date.fromordinal(self._t[tt]).year
            self._month[tt] = date.fromordinal(self._t[tt]).month
            self._day[tt] = date.fromordinal(self._t[tt]).day
        self._year = self._year.astype(int)
        self._month = self._month.astype(int)
        self._day = self._day.astype(int)
        # Leap-year baseline for defining day-of-year values
        year_leapYear = 2012  # This year was a leap-year and therefore doy in range of 1 to 366
        t_leapYear = np.arange(date(year_leapYear, 1, 1).toordinal(), date(
            year_leapYear, 12, 31).toordinal() + 1)
        dates_leapYear = [date.fromordinal(tt.astype(int)) for tt in t_leapYear]
        month_leapYear = np.zeros((len(t_leapYear)))
        day_leapYear = np.zeros((len(t_leapYear)))
        doy_leapYear = np.zeros((len(t_leapYear)))
        for tt in range(len(t_leapYear)):
            month_leapYear[tt] = date.fromordinal(t_leapYear[tt]).month
            day_leapYear[tt] = date.fromordinal(t_leapYear[tt]).day
            doy_leapYear[tt] = t_leapYear[tt] - \
                               date(date.fromordinal(t_leapYear[tt]).year, 1, 1).toordinal() + 1
        # Calculate day-of-year values
        self._doy = np.zeros((self._T))
        for tt in range(self._T):
            self._doy[tt] = doy_leapYear[(month_leapYear == self._month[tt]) * (day_leapYear == self._day[tt])]
        self._doy = self._doy.astype(int)

    @staticmethod
    def calcu_thresh_gufunc(tt0, da, len_time, window_half, percentile):
        tt = np.array([])
        for w in range(-window_half, window_half + 1):
            tt = np.append(tt, tt0 + w)
        tt = tt[tt >= 0]
        tt = tt[tt < len_time]
        thresh_dayofyear = np.nanpercentile(da[:, :, tt.astype(int)], percentile, axis=-1)
        return thresh_dayofyear

    def calcu_thresh(self, tt0, da, len_time, window_half, percentile):
        return xr.apply_ufunc(
            self.calcu_thresh_gufunc,
            tt0,
            da,
            len_time,
            window_half,
            percentile,
            input_core_dims=[[], ['time'], [], [], []],
            dask="parallelized",
            output_dtypes=[float],
        )

    @staticmethod
    def calcu_climatology_gufunc(tt0, da, len_time, window_half):
        tt = np.array([])
        for w in range(-window_half, window_half + 1):
            tt = np.append(tt, tt0 + w)
        tt = tt[tt >= 0]
        tt = tt[tt < len_time]
        climatology_dayofyear = np.nanmean(da[:, :, tt.astype(int)], axis=-1)
        return climatology_dayofyear

    def calcu_climatology(self, tt0, da, len_time, window_half):
        return xr.apply_ufunc(
            self.calcu_climatology_gufunc,
            tt0,
            da,
            len_time,
            window_half,
            input_core_dims=[[], ['time'], [], []],
            dask="parallelized",
            output_dtypes=[float],
        )

    @staticmethod
    def _ismember(a, b):
        tf = np.array([i in b for i in a])
        index = np.array([(np.where(b == i))[0][-1] if t else 0 for i, t in zip(a, tf)])
        return tf, index

    @staticmethod
    def _runavg(ts, w):
        '''

        Performs a running average of an input time series using uniform window
        of width w. This function assumes that the input time series is periodic.

        Inputs:

        ts            Time series [1D numpy array]
        w             Integer length (must be odd) of running average window

        Outputs:

        ts_smooth     Smoothed time series

        Written by Eric Oliver, Institue for Marine and Antarctic Studies, University of Tasmania, Feb-Mar 2015

        '''
        # Original length of ts
        N = len(ts)
        # make ts three-fold periodic
        ts = np.append(ts, np.append(ts, ts))
        # smooth by convolution with a window of equal weights
        ts_smooth = np.convolve(ts, np.ones(w) / w, mode='same')
        # Only output central section, of length equal to the original length of ts
        ts = ts_smooth[N:2 * N]

        return ts

    # ----------------------------------------------------------------------------

    def calc_anom(self, variable, smooth=2, window=31, window_half=5, clim=None):#这里添加了window_half属性
        # Set up dimensions
        logger.info("Set up dimensions...")
        if hasattr(self, '_time_name'):
            # print names
            logger.info(
                "Calculate Anomaly"
            )
            pass
        else:
            self.set_up()

        climatology = np.nan * np.zeros((366, self.nlatitude, self.nlongitude))
        for d in range(1, 367):
            if d == self._feb29:
                continue
            tt0 = np.where(self._doy == d)[0]
            if len(tt0) == 0:
                continue
            r = self.calcu_climatology(
                tt0=tt0, da=self.ds[variable], len_time=self.ntime, window_half=window_half)#注意ΔT定义不需要平滑，这里window_half改成默认值0了。
            climatology[d - 1, :, :] = r.compute()
        # special case for feb29
        climatology[self._feb29 - 1, :, :] = 0.5 * climatology[self._feb29 - 2, :, :] + 0.5 * climatology[self._feb29,
                                                                                              :, :]

        climatology_da = xr.DataArray(data=climatology,
                                      dims=['dayofyear', self._latitude_name,
                                            self._longitude_name],
                                      coords={
                                          self._latitude_name: self.ds[self._latitude_name],
                                          self._longitude_name: self.ds[self._longitude_name],
                                          'dayofyear': range(1, 367)
                                      },
                                      attrs=dict(
                                          description='The climatology of %s' % variable),
                                      )
        climatology_rolling = xr.apply_ufunc(self._runavg, climatology_da, window,
                                             input_core_dims=[["dayofyear"], []],
                                             output_core_dims=[["dayofyear"]],
                                             vectorize=True)
        # set order of dimension to (time,lat,lon)
        climatology_rolling = climatology_rolling.transpose(
            'dayofyear', self._latitude_name, self._longitude_name)

        self.ds['clim'] = xr.Variable(
            self.ds[variable].dims,
            climatology_rolling[self._doy.astype(int) - 1, :, :],
            attrs={
                # 'units': self.ds[variable].attrs['units'],
                'long_name': 'Climatology',
                'history': ' '.join([
                    'Calculated from {} with input attributes:',
                    'climatology = {}.'])
                .format(variable, clim)}
        )

        self.ds['anom'] = xr.Variable(
            self.ds[variable].dims,
            (self.ds[variable].values - climatology_rolling[self._doy.astype(int) - 1, :, :]
             ).rolling(dayofyear=smooth, center=True).mean(),
            attrs={
                # 'units': self.ds[variable].attrs['units'],
                'long_name': 'Anomaly',
                'history': ' '.join([
                    'Calculated from {} with input attributes:',
                    'smoothing time steps = {},',
                    'climatology = {}.'])
                .format(variable, smooth, clim)}
        )
        logger.info('Calculating Anomaly .. Done')

    def calc_thresh(self, variable, percentile, window_half=5, window=31):
        if hasattr(self, '_time_name'):
            # print names
            logger.info("Calculate Thresh")
            pass
        else:
            self.set_up()

        thresh = np.nan * np.zeros((366, self.nlatitude, self.nlongitude))
        for d in range(1, 367):
            if d == self._feb29:
                continue
            tt0 = np.where(self._doy == d)[0]
            if len(tt0) == 0:
                continue
            r = self.calcu_thresh(tt0, self.ds[variable], self.ntime, window_half, percentile)
            thresh[d - 1, :, :] = r.compute()
        # special case for feb29
        thresh[self._feb29 - 1, :, :] = 0.5 * thresh[self._feb29 - 2, :, :] + 0.5 * thresh[self._feb29, :, :]

        thresh_da = xr.DataArray(data=thresh,
                                 dims=['dayofyear', self._latitude_name,
                                       self._longitude_name],
                                 coords={
                                     self._latitude_name: self.ds[self._latitude_name],
                                     self._longitude_name: self.ds[self._longitude_name],
                                     'dayofyear': range(1, 367)
                                 },
                                 attrs=dict(
                                     description='The thresh of %s' % variable),
                                 )
        thresh_rolling = xr.apply_ufunc(self._runavg, thresh_da, window,
                                        input_core_dims=[["dayofyear"], []],
                                        output_core_dims=[["dayofyear"]],
                                        vectorize=True)
        thresh_rolling = thresh_rolling.transpose('dayofyear', self._latitude_name, self._longitude_name)
        thresh_rolling = thresh_rolling[self._doy.astype(int) - 1, :, :]
        thresh_rolling = thresh_rolling.rename({"dayofyear": self._time_name})
        thresh_rolling[self._time_name] = self.ds[self._time_name].values
        self.ds['thresh'] = thresh_rolling
        logger.info('Calculating Thresh .. Done')

    def make_exceed_bool(self, variable, gt_or_lt="gt"):

        exceed = self.ds[variable] - self.ds["thresh"]
        if gt_or_lt == "gt":
            exceed *= 1
        elif gt_or_lt == "lt":
            exceed *= -1
        self.ds['exceed_bool'] = xr.where(exceed > 0, 1, 0)

        logger.info('Make Exceed bool .. Done')

    # Set up / Check dimensions

    def set_up(self,
               time_name=None,
               longitude_name=None,
               latitude_name=None,
               force=False,
               write=True
               ):
        """
        Prepares the dataset for contour tracking. Does consistency checks
        and tests if all required information is available. Sets (automatically
        or manually) internal variables and dimensions.
        Parameters
        ----------
            time_name : string, optional
                Name of time dimension. The default is None.
            longitude_name : string, optional
                Name of longitude dimension. The default is None.
            latitude_name : string, optional
                Name of latitude dimension. The default is None.
            force=False: bool, optional
                Skip some consistency checks.
            write=True: bool, optional
                Print name of dimensions.
        Returns
        -------
            None.
        """

        # set dimensions
        if time_name is None:
            self._time_name = self._get_name_time()
        else:
            self._time_name = time_name
        if longitude_name is None:
            self._longitude_name = self._get_name_longitude()
        else:
            self._longitude_name = longitude_name
        if latitude_name is None:
            self._latitude_name = self._get_name_latitude()
        else:
            self._latitude_name = latitude_name

        # set resolution
        if (self._longitude_name and self._latitude_name) is not None:
            self._dlon = self._get_resolution(self._longitude_name, force=force)
            self._dlat = self._get_resolution(self._latitude_name, force=force)

        if self._time_name is not None:
            self._dtime = self._get_resolution(self._time_name, force=force)

        # print names
        if write:
            logger.info(
                "\n time: '{}'\n"
                " longitude: '{}'\n"
                " latitude: '{}'\n".format(
                    self._time_name,
                    self._longitude_name,
                    self._latitude_name)
            )

        self._calc_weight_grid()
        self._timevector()

    def _get_name_time(self):
        """
        check for 'time' dimension and return name
        """
        # check unit
        for dim in self.ds.dims:
            if (('units' in self.ds[dim].attrs and
                 'since' in self.ds[dim].attrs['units']) or
                    ('units' in self.ds[dim].encoding and
                     'since' in self.ds[dim].encoding['units']) or
                    dim in ['time']):
                return dim
        # check dtype
        for dim in self.ds.variables:
            try:
                var = self.ds[dim].data[0]
            except IndexError:
                var = self.ds[dim].data
            if isinstance(var, datetime64):
                return dim
                # no 'time' dimension found
        logger.warning(
            "\n 'time' dimension (dtype='datetime64[ns]') not found."
        )
        return None

    def _get_name_longitude(self):
        """
        check for 'longitude' dimension and return name
        """
        for dim in self.ds.dims:
            if (('units' in self.ds[dim].attrs and
                 self.ds[dim].attrs['units'] in ['degree_east', 'degrees_east']) or
                    dim in ['lon', 'longitude', 'x']):
                return dim
        # no 'longitude' dimension found
        logger.warning(
            "\n 'longitude' dimension (unit='degrees_east') not found."
        )
        return None

    def _get_name_latitude(self):
        """
        check for 'latitude' dimension and return name
        """
        for dim in self.ds.dims:
            if (('units' in self.ds[dim].attrs and
                 self.ds[dim].attrs['units'] in ['degree_north', 'degrees_north']) or
                    dim in ['lat', 'latitude', 'y']):
                return dim
        # no 'latitude' dimension found
        logger.warning(
            "\n 'latitude' dimension (unit='degrees_north') not found."
        )
        return None

    def _get_resolution(self, dim, force=False):
        """
        set spatial (lat/lon) and temporal (time) resolution
        """
        # time dimension in hours
        if dim == self._time_name:
            try:
                var = self.ds[dim].to_index()
                delta = np.unique((self.ds[dim].to_index()[1:] - self.ds[dim].to_index()[:-1]).astype('timedelta64[s]'))
            except AttributeError:  # dates outside of normal range
                # we can still move on if the unit is "days since ..."
                if ('units' in self.ds[dim].attrs and
                        'days' in self.ds[dim].attrs['units']):
                    var = self.ds[dim].data
                    delta = np.unique(var[1:] - var[:-1])
                else:
                    errmsg = 'Can not decode time with unit {}'.format(
                        self.ds[dim].attrs['units'])
                    raise ValueError(errmsg)
        # lat/lon dimension in Degree
        else:
            delta = abs(np.unique((
                    self.ds[dim].data[1:] -
                    self.ds[dim].data[:-1])
            ))
        # check resolution
        if len(delta) > 1:
            errmsg = 'No regular grid found for dimension {}.\n\
            Hint: use set_up(force=True).'.format(dim)
            if force and dim != self._time_name:
                logging.warning(errmsg)
                logmsg = ' '.join(['force=True: using mean of non-equidistant',
                                   'grid {}'.format(delta)])
                logging.warning(logmsg)
                delta = round(delta.mean(), 2)
            else:
                if dim == self._time_name:
                    logging.warning(errmsg)
                else:
                    raise ValueError(errmsg)
        elif delta[0] == 0:
            errmsg = 'Two equivalent values found for dimension {}.'.format(dim)
            raise ValueError(errmsg)
        elif delta[0] < 0:
            errmsg = ' '.join(['{} not increasing. This should',
                               'not happen?!']).format(dim)
            raise ValueError(errmsg)

        return delta

    def write_dataset(self, da, outfile, attributions):
        """
        write the result to dataset
        :param da: the dataarray of the result
        :param outfile: the filename to store the result
        :param attributions: the attributions of the result
        :return:
        """
        logger.info("Create new variable 'flag'...")
        ds_out = xr.DataArray(data=da,
                              dims=['time', 'lat', 'lon'],
                              coords=dict(
                                  lon=self.ds[self._longitude_name],
                                  lat=self.ds[self._latitude_name],
                                  time=self.ds[self._time_name],
                              ),
                              attrs=dict(
                                  description=attributions,
                              ))
        ds_out.to_netcdf(outfile)

    def _periodic_boundary(self, flag, contours_or_features):
        """
        periodic boundry: allow contours and features to cross date border
        :param flag: the label flag that do not combain the boundary, with dimension of (time, lat, lon)
        :param contours_or_features: str, determine the contours boundary or features boundart
        :return: the flag value after combain the boundary
        """
        logger.info("Apply periodic boundary")
        if contours_or_features == "contours":
            for tt in range(len(self.ds[self._time_name])):
                for yy in range(len(self.ds[self._latitude_name])):
                    if flag[tt, yy, 0] > 0 and flag[tt, yy, -1] > 0 and (flag[tt, yy, 0] > flag[tt, yy, -1]):
                        # downstream
                        flag[tt][flag[tt] == flag[tt, yy, 0]] = flag[tt, yy, -1]
                    if flag[tt, yy, 0] > 0 and flag[tt, yy, -1] > 0 and (flag[tt, yy, 0] < flag[tt, yy, -1]):
                        # upstream
                        flag[tt][flag[tt] == flag[tt, yy, -1]] = flag[tt, yy, 0]
        elif contours_or_features == "features":
            slices = ndimage.find_objects(flag)
            for tt in range(len(self.ds[self._time_name])):
                for yy in range(len(self.ds[self._latitude_name])):
                    if flag[tt, yy, 0] > 0 and flag[tt, yy, -1] > 0 and (flag[tt, yy, 0] > flag[tt, yy, -1]):
                        # downstream, slice[i] means flag==i+1
                        slice_ = slices[flag[tt, yy, 0] - 1]
                        flag[slice_][(flag[slice_] == flag[tt, yy, 0])] = flag[tt, yy, -1]
                    if flag[tt, yy, 0] > 0 and flag[tt, yy, -1] > 0 and (flag[tt, yy, 0] < flag[tt, yy, -1]):
                        # upstream
                        slice_ = slices[flag[tt, yy, -1] - 1]
                        flag[slice_][(flag[slice_] == flag[tt, yy, -1])] = flag[tt, yy, 0]
        else:
            errmsg = "The input parameter of contours_or_features must be contours or features"
            raise ValueError(errmsg)

        return flag

    def overlap_limit(self, flag, overlap, twosided=True):
        """

        :param flag: np.array the label flag
        :param overlap: float overlapping fraction of two contours between two time steps [0-1].
        :param twosided = True : bool, optional
                if true twosided (forward and backward) overlap test, otherwise just forward (more transient contours)

        :return:the flag value after overlap limit
        """
        logger.info("Apply overlap...")
        for tt in range(1, len(self.ds[self._time_name]) - 1):
            # loop over individual contours
            slices = ndimage.find_objects(flag[tt])
            label = 0
            for slice_ in slices:
                label = label + 1
                if slice_ is None:
                    # no feature with this flag/label
                    continue

                # calculate values
                areacon = np.sum(self._weight_grid[slice_][flag[tt][slice_] == label])
                areaover_forward = np.sum(
                    self._weight_grid[slice_][(flag[tt][slice_] == label) & (flag[tt + 1][slice_] >= 1)])
                areaover_backward = np.sum(
                    self._weight_grid[slice_][(flag[tt][slice_] == label) & (flag[tt - 1][slice_] >= 1)])

                fraction_backward = (1 / areacon) * areaover_backward
                fraction_forward = (1 / areacon) * areaover_forward

                # apply overlap criterion forward and backward
                if twosided:
                    # middle
                    if fraction_backward != 0 and fraction_forward != 0:
                        if (fraction_backward < overlap) or (fraction_forward < overlap):
                            flag[tt][slice_][(flag[tt][slice_] == label)] = 0.
                    # decay
                    if fraction_backward != 0 and fraction_forward == 0:
                        if (fraction_backward < overlap):
                            flag[tt][slice_][(flag[tt][slice_] == label)] = 0.
                    # onset
                    if fraction_backward == 0 and fraction_forward != 0:
                        if (fraction_forward < overlap):
                            flag[tt][slice_][(flag[tt][slice_] == label)] = 0.

                # apply overlap criterion only forward (capture also more transient features)
                else:
                    if (fraction_forward < overlap):
                        flag[tt][slice_][(flag[tt][slice_] == label)] = 0.

        return flag

    def persistence_limit(self, flag, persistence):
        """
        check for persistance, remove features with lifetime < persistance
        :param flag: np.array the label flag
        :param persistence: int
                temporal persistence (in time steps) of the contour life time
        :return:
        """
        logger.info("Apply persistence...")
        label = 0
        for slice_ in ndimage.find_objects(flag):
            label += 1
            if slice_ is None:
                # no feature with this flag
                continue
            if (slice_[0].stop - slice_[0].start) < persistence:  # slice_(time, lat, lon)
                flag[slice_][(flag[slice_] == label)] = 0.
        return flag

    def area_limit(self, flag, area_limit):
        """

        :param flag:  np.array the label flag
        :param area_limit: the min area of one event .(km^2)
        :return:
        """
        logger.info("Apply area...")
        label = 0
        for slice_ in ndimage.find_objects(flag):
            label += 1
            if slice_ is None:
                # no feature with this flag
                continue

            ev_grid = (flag[slice_] == label)  # 在三维空间找到该事件的点
            # 压到二维，对它进行求和的原因是因为在发生消亡过程热浪发生移动，所以进行求和，平均也行
            data_2D = np.sum(ev_grid, axis=0)
            mask = (data_2D > 0)  # 只是整个事件的最小矩形域
            areacon = np.sum(
                self._weight_grid[slice_[1].start:slice_[1].stop, slice_[2].start:slice_[2].stop][mask])  # 计算事件的投影面积
            if areacon < area_limit:
                flag[slice_][(flag[slice_] == label)] = 0.
        return flag

    def _calc_weight_grid(self):
        """
        Calc the grid area of the flag
        :return: the grid area of the flag
        """
        logger.info("Apply weight_grid...")

        # Set up dimensions
        if hasattr(self, '_time_name'):
            logger.info("Already set up dimensions...")
            pass
        else:
            self.set_up()

        weight_lat = np.cos(self.ds[self._latitude_name].data * np.pi / 180)
        self._weight_grid = np.ones((self.ds.dims[self._latitude_name], self.ds.dims[self._longitude_name])) * np.array(
            (111 * self._dlat * 111 * self._dlon * weight_lat)).astype(np.float32)[:, None]
        self._weight_grid3d = np.tile(np.reshape(self._weight_grid,
                                                 [1, self.nlatitude, self.nlongitude]), [self.ntime, 1, 1])

    # ----------------------------------------------------------------------------
    # calculate and track
    def run_contrack(self,
                     variable,
                     overlap=None,
                     persistence=None,
                     area_limit=None,
                     twosided=True,
                     connectivity=10
                     ):
        """
        Spatial and temporal tracking of closed contours.

        Parameters
        ----------
            variable : string
                input variable. The variable of the exceeding bool of this event
            overlap : int
                overlapping fraction of two contours between two time steps [0-1].
            persistence : int
                temporal persistence (in time steps) of the contour life time
            area_limit : int
                the min area of one event .(km^2)
            twosided = True : bool, optional
                if true twosided (forward and backward) overlap test, otherwise just forward (more transient contours)

        Returns
        -------
            xarray.Dataset: float
                An xarray Dataset object containing the flag field.
                Each unique feature has a unique label/flag.

        """

        logger.info(
            "\nRun ConTrack \n"
            "########### \n"
            "    overlap:      {} \n"
            "    persistence:  {} time steps \n"
            "    area:         {}".format(overlap, persistence, area_limit))

        # Set up dimensions
        if hasattr(self, '_time_name'):
            logger.info("Already set up dimensions...")
            pass
        else:
            self.set_up()

        # step 1: define closed contours (greater or less than threshold)
        logger.info("Find individual contours...")
        flag = self.ds[variable]

        # set order of dimension to (time,lat,lon)
        dims = self.ds[variable].dims
        sort = [dims.index(dim) for dim in [self._time_name,
                                            self._latitude_name,
                                            self._longitude_name]]
        flag = flag.transpose(dims[sort[0]], dims[sort[1]], dims[sort[2]])

        # step 2: identify individual contours (only along x and y)
        flag, num_features = ndimage.label(flag.data, structure=np.array([[[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                                                                          [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
                                                                          [[0, 0, 0], [0, 0, 0], [0, 0, 0]]]))

        # periodic boundry: allow contours to cross date border
        # comment: what if dimension index not in order (time,lat,lon)? --> self.ds[variable].dims.index(self._latitude_name)
        flag = self._periodic_boundary(flag, contours_or_features="contours")
        # step 3: overlapping
        if overlap:
            flag = self.overlap_limit(flag=flag, overlap=overlap, twosided=twosided)

        # step 4: persistency
        flag = xr.where(flag >= 1, 1, 0)
        #选择连通性
        if connectivity == 10:
            flag, num_features = ndimage.label(flag, structure=np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                                                                     [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
                                                                     [[0, 0, 0], [0, 1, 0], [0, 0, 0]]]))
        if connectivity == 26:
            flag, num_features = ndimage.label(flag, structure=np.array([[[1, 1, 1], [1, 1, 1], [1, 1, 1]],
                                                                     [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
                                                                     [[1, 1, 1], [1, 1, 1], [1, 1, 1]]]))

        flag = self._periodic_boundary(flag=flag, contours_or_features="features")
        if persistence:
            flag = self.persistence_limit(flag=flag, persistence=persistence)

        # step 5: area
        if area_limit:
            flag = self.area_limit(flag=flag, area_limit=area_limit)

        self.ds["flag"] = xr.DataArray(data=flag,
                                       dims=[self._time_name, self._latitude_name, self._longitude_name],
                                       coords={
                                           self._latitude_name: self.ds[self._latitude_name],
                                           self._longitude_name: self.ds[self._longitude_name],
                                           self._time_name: self.ds[self._time_name]
                                       },
                                       attrs=dict(
                                           description='3D-component result',
                                       ),
                                       )


        logger.info("The work has been done.")

    def run_lifecycle(self, flag, variable):
        """
        Life cycle analysis: Tracking of intensity, spatial extent and center of mass of each flagged contour.

        Parameters
        ----------
            flag : string
                input variable with flags, output of run_contrack()
            variable : string
                input variable used to calculate intensity and center of mass


        Returns
        -------
            pandas dataframe: DataFrame
                tracking of characteristics for each flagged contour
                ['Flag','Date [YYYMMDD_HH]','Longitude [°E]','Latitude [°N]','Intensity [unit from variable]','Size [km2]']
        """

        logger.info(
            "\nRun Lifecycle \n"
            "########### \n"
            "    flag:    {}\n"
            "    variable:    {}".format(
                flag, variable)
        )

        # Set up dimensions

        if hasattr(self, '_time_name'):
            logger.info("Already set up dimensions...")
            pass
        else:
            self.set_up()

        # define output
        # initialize wanted variables!!!!!!
        event_id = []
        time = []
        intensity = []
        size = []
        com_lon = []
        com_lat = []

        # loop through time
        for i_time in range(self.ds.dims[self._time_name]):

            currentstep = self.ds[self._time_name].isel(
                **{self._time_name: i_time}).dt.strftime('%Y%m%d_%H').values

            # loop over individual contours
            labels = np.unique(self.ds[flag].isel(**{self._time_name: i_time}).data)
            labels = labels[labels != 0]
            if len(labels) == 0:
                # no flag at this timestep
                continue

            for label in labels:

                # calculate area and intensity
                areacon = np.sum(self._weight_grid[self.ds[flag].isel(**{self._time_name: i_time}).data == label])
                intensitycon = np.sum(self._weight_grid[self.ds[flag].isel(**{self._time_name: i_time}).data == label] *
                                      self.ds[variable].isel(**{self._time_name: i_time}).data[
                                          self.ds[flag].isel(**{self._time_name: i_time}).data == label])
                intensitycon /= areacon

                # calculate center of mass
                # periodic boundary: roll field if flag is split at boundary
                if label in self.ds[flag].isel(**{self._time_name: i_time, self._longitude_name: 0}).data and label in \
                        self.ds[flag].isel(**{self._time_name: i_time, self._longitude_name: -1}).data:
                    # find western edge of flag
                    yloc, xloc = np.where(self.ds[flag].isel(**{self._time_name: i_time}).data == label)
                    lon_roll = np.unique(xloc)[np.argmax(np.diff(np.unique(xloc))) + 1]
                    flag_roll = self.ds[flag].isel(**{self._time_name: i_time}).roll(
                        **{self._longitude_name: (-1) * lon_roll}, roll_coords=True)
                    variable_roll = self.ds[variable].isel(**{self._time_name: i_time}).roll(
                        **{self._longitude_name: (-1) * lon_roll}, roll_coords=True)
                    center_of_mass = ndimage.center_of_mass(
                        variable_roll.data * self._weight_grid, flag_roll.data, [label])

                    comlatcon = np.interp(center_of_mass[0][0], range(
                        len(flag_roll[self._latitude_name])), flag_roll[self._latitude_name])
                    comloncon = np.interp(center_of_mass[0][1], range(len(flag_roll[self._longitude_name])),
                                          flag_roll[self._longitude_name])

                else:
                    center_of_mass = ndimage.center_of_mass(
                        self.ds[variable].isel(**{self._time_name: i_time}).data * self._weight_grid,
                        self.ds[flag].isel(**{self._time_name: i_time}).data, [label])

                    comlatcon = np.interp(center_of_mass[0][0], range(
                        len(self.ds[self._latitude_name])), self.ds[self._latitude_name])
                    comloncon = np.interp(center_of_mass[0][1], range(
                        len(self.ds[self._longitude_name])), self.ds[self._longitude_name])

                # append to output list
                event_id.append(label)
                time.append(str(currentstep))
                intensity.append(round(intensitycon, 2))
                size.append(round(areacon, 2))
                com_lon.append(comloncon)
                com_lat.append(comlatcon)
        logger.info("run_lifecycle has been done.")
        return pd.DataFrame(
            sorted(list(zip(event_id, time, com_lon, com_lat, intensity, size)), key=lambda x: (x[0], x[1])),
            columns=['Flag', 'Date', 'Longitude', 'Latitude', 'Intensity', 'Size'])

    def post_statistic(self, flag, variable, df_path, id_list):
        # Set up dimensions
        if hasattr(self, '_time_name'):
            logger.info("Already set up dimensions...")
            pass
        else:
            self.set_up()
        #——————————————————————————————————————————————————————————————————
        df = pd.read_csv(df_path)
        #——————————————————————————————————————————————————————————————————
        event_id = []  # the event id of this mhw event
        event_id_lat = []  # the central latitude of this mhw event
        event_id_lon = []  # the central longitude of this mhw event
        # the area-aggregated sum of the temperature across all days of this event
        event_id_duration = []  # the duration of this mhw event
        event_id_projectd_area = []  # the projected area of this mhw event
        event_id_mean_area = []  # the mean area across all days of this mhw event
        event_id_total_distance = []  # the total moving distance of this event
        event_id_moving_speed = []  # the moving speed of this event units:km/day
        #——————————————————————————————————————————————————————————————————
        event_id_3D24hΔTmin = []
        event_id_total_area_ΔT = []
        event_id_total_magnitude_ΔT = []
        event_id_intensity_area_mean_ΔT = []
        #——————————————————————————————————————————————————————————————————
        label = 0
        for slice_ in ndimage.find_objects(self.ds[flag]):#slice是一个包含一个特定ID的方框切片，其中可能包含其他ID以及0值
            label += 1
            if slice_ is None:
                # no feature with this flag
                continue
            if label in id_list:
                event_id.append(int(label))
                mask = (self.ds[flag][slice_].values.flatten() == label)
                mask3d = (self.ds[flag][slice_].values == label)
                data2d = np.sum(mask3d, axis=0)
                mask2d = (data2d > 0)
                # latitude and longitude——————————————————————————————————————————————
                if label in self.ds[flag].isel(**{self._longitude_name: 0}) and label in self.ds[flag].isel(**{self._longitude_name: -1}):
                    tloc, yloc, xloc = np.where(
                        self.ds[flag][slice_].values == label)
                    lon_roll = np.unique(xloc)[np.argmax(
                        np.diff(np.unique(xloc))) + 1]
                    flag_roll = self.ds[flag][slice_].roll(**{self._longitude_name: (-1) * lon_roll}, roll_coords=True)
                    variable_roll = self.ds[variable][slice_].roll(**{self._longitude_name: (-1) * lon_roll}, roll_coords=True)
                    center_of_mass = ndimage.center_of_mass(variable_roll * self._weight_grid3d[slice_], flag_roll, [label])
                    center_lat= np.interp(center_of_mass[0][1],range(len(flag_roll[self._latitude_name])),flag_roll[self._latitude_name])
                    event_id_lat.append(center_lat)
                    center_lon= np.interp(center_of_mass[0][2],range(len(flag_roll[self._longitude_name])),flag_roll[self._longitude_name])
                    event_id_lon.append(center_lon)
                else:
                    center_of_mass = ndimage.measurements.center_of_mass(
                        self.ds[variable][slice_] * self._weight_grid3d[slice_], self.ds[flag][slice_], [label])
                    center_lat = np.interp(center_of_mass[0][1], range(
                        len(self.ds[flag][slice_][self._latitude_name])), self.ds[flag][slice_][self._latitude_name])
                    event_id_lat.append(center_lat)
                    center_lon = np.interp(center_of_mass[0][2], range(
                        len(self.ds[flag][slice_][self._longitude_name])), self.ds[flag][slice_][self._longitude_name])
                    event_id_lon.append(center_lon)
                # duration————————————————————————————————————————————————
                event_id_duration_temp = slice_[0].stop - slice_[0].start
                event_id_duration.append(event_id_duration_temp)
                # calculate mobality————————————————————————————————————————————
                event_id_day = df.loc[df.Flag == label]
                event_id_day_distance_temp = []
                for j in range(len(event_id_day) - 1):
                    distance = self.greatcircle_dist(event_id_day.Longitude.values[j],
                                                     event_id_day.Latitude.values[j],
                                                     event_id_day.Longitude.values[j + 1],
                                                     event_id_day.Latitude.values[j + 1])
                    event_id_day_distance_temp.append(distance)
                # ——————————————————————
                event_id_total_distance.append(np.sum(event_id_day_distance_temp))
                event_id_moving_speed.append(np.mean(event_id_day_distance_temp))
                # ——————————————————————————————————————————————————————————

                #————————对24hΔT属性的运算——————————————————————————————————————————
                event_id_weightgrid3d_temp_ΔT = self._weight_grid3d[slice_].flatten()[mask]
                # 3D块中24hΔT的最小值
                event_id_3D24hΔTmin.append(np.nanmin(self.ds[variable][slice_].values.flatten()[mask]))
                # 平均面积
                event_id_mean_area.append(np.sum(event_id_weightgrid3d_temp_ΔT) / event_id_duration_temp)
                # 投影面积
                event_id_slice_area         = self._weight_grid[slice_[1].start:slice_[1].stop, slice_[2].start:slice_[2].stop]
                event_id_projectd_area_temp = np.sum(event_id_slice_area[mask2d])
                event_id_projectd_area.append(event_id_projectd_area_temp)
                # 24hΔT<0的时空总（3D）面积
                event_id_total_area_ΔT.append(np.nansum(event_id_weightgrid3d_temp_ΔT))
                # 24hΔT<0的总量级
                event_id_total_magnitude_temp_ΔT=np.nansum(self.ds[variable][slice_].values.flatten()[mask]*event_id_weightgrid3d_temp_ΔT)
                event_id_total_magnitude_ΔT.append(event_id_total_magnitude_temp_ΔT)
                # 24hΔT<0的时空总面积平均，的下降强度=总量级/24hΔT<0的时空总面积
                event_id_intensity_area_mean_temp_ΔT = event_id_total_magnitude_temp_ΔT / np.nansum(event_id_weightgrid3d_temp_ΔT)
                event_id_intensity_area_mean_ΔT.append(event_id_intensity_area_mean_temp_ΔT)
                #—————————————————————————————————————————————————————————————

        #——输出为dataset———————————————————————————————————————————————————————————
        ds_out = xr.Dataset(data_vars={
            "event_id_lat": (["event_id"], event_id_lat),
            "event_id_lon": (["event_id"], event_id_lon),
            "event_id_duration": (["event_id"], event_id_duration),
            "event_id_projected_area": (["event_id"], event_id_projectd_area),
            "event_id_mean_area": (["event_id"], event_id_mean_area),
            "event_id_total_distance": (["event_id"], event_id_total_distance),
            "event_id_moving_speed": (["event_id"], event_id_moving_speed),
            "event_id_3D24hΔTmin": (["event_id"],event_id_3D24hΔTmin),
            "event_id_total_area_ΔT": (["event_id"],event_id_total_area_ΔT),
            "event_id_total_magnitude_ΔT": (["event_id"],event_id_total_magnitude_ΔT),
            "event_id_intensity_area_mean_ΔT": (["event_id"],event_id_intensity_area_mean_ΔT),
        }, coords={"event_id": event_id})

        return ds_out
    
    def post_statistic_decompose(self, flag, variable, df_path, id_list):
        # Set up dimensions
        if hasattr(self, '_time_name'):
            logger.info("Already set up dimensions...")
            pass
        else:
            self.set_up()
        #——————————————————————————————————————————————————————————————————
        df = pd.read_csv(df_path)
        #——————————————————————————————————————————————————————————————————
        event_id = []  # the event id of this mhw event
        event_id_lat = []  # the central latitude of this mhw event
        event_id_lon = []  # the central longitude of this mhw event
        # the area-aggregated sum of the temperature across all days of this event
        event_id_duration = []  # the duration of this mhw event
        event_id_projectd_area = []  # the projected area of this mhw event
        event_id_mean_area = []  # the mean area across all days of this mhw event
        event_id_total_distance = []  # the total moving distance of this event
        event_id_moving_speed = []  # the moving speed of this event units:km/day
        #——————————————————————————————————————————————————————————————————
        event_id_3D24hΔTmin = []
        event_id_total_area_ΔT = []
        event_id_total_magnitude_ΔT = []
        event_id_intensity_area_mean_ΔT = []
        #——————————————————————————————————————————————————————————————————
        label = 0
        for slice_ in ndimage.find_objects(self.ds[flag]):#slice是一个包含一个特定ID的方框切片，其中可能包含其他ID以及0值
            label += 1
            if slice_ is None:
                # no feature with this flag
                continue
            if label in id_list:
                event_id.append(int(label))
                mask = (self.ds[flag][slice_].values.flatten() == label)
                if type(df_path)==type(''):
                    mask3d = (self.ds[flag][slice_].values == label)
                    data2d = np.sum(mask3d, axis=0)
                    mask2d = (data2d > 0)
                    # latitude and longitude——————————————————————————————————————————————
                    if label in self.ds[flag].isel(**{self._longitude_name: 0}) and label in self.ds[flag].isel(**{self._longitude_name: -1}):
                        tloc, yloc, xloc = np.where(
                            self.ds[flag][slice_].values == label)
                        lon_roll = np.unique(xloc)[np.argmax(
                            np.diff(np.unique(xloc))) + 1]
                        flag_roll = self.ds[flag][slice_].roll(**{self._longitude_name: (-1) * lon_roll}, roll_coords=True)
                        variable_roll = self.ds[variable][slice_].roll(**{self._longitude_name: (-1) * lon_roll}, roll_coords=True)
                        center_of_mass = ndimage.center_of_mass(variable_roll * self._weight_grid3d[slice_], flag_roll, [label])
                        center_lat= np.interp(center_of_mass[0][1],range(len(flag_roll[self._latitude_name])),flag_roll[self._latitude_name])
                        event_id_lat.append(center_lat)
                        center_lon= np.interp(center_of_mass[0][2],range(len(flag_roll[self._longitude_name])),flag_roll[self._longitude_name])
                        event_id_lon.append(center_lon)
                    else:
                        center_of_mass = ndimage.measurements.center_of_mass(
                            self.ds[variable][slice_] * self._weight_grid3d[slice_], self.ds[flag][slice_], [label])
                        center_lat = np.interp(center_of_mass[0][1], range(
                            len(self.ds[flag][slice_][self._latitude_name])), self.ds[flag][slice_][self._latitude_name])
                        event_id_lat.append(center_lat)
                        center_lon = np.interp(center_of_mass[0][2], range(
                            len(self.ds[flag][slice_][self._longitude_name])), self.ds[flag][slice_][self._longitude_name])
                        event_id_lon.append(center_lon)
                    # duration————————————————————————————————————————————————
                    event_id_duration_temp = slice_[0].stop - slice_[0].start
                    event_id_duration.append(event_id_duration_temp)
                    # calculate mobality————————————————————————————————————————————
                    event_id_day = df.loc[df.Flag == label]
                    event_id_day_distance_temp = []
                    for j in range(len(event_id_day) - 1):
                        distance = self.greatcircle_dist(event_id_day.Longitude.values[j],
                                                         event_id_day.Latitude.values[j],
                                                         event_id_day.Longitude.values[j + 1],
                                                         event_id_day.Latitude.values[j + 1])
                        event_id_day_distance_temp.append(distance)
                    # ——————————————————————
                    event_id_total_distance.append(np.sum(event_id_day_distance_temp))
                    event_id_moving_speed.append(np.mean(event_id_day_distance_temp))
                    # ——————————————————————————————————————————————————————————

                #————————对24hΔT属性的运算——————————————————————————————————————————
                event_id_weightgrid3d_temp_ΔT = self._weight_grid3d[slice_].flatten()[mask]
                if type(df_path)==type(''):
                    # 3D块中24hΔT的最小值
                    event_id_3D24hΔTmin.append(np.nanmin(self.ds[variable][slice_].values.flatten()[mask]))
                    # 平均面积
                    event_id_mean_area.append(np.sum(event_id_weightgrid3d_temp_ΔT) / event_id_duration_temp)
                    # 投影面积
                    event_id_slice_area         = self._weight_grid[slice_[1].start:slice_[1].stop, slice_[2].start:slice_[2].stop]
                    event_id_projectd_area_temp = np.sum(event_id_slice_area[mask2d])
                    event_id_projectd_area.append(event_id_projectd_area_temp)
                    # 24hΔT<0的时空总（3D）面积
                    event_id_total_area_ΔT.append(np.nansum(event_id_weightgrid3d_temp_ΔT))
                # 24hΔT<0的总量级
                event_id_total_magnitude_temp_ΔT=np.nansum(self.ds[variable][slice_].values.flatten()[mask]*event_id_weightgrid3d_temp_ΔT)
                event_id_total_magnitude_ΔT.append(event_id_total_magnitude_temp_ΔT)
                # 24hΔT<0的时空总面积平均，的下降强度=总量级/24hΔT<0的时空总面积
                event_id_intensity_area_mean_temp_ΔT = event_id_total_magnitude_temp_ΔT / np.nansum(event_id_weightgrid3d_temp_ΔT)
                event_id_intensity_area_mean_ΔT.append(event_id_intensity_area_mean_temp_ΔT)
                #—————————————————————————————————————————————————————————————

        #——输出为dataset———————————————————————————————————————————————————————————
        if type(df_path)==type(''):
            ds_out = xr.Dataset(data_vars={
                "event_id_lat": (["event_id"], event_id_lat),
                "event_id_lon": (["event_id"], event_id_lon),
                "event_id_duration": (["event_id"], event_id_duration),
                "event_id_projected_area": (["event_id"], event_id_projectd_area),
                "event_id_mean_area": (["event_id"], event_id_mean_area),
                "event_id_total_distance": (["event_id"], event_id_total_distance),
                "event_id_moving_speed": (["event_id"], event_id_moving_speed),
                "event_id_3D24hΔTmin": (["event_id"],event_id_3D24hΔTmin),
                "event_id_total_area_ΔT": (["event_id"],event_id_total_area_ΔT),
                "event_id_total_magnitude_ΔT": (["event_id"],event_id_total_magnitude_ΔT),
                "event_id_intensity_area_mean_ΔT": (["event_id"],event_id_intensity_area_mean_ΔT),
            }, coords={"event_id": event_id})
        else:
            ds_out = xr.Dataset(data_vars={
                "event_id_total_magnitude_ΔTdecompose": (["event_id"],event_id_total_magnitude_ΔT),
                "event_id_intensity_area_mean_ΔTdecompose": (["event_id"],event_id_intensity_area_mean_ΔT),
            }, coords={"event_id": event_id})

        return ds_out


    @staticmethod
    def greatcircle_dist(lon1, lat1, lon2, lat2):
        """
        Compute the great circle distance between location 1 and 2.

        Parameters
        ----------
        lon1 : int
            longitude (in degrees E) of location 1.
        lat1 : int
            latitutde (in degrees N) of location 1.
        lon2 : int
            longitude (in degrees E) of location 2.
        lat2 : int
            latitutde (in degrees N) of location 2.

        Returns
        -------
        distkm : int
            great circle distance in kilometers between two locations.

        Examples
        --------

        >>> London = [-0.27, 51.28]
        >>> NewYork = [-73.46, 40.38]
        >>> distkm = greatcircle_dist(London[0],London[1],NewYork[0],NewYork[1]) # 5555km

        """
        re = 6371.  # mean earth radius
        erg = np.sin(np.deg2rad(lat1)) * np.sin(np.deg2rad(lat2)) + np.cos(np.deg2rad(lat1)) * np.cos(
            np.deg2rad(lat2)) * np.cos(np.deg2rad(lon1 - lon2))
        if (erg < -1.):
            erg = -1.
        if (erg > 1.):
            erg = 1.
        distkm = re * np.arccos(erg)
        return distkm
